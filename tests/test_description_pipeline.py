import json
import sys
from types import ModuleType, SimpleNamespace

from kronos_analyzer.description_parser import extract
from kronos_analyzer.description_parser.config import ParserConfig
from kronos_analyzer.description_parser.inference.openai_compat import openai_compat_extra_body as _openai_compat_extra_body
from kronos_analyzer.description_parser.inference.shared import is_retryable_model_error as _is_retryable_model_error
from kronos_analyzer.description_parser.pipeline import (
    PARSER_VERSION,
    LineClassification,
    LineClassificationResponse,
    MemberGroup,
    ParsedFieldDraft,
    ParsedMemberDraft,
    SourceLine,
    TeamDraft,
    _build_line_classifier_prompt,
    _build_member_repair_prompt,
    _closest_student_name_candidates,
    _member_values_from_fields,
    group_classified_lines,
    parse_member_group_legacy,
    parse_team_compositions,
)


def test_group_classified_lines_handles_multiline_members() -> None:
    lines = [
        SourceLine("L0001", "1凸目", "1凸目", 1),
        SourceLine("L0002", "ノア（パジャマ） Lv.90 固有4", "ノア（パジャマ） Lv.90 固有4", 2),
        SourceLine("L0003", "5MMM 10-10-10 絆50", "5MMM 10-10-10 絆50", 3),
        SourceLine("L0004", "ミカ Lv.90 固有3 5MMM 10-10-10", "ミカ Lv.90 固有3 5MMM 10-10-10", 4),
        SourceLine("L0005", "ミカは固有3で十分です", "ミカは固有3で十分です", 5),
    ]
    classification = LineClassificationResponse(
        status="present",
        lines=[
            LineClassification(line_id="L0001", label="team_begin", team_hint=1),
            LineClassification(line_id="L0002", label="member_start"),
            LineClassification(line_id="L0003", label="member_continuation"),
            LineClassification(line_id="L0004", label="member_start"),
            LineClassification(line_id="L0005", label="irrelevant"),
        ],
    )

    teams = group_classified_lines(lines, classification)

    assert len(teams) == 1
    assert teams[0].team_index == 1
    assert [group.line_ids for group in teams[0].member_groups] == [("L0002", "L0003"), ("L0004",)]


def test_group_classified_lines_ignores_chapter_headers_mislabeled_as_team_begin() -> None:
    # Shape of S87 1PmFE0zrB_A: a chapter list labeled team_begin, real roster
    # headers labeled irrelevant, member rows carrying the correct team hints.
    texts = {
        1: "0:00 1凸目",
        2: "2:24 2凸目",
        4: "1凸目 5000万～6000万",
        5: "アリス（臨戦） Lv90 MMMM",
        6: "ケイ Lv90 MMMM",
        8: "2凸目 1億4000万～5000万",
        9: "シロコ＊テラー Lv90 MMMM",
        10: "リツ Lv90 MMMM",
    }
    lines = [SourceLine(f"L{n:04d}", text, text, n) for n, text in texts.items()]
    labels = {
        1: ("team_begin", 1),
        2: ("team_begin", 2),
        4: ("irrelevant", None),
        5: ("member_start", 1),
        6: ("member_start", 1),
        8: ("irrelevant", None),
        9: ("member_start", 2),
        10: ("member_start", 2),
    }
    classification = LineClassificationResponse(
        status="present",
        lines=[
            LineClassification(line_id=f"L{n:04d}", label=label, team_hint=hint)
            for n, (label, hint) in labels.items()
        ],
    )

    teams = group_classified_lines(lines, classification)

    assert [(team.team_index, team.header_line_id) for team in teams] == [(1, None), (2, None)]
    assert [group.line_ids for group in teams[0].member_groups] == [("L0005",), ("L0006",)]
    assert [group.line_ids for group in teams[1].member_groups] == [("L0009",), ("L0010",)]


def test_group_classified_lines_keeps_contiguous_rows_despite_hint_noise() -> None:
    texts = {1: "2凸目 3:45", 2: "ミカ Lv90 MMMM", 3: "ケイ Lv90 MMMM", 4: "リツ Lv90 MMMM"}
    lines = [SourceLine(f"L{n:04d}", text, text, n) for n, text in texts.items()]
    classification = LineClassificationResponse(
        status="present",
        lines=[
            LineClassification(line_id="L0001", label="team_begin", team_hint=2),
            LineClassification(line_id="L0002", label="member_start", team_hint=1),
            LineClassification(line_id="L0003", label="member_start", team_hint=2),
            LineClassification(line_id="L0004", label="member_start", team_hint=3),
        ],
    )

    teams = group_classified_lines(lines, classification)

    assert len(teams) == 1
    assert teams[0].team_index == 2
    assert teams[0].header_line_id == "L0001"
    assert len(teams[0].member_groups) == 3


def test_classifier_prompt_explains_weak_member_rows() -> None:
    lines = [SourceLine("L0001", "セイア 固有2 MMMM 治癒25", "セイア 固有2 MMMM 治癒25", 1)]
    classification_prompt = _build_line_classifier_prompt(lines)

    assert "Known student aliases" not in classification_prompt
    assert "A name plus any one build token is member_start" in classification_prompt
    assert "Before the first team_begin, require stronger evidence for member_start" in classification_prompt
    assert "Rotation/timeline lines are irrelevant unless they carry build tokens" in classification_prompt
    assert "team_hint is the 1-based team index" in classification_prompt
    assert "team_begin requires member rows after it" in classification_prompt
    assert "chapter/section references: irrelevant" in classification_prompt
    assert "Owned-student lists (育成状況, 所持, 編成候補) are not teams" in classification_prompt
    assert "Assist/borrowed students" in classification_prompt
    assert "Top-level keys must be exactly: status, lines, warnings" in classification_prompt
    assert "Every unlisted line is irrelevant" in classification_prompt
    assert '"label": "team_begin"' in classification_prompt
    assert '"confidence"' not in classification_prompt
    assert "classify" not in classification_prompt.lower()


def test_member_repair_prompt_includes_fuzzy_name_candidates_for_unknown() -> None:
    lines = [SourceLine("L0001", "チアレ 固有2 MMMM", "チアレ 固有2 MMMM", 1)]
    group = ("L0001",)
    alias_index = extract.build_student_alias_index(
        ["Hare (Camp)", "Mika", "Himari", "Cherino", "Chihiro"],
        search_tags_by_name={
            "Hare (Camp)": ["ハレキャンプ", "キャンプハレ", "チアレ"],
            "Mika": ["ミカ"],
            "Himari": ["ヒマリ"],
            "Cherino": ["チェリノ"],
            "Chihiro": ["チヒロ"],
        },
    )
    prompt = _build_member_repair_prompt(
        MemberGroup(line_ids=group),
        team=group_classified_lines(
            lines,
            LineClassificationResponse(
                status="present",
                lines=[LineClassification(line_id="L0001", label="member_start", team_hint=1)],
            ),
        )[0],
        fallback_slot=1,
        line_by_id={line.line_id: line for line in lines},
        legacy_member=None,
        legacy_validation={"issues": ["legacy_no_parse"]},
        student_alias_index=alias_index,
    )

    assert "Closest student-name candidates" in prompt
    assert "Hare (Camp)" in prompt
    assert "チアレ" in prompt
    assert "raw_text must be copied exactly from the source text" in prompt
    assert "canonical name from the candidate list" in prompt
    assert 'Legacy parser issues: ["legacy_no_parse"]' in prompt
    assert "完凸 means the student is fully upgraded" in prompt
    assert "source_text must exactly equal" not in prompt
    assert 'value_source="interpreted"' in prompt
    assert "Never translate it" in prompt
    assert "\tTeam context:" not in prompt
    assert "Legacy parse that needs repair" not in prompt
    assert '"score"' not in prompt
    assert '"best_match": true' in prompt
    assert prompt.rfind("Return JSON in exactly this shape") > prompt.rfind("Source text:")


def test_repair_name_candidates_are_trimmed_for_prompt() -> None:
    alias_index = extract.build_student_alias_index(
        ["Hare (Camp)", "Haruna", "Hina", "Mika"],
        search_tags_by_name={
            "Hare (Camp)": ["ハレキャンプ", "キャンプハレ", "チアレ", "hare camp extra"],
            "Haruna": ["ハルナ", "ハル"],
            "Hina": ["ヒナ"],
            "Mika": ["ミカ"],
        },
    )

    candidates = _closest_student_name_candidates("チアレ", alias_index)

    assert 1 <= len(candidates) <= 3
    assert candidates[0]["best_match"] is True
    assert all("score" not in candidate for candidate in candidates)
    assert all(len(candidate["nicknames"]) <= 3 for candidate in candidates)
    assert all("best_match" not in candidate for candidate in candidates[1:])


def test_repair_name_candidates_fall_back_to_top_two_when_scores_are_low() -> None:
    alias_index = extract.build_student_alias_index(
        ["Mika", "Iori", "Hina"],
        search_tags_by_name={"Mika": ["ミカ"], "Iori": ["イオリ"], "Hina": ["ヒナ"]},
    )

    candidates = _closest_student_name_candidates("zzzzzz", alias_index)

    assert len(candidates) == 2
    assert candidates[0]["best_match"] is True
    assert all("score" not in candidate for candidate in candidates)


def test_pipeline_parses_clean_members_without_repair(monkeypatch) -> None:
    responses = [
        {
            "status": "present",
            "lines": [
                {"line_id": "L0001", "label": "team_begin", "team_hint": 1, "confidence": 1, "reason": "header"},
                {"line_id": "L0002", "label": "member_start", "team_hint": 1, "confidence": 1, "reason": "member"},
                {"line_id": "L0003", "label": "member_continuation", "team_hint": 1, "confidence": 1, "reason": "stats"},
                {"line_id": "L0004", "label": "member_start", "team_hint": 1, "confidence": 1, "reason": "member"},
            ],
            "warnings": [],
        },
    ]
    _install_fake_openai(monkeypatch, responses)

    result, trace = parse_team_compositions(
        "1凸目\nノア（パジャマ） Lv.90 固有4\n5MMM 10-10-10 絆50\nミカ Lv.90 固有3 5MMM 10-10-10",
        ParserConfig(api_key="test-key"),
        student_alias_index=extract.build_student_alias_index(
            ["Noa (Pajamas)", "Mika"],
            search_tags_by_name={"Noa (Pajamas)": ["ノア（パジャマ）"], "Mika": ["ミカ"]},
        ),
        student_ids_by_name={"Noa (Pajamas)": "10001", "Mika": "10002"},
    )

    # Only two members parsed: below the >=4 member threshold, so uncertain.
    assert result.status == "uncertain"
    assert result.teams[0].members[0].student == "Noa (Pajamas)"
    assert result.teams[0].members[0].sid == "10001"
    assert result.teams[0].members[0].issues == ()
    assert result.teams[0].members[0].raw_line == "ノア（パジャマ） Lv.90 固有4\n5MMM 10-10-10 絆50"
    assert trace["parser"] == PARSER_VERSION
    assert trace["request_count"] == 1
    assert trace["team_parse_calls"][0]["validation"][0]["issues"] == []
    assert trace["team_parse_calls"][0]["repairs"] == []


def test_pipeline_reports_present_for_full_known_team(monkeypatch) -> None:
    responses = [
        {
            "status": "present",
            "lines": [
                {"line_id": "L0001", "label": "team_begin", "team_hint": 1, "confidence": 1, "reason": "header"},
                {"line_id": "L0002", "label": "member_start", "team_hint": 1, "confidence": 1, "reason": "member"},
                {"line_id": "L0003", "label": "member_start", "team_hint": 1, "confidence": 1, "reason": "member"},
                {"line_id": "L0004", "label": "member_start", "team_hint": 1, "confidence": 1, "reason": "member"},
                {"line_id": "L0005", "label": "member_start", "team_hint": 1, "confidence": 1, "reason": "member"},
            ],
            "warnings": [],
        },
    ]
    _install_fake_openai(monkeypatch, responses)

    result, trace = parse_team_compositions(
        "1凸目\nミカ Lv.90 固有3 5MMM\nホシノ Lv.90 固有2 MMMM\nシロコ Lv.90 固有1 M777\nセリナ Lv.90 固有1 MM1M",
        ParserConfig(api_key="test-key"),
        student_alias_index=extract.build_student_alias_index(
            ["Mika", "Hoshino", "Shiroko", "Serina"],
            search_tags_by_name={
                "Mika": ["ミカ"],
                "Hoshino": ["ホシノ"],
                "Shiroko": ["シロコ"],
                "Serina": ["セリナ"],
            },
        ),
    )

    assert result.status == "present"
    assert len(result.teams[0].members) == 4
    assert trace["request_count"] == 1


def test_pipeline_stays_uncertain_without_student_catalog(monkeypatch) -> None:
    responses = [
        {
            "status": "present",
            "lines": [
                {"line_id": "L0001", "label": "member_start", "team_hint": 1, "confidence": 1, "reason": "member"},
            ],
            "warnings": [],
        },
    ]
    _install_fake_openai(monkeypatch, responses)

    result, trace = parse_team_compositions(
        "ミカ Lv.90 固有3 5MMM",
        ParserConfig(api_key="test-key"),
    )

    member = result.teams[0].members[0]
    assert result.status == "uncertain"
    assert member.student == "ミカ"
    assert "unresolved_student" in member.issues
    # A missing catalog must not route every member to model repair.
    assert trace["request_count"] == 1
    assert trace["team_parse_calls"][0]["repairs"] == []


def test_pipeline_repairs_when_legacy_has_any_issue(monkeypatch) -> None:
    responses = [
        {
            "status": "present",
            "lines": [
                {"line_id": "L0001", "label": "member_start", "team_hint": 1, "confidence": 1, "reason": "member"},
            ],
            "warnings": [],
        },
        {
            "slot_index": 1,
            "source_line_ids": ["BAD_LINE_ID"],
            "source_text": "model repair output that does not match the source",
            "fields": [
                _field("student_name", "謎生徒", "謎生徒"),
                _field("level", "Lv.90", "90"),
                _field("exclusive_weapon_level", "固有3", "3"),
                _field("skill_levels", "5MMM", "5MMM"),
                _field("equipment_levels", "10-10-10", "10-10-10"),
            ],
            "notes": [],
        },
    ]
    _install_fake_openai(monkeypatch, responses)

    result, trace = parse_team_compositions(
        "謎生徒 Lv.90 固有3 5MMM 10-10-10",
        ParserConfig(api_key="test-key"),
        student_alias_index=extract.build_student_alias_index(["Mika"], search_tags_by_name={"Mika": ["ミカ"]}),
    )

    issues = result.teams[0].members[0].issues
    assert "unknown_student" in issues
    assert trace["request_count"] == 2
    repair_trace = trace["team_parse_calls"][0]["repairs"][0]
    assert repair_trace["accepted"] is True
    assert repair_trace["reason"] == "legacy_issues"
    assert repair_trace["validation"]["issues"] == []
    assert repair_trace["validation"]["parser"] == "model_repair_unvalidated"


def test_pipeline_does_not_repair_role_position_issue(monkeypatch) -> None:
    responses = [
        {
            "status": "present",
            "lines": [
                {"line_id": "L0001", "label": "member_start", "team_hint": 1, "confidence": 1, "reason": "member"},
            ],
            "warnings": [],
        },
    ]
    _install_fake_openai(monkeypatch, responses)

    result, trace = parse_team_compositions(
        "ヒマリ 固有2 MMMM",
        ParserConfig(api_key="test-key"),
        student_alias_index=extract.build_student_alias_index(
            ["Himari"],
            search_tags_by_name={"Himari": ["ヒマリ"]},
        ),
        student_roles_by_name={"Himari": "special"},
    )

    assert "special_in_striker_slot" in result.teams[0].members[0].issues
    assert trace["request_count"] == 1
    assert trace["team_parse_calls"][0]["repairs"] == []


def test_legacy_unique_item_bonus_triggers_model_repair(monkeypatch) -> None:
    responses = [
        {
            "status": "present",
            "lines": [
                {"line_id": "L0001", "label": "member_start", "team_hint": 1, "confidence": 1, "reason": "member"},
            ],
            "warnings": [],
        },
        {
            "slot_index": 1,
            "source_line_ids": ["L0001"],
            "source_text": "ウタハ 固有4 MMMM 装備10/10/10 愛用品T2",
            "fields": [
                _field("student_name", "ウタハ", "Utaha", value_source="interpreted", note="Japanese name for Utaha"),
                _field("exclusive_weapon_level", "固有4", "4"),
                _field("skill_levels", "MMMM", "MMMM"),
                _field(
                    "equipment_levels",
                    "装備10/10/10 愛用品T2",
                    "10/10/10/2",
                    value_source="interpreted",
                    note="愛用品T2 is the fourth equipment value",
                ),
            ],
            "notes": [],
        },
    ]
    _install_fake_openai(monkeypatch, responses)

    result, trace = parse_team_compositions(
        "ウタハ 固有4 MMMM 装備10/10/10 愛用品T2",
        ParserConfig(api_key="test-key"),
        student_alias_index=extract.build_student_alias_index(["Utaha"], search_tags_by_name={"Utaha": ["ウタハ"]}),
    )

    member = result.teams[0].members[0]
    assert member.student == "Utaha"
    assert member.equipment_levels == (10, 10, 10, 2)
    assert member.bonus_stats is None
    assert trace["request_count"] == 2
    repair = trace["team_parse_calls"][0]["repairs"][0]
    assert repair["reason"] == "legacy_issues"
    assert "legacy_unique_item_needs_model_repair" in repair["legacy"]["member"]["issues"]


def test_line_classification_accepts_bare_list_response(monkeypatch) -> None:
    responses = [
        [
            {
                "line_id": "L0001",
                "classification": "member_start",
                "team_hint": 1,
                "confidence": 1,
                "reason": "member",
            }
        ]
    ]
    _install_fake_openai(monkeypatch, responses)

    result, trace = parse_team_compositions(
        "ミカ Lv.90 固有3 5MMM",
        ParserConfig(api_key="test-key"),
        student_alias_index=extract.build_student_alias_index(["Mika"], search_tags_by_name={"Mika": ["ミカ"]}),
    )

    assert result.teams[0].members[0].student == "Mika"
    assert trace["line_classification"]["parsed"]["warnings"] == ["classifier_returned_bare_list"]


def test_line_classification_accepts_line_id_mapping_response(monkeypatch) -> None:
    responses = [
        {
            "L0001": "team_begin",
            "L0002": "member_start",
            "L0003": "irrelevant",
        }
    ]
    _install_fake_openai(monkeypatch, responses)

    result, trace = parse_team_compositions(
        "1凸目\nミカ Lv.90 固有3 5MMM\ncomment",
        ParserConfig(api_key="test-key"),
        student_alias_index=extract.build_student_alias_index(["Mika"], search_tags_by_name={"Mika": ["ミカ"]}),
    )

    assert result.teams[0].members[0].student == "Mika"
    assert trace["line_classification"]["parsed"]["warnings"] == ["classifier_returned_line_id_mapping"]


def test_line_classification_accepts_class_key_in_lines(monkeypatch) -> None:
    responses = [
        {
            "status": "present",
            "lines": [
                {"line_id": "L0001", "class": "team_begin"},
                {"line_id": "L0002", "class": "member_start"},
            ],
            "warnings": [],
        }
    ]
    _install_fake_openai(monkeypatch, responses)

    result, trace = parse_team_compositions(
        "1凸目\nミカ Lv.90 固有3 5MMM",
        ParserConfig(api_key="test-key"),
        student_alias_index=extract.build_student_alias_index(["Mika"], search_tags_by_name={"Mika": ["ミカ"]}),
    )

    assert result.teams[0].members[0].student == "Mika"
    assert trace["line_classification"]["parsed"]["lines"][0]["label"] == "team_begin"


def test_line_classification_treats_zero_team_hint_as_unknown(monkeypatch) -> None:
    responses = [
        {
            "status": "present",
            "lines": [
                {"line_id": "L0001", "label": "team_begin", "team_hint": 0},
                {"line_id": "L0002", "label": "member_start", "team_hint": "0"},
            ],
            "warnings": [],
        }
    ]
    _install_fake_openai(monkeypatch, responses)

    result, trace = parse_team_compositions(
        "1凸目\nミカ Lv.90 固有3 5MMM",
        ParserConfig(api_key="test-key"),
        student_alias_index=extract.build_student_alias_index(["Mika"], search_tags_by_name={"Mika": ["ミカ"]}),
    )

    assert result.teams[0].members[0].student == "Mika"
    assert [line["team_hint"] for line in trace["line_classification"]["parsed"]["lines"]] == [None, None]


def test_line_classification_invalid_schema_returns_uncertain_with_trace(monkeypatch) -> None:
    responses = [
        {
            "status": "present",
            "lines": [
                {
                    "line_id": "L0001",
                    "label": "member",
                    "team_hint": 1,
                    "confidence": 1,
                    "explanation": "wrong enum and key",
                }
            ],
            "notes": [],
        }
    ]
    _install_fake_openai(monkeypatch, responses)

    result, trace = parse_team_compositions(
        "ミカ Lv.90 固有3 5MMM",
        ParserConfig(api_key="test-key"),
        student_alias_index=extract.build_student_alias_index(["Mika"], search_tags_by_name={"Mika": ["ミカ"]}),
    )

    assert result.status == "uncertain"
    assert result.teams == []
    assert result.warnings == ("invalid_schema:line_classification",)
    assert trace["line_classification"]["invalid_schema"] is True
    assert trace["line_classification"]["stage"] == "line_classification"
    assert trace["line_classification"]["normalized_response_text"]
    assert trace["line_classification"]["validation_errors"]
    assert trace["warnings"] == ["invalid_schema:line_classification"]


def test_line_classification_preserves_model_rotation_timeline_labels(monkeypatch) -> None:
    responses = [
        {
            "L0001": "team_begin",
            "L0002": "irrelevant",
            "L0003": "irrelevant",
            "L0004": "irrelevant",
            "L0005": "irrelevant",
            "L0006": "irrelevant",
            "L0007": "irrelevant",
            "L0008": "irrelevant",
        }
    ]
    _install_fake_openai(monkeypatch, responses)

    _result, trace = parse_team_compositions(
        "\n".join(
            [
                "１凸目　0:00    ２凸目　　2:00",
                "6  Δコタ",
                "2 リオ(Δコタ)→5 Δコタ",
                "6 ネル(起動)",
                "9.9 ネル",
                "4~ネル(ns後",
                "　〆",
                "comment",
            ]
        ),
        ParserConfig(api_key="test-key"),
    )

    parsed_lines = trace["line_classification"]["parsed"]["lines"]
    assert parsed_lines[0]["label"] == "team_begin"
    assert [line["label"] for line in parsed_lines[1:7]] == ["irrelevant"] * 6


def test_member_repair_accepts_flat_member_response(monkeypatch) -> None:
    responses = [
        {
            "status": "present",
            "lines": [
                {"line_id": "L0001", "label": "member_start", "team_hint": 1, "confidence": 1, "reason": "member"},
            ],
            "warnings": [],
        },
        {
            "student": "イオリ",
            "raw_text": "イオリ",
            "confidence": 1.0,
            "issues": [],
        },
    ]
    _install_fake_openai(monkeypatch, responses)

    result, trace = parse_team_compositions(
        "イオリ",
        ParserConfig(api_key="test-key"),
        student_alias_index=extract.build_student_alias_index(["Iori"], search_tags_by_name={"Iori": ["イオリ"]}),
    )

    assert result.teams[0].members[0].student == "Iori"
    repair = trace["team_parse_calls"][0]["repairs"][0]
    assert repair["parsed"]["notes"] == ["repair_returned_flat_member_object"]
    assert repair["parsed"]["fields"][0]["field_class"] == "student_name"


def test_member_repair_accepts_loose_draft_response(monkeypatch) -> None:
    responses = [
        {
            "status": "present",
            "lines": [
                {"line_id": "L0001", "label": "member_start", "team_hint": 1, "confidence": 1, "reason": "member"},
            ],
            "warnings": [],
        },
        {
            "slot_index": 3,
            "source_line_ids": ["L0001"],
            "source_text": "謎ハレキャン△/☆5固有2/lv90/5MM7/T8T10T8",
            "raw_text": "謎ハレキャン△/☆5固有2/lv90/5MM7/T8T10T8",
            "confidence": 0.9,
            "issues": [],
            "fields": [
                {
                    "field_class": "student_name",
                    "value": "Hare (Camp)",
                    "value_source": "interpreted",
                    "notes": "Variant of Hare (Camp)",
                },
                {"field_class": "star", "value": 5, "value_source": "exact", "notes": None},
                {"field_class": "exclusive_weapon_level", "value": 2, "value_source": "exact", "notes": None},
                {"field_class": "level", "value": 90, "value_source": "exact", "notes": None},
                {"field_class": "skill_levels", "value": "5MM7", "value_source": "exact", "notes": None},
                {"field_class": "equipment_levels", "value": "T8T10T8", "value_source": "exact", "notes": None},
            ],
        },
    ]
    _install_fake_openai(monkeypatch, responses)

    result, trace = parse_team_compositions(
        "謎ハレキャン△/☆5固有2/lv90/5MM7/T8T10T8",
        ParserConfig(api_key="test-key"),
        student_alias_index=extract.build_student_alias_index(
            ["Hare (Camp)"],
            search_tags_by_name={"Hare (Camp)": ["ハレキャン"]},
        ),
    )

    assert result.teams[0].members[0].student == "Hare (Camp)"
    repair = trace["team_parse_calls"][0]["repairs"][0]
    assert repair["parsed"]["notes"] == []
    assert repair["parsed"]["fields"][1]["raw_text"] == "5"
    assert repair["parsed"]["fields"][1]["value"] == "5"
    assert repair["parsed"]["fields"][0]["note"] == "Variant of Hare (Camp)"
    assert repair["parsed"]["fields"][2]["field_class"] == "exclusive_weapon_level"
    assert repair["parsed"]["fields"][2]["note"] == ""


def test_member_repair_invalid_schema_falls_back_to_legacy_with_trace(monkeypatch) -> None:
    responses = [
        {
            "status": "present",
            "lines": [
                {"line_id": "L0001", "label": "member_start", "team_hint": 1, "confidence": 1, "reason": "member"},
            ],
            "warnings": [],
        },
        {
            "slot_index": 1,
            "source_line_ids": ["L0001"],
            "source_text": "謎生徒 Lv.90 固有3 5MMM 10-10-10",
            "fields": [
                {
                    "field_class": "student_name",
                    "raw_text": "謎生徒",
                    "value": "謎生徒",
                    "value_source": "canonical",
                    "note": "",
                }
            ],
            "notes": [],
        },
    ]
    _install_fake_openai(monkeypatch, responses)

    result, trace = parse_team_compositions(
        "謎生徒 Lv.90 固有3 5MMM 10-10-10",
        ParserConfig(api_key="test-key"),
        student_alias_index=extract.build_student_alias_index(["Mika"], search_tags_by_name={"Mika": ["ミカ"]}),
    )

    assert result.teams[0].members[0].student == "謎生徒"
    assert "invalid_schema:member_repair_t1_s1" in result.warnings
    repair = trace["team_parse_calls"][0]["repairs"][0]
    assert repair["accepted"] is False
    assert repair["invalid_schema"] is True
    assert repair["parsed"] is None
    assert repair["validation_errors"]


def test_interpreted_student_name_value_can_resolve_candidate() -> None:
    values = _member_values_from_fields(
        ParsedMemberDraft(
            slot_index=1,
            source_line_ids=["L0079"],
            source_text="水おじ/☆5固有3/lv90/5MMM/T10T10T10/WB全25",
            fields=[
                ParsedFieldDraft(
                    field_class="student_name",
                    raw_text="水おじ",
                    value="Hoshino (Swimsuit)",
                    value_source="interpreted",
                    note="common nickname for Hoshino (Swimsuit)",
                ),
            ],
        )
    )

    assert values["student_name"] == "Hoshino (Swimsuit)"


def test_model_exact_value_uses_raw_text_when_value_is_not_source_grounded() -> None:
    values = _member_values_from_fields(
        ParsedMemberDraft(
            slot_index=1,
            source_line_ids=["L0001"],
            source_text="カズサ（バンド）固有3 MMMM 攻撃25 絆50/50",
            fields=[
                ParsedFieldDraft(
                    field_class="student_name",
                    raw_text="カズサ（バンド）",
                    value="カズサ（バンド）",
                    value_source="exact",
                ),
                ParsedFieldDraft(field_class="bonus_stats", raw_text="攻撃25", value="e攻撃25", value_source="exact"),
            ],
        )
    )

    assert values["bonus_stats"] == ["攻撃25"]


def test_model_exact_build_value_keeps_reformatting_with_same_digits() -> None:
    def draft(*fields: ParsedFieldDraft) -> ParsedMemberDraft:
        return ParsedMemberDraft(
            slot_index=1,
            source_line_ids=["L0001"],
            source_text="ミカ 固有3 ＭＭＭＭ T8T10T8",
            fields=[ParsedFieldDraft(field_class="student_name", raw_text="ミカ", value="ミカ"), *fields],
        )

    values = _member_values_from_fields(
        draft(
            ParsedFieldDraft(field_class="equipment_levels", raw_text="T8T10T8", value="8/10/8"),
            ParsedFieldDraft(field_class="skill_levels", raw_text="ＭＭＭＭ", value="MMMM"),
        )
    )
    assert values["equipment_levels"] == [8, 10, 8]
    assert values["skill_levels"] == "MMMM"

    # Changed numbers are still distrusted.
    values = _member_values_from_fields(
        draft(ParsedFieldDraft(field_class="equipment_levels", raw_text="T8T10T8", value="10/10/10"))
    )
    assert values["equipment_levels"] == [8]


def test_legacy_parse_reads_fullwidth_build_tokens() -> None:
    text = "クルミ　☆４ Lv90 ＭＭＭＭ T10/10/8"
    lines = [SourceLine("L0001", text, text, 1)]
    group = MemberGroup(line_ids=("L0001",))
    team = TeamDraft(team_index=1, header="1凸目", header_line_id=None, member_groups=(group,), line_ids=("L0001",))

    member, _, _ = parse_member_group_legacy(
        group,
        team=team,
        fallback_slot=1,
        line_by_id={"L0001": lines[0]},
        student_alias_index={"クルミ": "Kurumi"},
        student_roles_by_name=None,
        student_ids_by_name=None,
    )

    assert member is not None
    assert member.student == "Kurumi"
    assert member.star == 4
    assert member.skill_levels == "MMMM"
    assert member.raw_line == text


def test_pipeline_logs_and_writes_request_debug(monkeypatch, tmp_path, capsys) -> None:
    responses = [
        {
            "status": "not_present",
            "lines": [
                {"line_id": "L0001", "label": "irrelevant", "team_hint": None, "confidence": 1, "reason": "comment"},
            ],
            "warnings": [],
        },
    ]
    _install_fake_openai(monkeypatch, responses)

    _result, trace = parse_team_compositions(
        "hello",
        ParserConfig(api_key="test-key", request_log=True, prompt_output_dir=tmp_path, include_thoughts=True),
    )

    stderr = capsys.readouterr().err
    assert "[model] start" in stderr
    assert "[model] done" in stderr
    assert "call=line_classification" in stderr
    assert trace["request_count"] == 1
    prompt_files = list(tmp_path.glob("*/prompt.txt"))
    response_files = list(tmp_path.glob("*/response.json"))
    assert len(prompt_files) == 1
    assert len(response_files) == 1
    assert "Label the team-roster lines" in prompt_files[0].read_text(encoding="utf-8")
    assert list(tmp_path.glob("*/response.full.json"))
    assert not list(tmp_path.glob("*/thinking.txt"))


def test_openai_compat_client_uses_json_object_timeout_and_deepseek_key(monkeypatch) -> None:
    fake = _install_fake_openai(
        monkeypatch,
        [
            {
                "status": "not_present",
                "lines": [
                    {"line_id": "L0001", "label": "irrelevant", "team_hint": None, "confidence": 1, "reason": "comment"},
                ],
                "warnings": [],
            }
        ],
    )
    # DEEPSEEK_API_KEY must win even when OPENAI_API_KEY is also set.
    monkeypatch.setenv("OPENAI_API_KEY", "wrong-openai-key")

    result, trace = parse_team_compositions(
        "hello",
        ParserConfig(model_alias="deepseek-chat"),
    )

    assert result.status == "not_present"
    assert fake.init_kwargs == {
        "api_key": "test-deepseek-key",
        "base_url": "https://api.deepseek.com",
        "timeout": 180.0,
    }
    body = fake.completions.calls[0]
    assert body["model"] == "deepseek-chat"
    assert body["messages"][0]["content"] == (
        "Return a single valid JSON object only. Do not include markdown fences or text outside the JSON object."
    )
    assert body["messages"][-1]["content"]
    assert body["response_format"] == {"type": "json_object"}
    assert body["extra_body"] == {"thinking": {"type": "disabled"}}
    assert trace["line_classification"]["raw_response"]["provider"] == "openai"


def test_request_timeout_option_is_applied_to_client(monkeypatch) -> None:
    fake = _install_fake_openai(
        monkeypatch,
        [
            {
                "status": "not_present",
                "lines": [
                    {"line_id": "L0001", "label": "irrelevant", "team_hint": None, "confidence": 1, "reason": "comment"},
                ],
                "warnings": [],
            }
        ],
    )

    parse_team_compositions("hello", ParserConfig(request_timeout_seconds=42.5))

    assert fake.init_kwargs["timeout"] == 42.5


def test_deepseek_thinking_enabled_for_repair_with_expanded_tokens(monkeypatch) -> None:
    responses = [
        {
            "status": "present",
            "lines": [
                {"line_id": "L0001", "label": "member_start", "team_hint": 1, "confidence": 1, "reason": "member"},
            ],
            "warnings": [],
        },
        {
            "student": "イオリ",
            "raw_text": "イオリ",
            "confidence": 1.0,
            "issues": [],
        },
    ]
    fake = _install_fake_openai(monkeypatch, responses)

    result, trace = parse_team_compositions(
        "イオリ",
        ParserConfig(model_alias="deepseek-flash", max_tokens=8192, include_thoughts=True),
        student_alias_index=extract.build_student_alias_index(["Iori"], search_tags_by_name={"Iori": ["イオリ"]}),
    )

    assert result.teams[0].members[0].student == "Iori"
    assert trace["team_parse_calls"][0]["repairs"]
    classification_call, repair_call = fake.completions.calls
    assert classification_call["max_tokens"] == 8192
    assert classification_call["extra_body"] == {"thinking": {"type": "disabled"}}
    assert repair_call["max_tokens"] == 32768
    assert repair_call["extra_body"] == {"thinking": {"type": "enabled"}}


def test_openai_compat_recovers_json_from_reasoning_when_content_empty(monkeypatch) -> None:
    response = {
        "choices": [
            {
                "message": {
                    "content": "",
                    "reasoning_content": 'thinking...\n{"L0001":"irrelevant"}',
                },
                "finish_reason": "stop",
            }
        ]
    }

    class FakeCompletions:
        def create(self, **kwargs):
            return SimpleNamespace(model_dump=lambda mode="json", exclude_none=True: response)

    class FakeOpenAI:
        def __init__(self, **kwargs) -> None:
            self.chat = SimpleNamespace(completions=FakeCompletions())

    openai_module = ModuleType("openai")
    openai_module.OpenAI = FakeOpenAI
    monkeypatch.setitem(sys.modules, "openai", openai_module)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-deepseek-key")

    result, trace = parse_team_compositions(
        "hello",
        ParserConfig(model_alias="deepseek-chat"),
    )

    assert result.status == "not_present"
    assert trace["line_classification"]["raw_response"]["text"] == '{"L0001":"irrelevant"}'
    assert trace["line_classification"]["raw_response"]["thinking"] == 'thinking...\n{"L0001":"irrelevant"}'


def test_deepseek_extra_body_maps_thinking_controls() -> None:
    assert _openai_compat_extra_body(ParserConfig(model_alias="deepseek-flash")) == {
        "thinking": {"type": "disabled"}
    }
    assert _openai_compat_extra_body(ParserConfig(model_alias="deepseek-flash", include_thoughts=True)) == {
        "thinking": {"type": "enabled"}
    }
    assert _openai_compat_extra_body(
        ParserConfig(model_alias="deepseek-flash", include_thoughts=True, thinking_level="xhigh")
    ) == {"thinking": {"type": "enabled"}, "reasoning_effort": "max"}
    assert _openai_compat_extra_body(ParserConfig(model_alias="gpt-4.1", base_url="https://api.openai.com/v1")) == {}


def test_retryable_model_error_uses_status_codes() -> None:
    assert _is_retryable_model_error(RuntimeError("504 DEADLINE_EXCEEDED"))
    assert _is_retryable_model_error(RuntimeError("{'error': {'code': 502}}"))
    assert _is_retryable_model_error(RuntimeError("429 RESOURCE_EXHAUSTED"))
    assert not _is_retryable_model_error(RuntimeError("400 INVALID_ARGUMENT"))


def test_pipeline_retries_transient_errors(monkeypatch, capsys) -> None:
    response_content = json.dumps(
        {
            "status": "not_present",
            "lines": [
                {"line_id": "L0001", "label": "irrelevant", "team_hint": None, "confidence": 1, "reason": "comment"},
            ],
            "warnings": [],
        },
        ensure_ascii=False,
    )
    queue: list[object] = [RuntimeError("500 INTERNAL. {'error': {'code': 500}}"), response_content]

    class FakeCompletions:
        def create(self, **kwargs):
            item = queue.pop(0)
            if isinstance(item, Exception):
                raise item
            response = {"choices": [{"message": {"content": item}, "finish_reason": "stop"}]}
            return SimpleNamespace(model_dump=lambda mode="json", exclude_none=True: response)

    class FakeOpenAI:
        def __init__(self, **kwargs) -> None:
            self.chat = SimpleNamespace(completions=FakeCompletions())

    openai_module = ModuleType("openai")
    openai_module.OpenAI = FakeOpenAI
    monkeypatch.setitem(sys.modules, "openai", openai_module)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-deepseek-key")

    result, _trace = parse_team_compositions(
        "hello",
        ParserConfig(request_log=True, retry_delay_seconds=0),
    )

    assert result.status == "not_present"
    assert "[model] retry" in capsys.readouterr().err


def _install_fake_openai(monkeypatch, responses: list[object]):
    queue = [json.dumps(item, ensure_ascii=False) for item in responses]

    class FakeCompletions:
        calls: list[dict[str, object]] = []

        def create(self, **kwargs):
            FakeCompletions.calls.append(kwargs)
            content = queue.pop(0)
            response = {"choices": [{"message": {"content": content}, "finish_reason": "stop"}]}
            return SimpleNamespace(model_dump=lambda mode="json", exclude_none=True: response)

    class FakeOpenAI:
        completions = FakeCompletions()
        init_kwargs = None

        def __init__(self, **kwargs) -> None:
            FakeOpenAI.init_kwargs = kwargs
            self.chat = SimpleNamespace(completions=FakeOpenAI.completions)

    openai_module = ModuleType("openai")
    openai_module.OpenAI = FakeOpenAI
    monkeypatch.setitem(sys.modules, "openai", openai_module)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-deepseek-key")
    return FakeOpenAI


def _field(field_class: str, raw_text: str, value: str, value_source: str = "exact", note: str = "") -> dict[str, str]:
    return {
        "field_class": field_class,
        "raw_text": raw_text,
        "value": value,
        "value_source": value_source,
        "note": note,
    }
