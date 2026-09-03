import pytest

from kronos_analyzer.description_parser import extract

ALIAS_INDEX = extract.build_student_alias_index(
    ["Mika", "Noa (Pajamas)", "Ako", "Utaha"],
    search_tags_by_name={
        "Mika": ["ミカ"],
        "Noa (Pajamas)": ["ノア（パジャマ）"],
        "Ako": ["アコ"],
        "Utaha": ["ウタハ"],
    },
)

MEMBER_LINE_CASES = [
    (
        "plain member row",
        "ミカ Lv.90 固有3 5MMM T10/10/9",
        ALIAS_INDEX,
        {
            "student": "Mika",
            "level": 90,
            "star": None,
            "weapon_star": 3,
            "skill_levels": "5MMM",
            "equipment_levels": (10, 10, 9),
            "issues": (),
        },
    ),
    (
        "compact equipment digits segment into tiers",
        "ミカ T10109 固3",
        ALIAS_INDEX,
        {
            "student": "Mika",
            "weapon_star": 3,
            "equipment_levels": (10, 10, 9),
            "skill_levels": None,
            "issues": (),
        },
    ),
    (
        "multi-field row with style name",
        "ノア（パジャマ） Lv.90 固有4 5MMM 装備10/10/10 絆50",
        ALIAS_INDEX,
        {
            "student": "Noa (Pajamas)",
            "level": 90,
            "weapon_star": 4,
            "skill_levels": "5MMM",
            "equipment_levels": (10, 10, 10),
            "affection": ("絆50",),
            "issues": (),
        },
    ),
    (
        "explicit slot suffix",
        "アコ3番 固有3 MMMM",
        ALIAS_INDEX,
        {
            "student": "Ako",
            "slot_index": 3,
            "explicit_slot": True,
            "skill_levels": "MMMM",
            "issues": (),
        },
    ),
    (
        "unknown student is flagged, not dropped",
        "謎生徒 Lv.90 固有3 5MMM",
        ALIAS_INDEX,
        {
            "student": "謎生徒",
            "issues": ("unknown_student",),
        },
    ),
    (
        "missing star and weapon is flagged",
        "ミカ Lv.90 5MMM",
        ALIAS_INDEX,
        {
            "student": "Mika",
            "issues": ("missing_star_and_weapon",),
        },
    ),
    (
        "star below five with weapon star is invalid",
        "ミカ 星4 固有3",
        ALIAS_INDEX,
        {
            "student": "Mika",
            "star": 4,
            "weapon_star": 3,
            "issues": ("invalid_star_weapon_combo",),
        },
    ),
    (
        "no catalog marks members unresolved instead of unknown",
        "ミカ Lv.90 固有3 5MMM",
        None,
        {
            "student": "ミカ",
            "issues": ("unresolved_student",),
        },
    ),
    (
        "url lines are skipped",
        "https://www.youtube.com/watch?v=abc",
        ALIAS_INDEX,
        None,
    ),
    (
        "timestamp lines are skipped",
        "0:00 1凸目 ミカ 固有3",
        ALIAS_INDEX,
        None,
    ),
]


@pytest.mark.parametrize(
    ("label", "line", "alias_index", "expected"),
    MEMBER_LINE_CASES,
    ids=[case[0] for case in MEMBER_LINE_CASES],
)
def test_parse_member_line_table(label, line, alias_index, expected) -> None:
    member = extract.parse_member_line(
        line,
        1,
        student_alias_index=alias_index,
        use_style_aliases=True,
    )

    if expected is None:
        assert member is None
        return

    assert member is not None
    for field_name, field_value in expected.items():
        assert getattr(member, field_name) == field_value, f"{label}: {field_name}"


def test_team_penalties_flags_size_and_duplicates() -> None:
    def _member(student: str, slot: int, issues: tuple[str, ...] = ()) -> extract.TeamMember:
        return extract.TeamMember(
            sid=None,
            student=student,
            slot_index=slot,
            level=None,
            star=None,
            weapon_star=1,
            equipment_levels=None,
            affection=None,
            bonus_stats=None,
            skill_levels=None,
            issues=issues,
        )

    assert extract.team_penalties("h", [_member("A", 1)]) == ["too_few_members"]
    assert extract.team_penalties("h", [_member(f"S{i}", i) for i in range(1, 8)]) == ["too_many_members"]
    duplicated = [_member("A", 1), _member("A", 2), _member("B", 3), _member("C", 4)]
    assert extract.team_penalties("h", duplicated) == ["duplicate_student_in_team"]
    invalid = [
        _member("A", 1, ("invalid_star_weapon_combo",)),
        _member("B", 2),
        _member("C", 3),
        _member("D", 4),
    ]
    assert extract.team_penalties("h", invalid) == ["invalid_star_weapon_combo:1"]


def test_normalize_member_slot_reassigns_and_flags() -> None:
    def _member(slot: int, explicit: bool = False) -> extract.TeamMember:
        return extract.TeamMember(
            sid=None,
            student="X",
            slot_index=slot,
            level=None,
            star=None,
            weapon_star=None,
            equipment_levels=None,
            affection=None,
            bonus_stats=None,
            skill_levels=None,
            explicit_slot=explicit,
        )

    members: list[extract.TeamMember] = []
    used: set[int] = set()
    first = _member(1)
    extract.normalize_member_slot(first, members, used)
    members.append(first)
    assert first.slot_index == 1
    assert first.issues == ()

    duplicate = _member(1)
    extract.normalize_member_slot(duplicate, members, used)
    members.append(duplicate)
    assert duplicate.slot_index == 2
    assert "slot_reassigned" in duplicate.issues

    explicit = _member(2, explicit=True)
    extract.normalize_member_slot(explicit, members, used)
    assert explicit.slot_index == 2
    assert "slot_reassigned" not in explicit.issues
    assert duplicate.slot_index == 3
    assert duplicate.issues.count("slot_reassigned") == 2
