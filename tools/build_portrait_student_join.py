"""Build ``data/skill_portrait_students.json``: the committed identity join.

The recognisers emit a *portrait* label (``Skill_Portrait_CH0334_02``); every
other signal speaks in SchaleDB numeric ids. Bridging them needs game data that
lives in shittim, so this generator is run by hand and its output is committed.

The output carries two maps: ``portraits`` (label -> sid + resolution tier) and
``students`` (sid -> JP name, EN name, DevName, PathName). Names are baked in
rather than read at runtime because ``.cache/schaledb`` is gitignored, so a
fresh checkout would otherwise have no names at all -- and because a review tool
must not depend on a network fetch to render a page.

Three resolution tiers, tried in order and recorded per entry so downstream
reliance stays auditable:

``costume``
    ``TextureSkillCard`` from the costume table, keyed by student ``Id`` or
    ``<DevName>_default``. Authoritative for base portraits.
``path_name`` / ``dev_name``
    The portrait suffix *is* a SchaleDB ``PathName``/``DevName``
    (``Skill_Portrait_Hoshino_swimsuit``). Resolved through the existing
    :class:`StudentIdentityResolver`, unique matches only.
``form_conversion``
    ``TextureSkillCardForFormConversion`` from the skill table. This is the
    game's own statement that a portrait is an alternate *form* of a student,
    which is why the owner may be derived from the skill ``GroupId`` prefix --
    unlike a bare ``_<digits>`` regex, an id only reaches this tier when the
    game data has already certified it as a form variant, and real students
    whose ``DevName`` merely ends in ``_02`` were consumed by tier 1.

Producing the input index needs ``msgspec``, which only exists in shittim's
environment:

    cd /d/projects/shittim && uv run python - <<'PY'
    import json
    from lib.synthetic_cards.schaledb_skill_costs import (
        load_assdown_skill_cost_inputs,
        _build_costume_portrait_index,
        _build_form_conversion_portrait_index,
    )
    inputs = load_assdown_skill_cost_inputs()
    print(json.dumps({
        "costume": _build_costume_portrait_index(inputs.costumes),
        "form_conversion": _build_form_conversion_portrait_index(inputs.skills),
    }, ensure_ascii=False))
    PY

    uv run python tools/build_portrait_student_join.py \
        --portrait-indices portrait_indices.json \
        --students .cache/schaledb/students.jp.min.json \
        --students-en .cache/schaledb/students.en.min.json \
        --corpus "outputs/youtube/S87/analysis/*.duckdb"
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kronos_analyzer.name_normalization import fold_key  # noqa: E402
from kronos_analyzer.student_identity import StudentIdentityResolver  # noqa: E402

SCHEMA_VERSION = 3

PORTRAIT_PREFIX = "Skill_Portrait_"
DEFAULT_OUTPUT = (
    Path(__file__).resolve().parent.parent
    / "src/kronos_analyzer/data/skill_portrait_students.json"
)


def _costume_portraits(costume_index: dict[str, str], students: dict[str, dict]) -> dict[str, tuple[str, str]]:
    """portrait -> (sid, tier) for keys that unambiguously name a student."""
    resolved: dict[str, tuple[str, str]] = {}
    for entry in students.values():
        sid = entry.get("Id")
        dev = (entry.get("DevName") or "").strip()
        if sid is None:
            continue
        portrait = costume_index.get(str(sid)) or (
            costume_index.get(f"{dev}_default") if dev else None
        )
        if portrait is not None:
            resolved.setdefault(portrait, (str(sid), "costume"))
    return resolved


def _form_conversion_owner(group_id: str, dev_names: dict[str, str]) -> str | None:
    """Owner of a form-conversion skill, by longest DevName prefix of its group.

    ``CH0355_01Ex02`` must resolve to ``CH0355_01`` and not to some shorter
    student sharing the ``CH0355`` stem, so the *longest* matching prefix wins.
    """
    best: str | None = None
    for dev_name, sid in dev_names.items():
        if group_id.startswith(dev_name) and (best is None or len(dev_name) > len(best)):
            best = dev_name
    return dev_names.get(best) if best is not None else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--portrait-indices", type=Path, required=True,
                        help="shittim export: {costume, form_conversion}")
    parser.add_argument("--students", type=Path,
                        default=Path(".cache/schaledb/students.jp.min.json"))
    parser.add_argument("--students-en", type=Path, required=True,
                        help="English SchaleDB students.min.json paired with --students.")
    parser.add_argument("--corpus", default="",
                        help="glob of analysis .duckdb artifacts, for coverage")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)

    indices = json.loads(args.portrait_indices.read_text(encoding="utf-8"))
    costume_index: dict[str, str] = indices["costume"]
    form_index: dict[str, str] = indices["form_conversion"]
    students: dict[str, dict] = json.loads(args.students.read_text(encoding="utf-8"))
    english: dict[str, dict] = json.loads(args.students_en.read_text(encoding="utf-8"))
    squad_type_by_sid = {
        str(entry.get("Id", key)): entry.get("SquadType")
        for key, entry in students.items()
    }
    resolver = StudentIdentityResolver.from_payload(students, en_payload=english)
    dev_names = {
        (entry.get("DevName") or "").strip(): str(entry["Id"])
        for entry in students.values()
        if entry.get("DevName") and entry.get("Id") is not None
    }

    table: dict[str, dict[str, str]] = {}
    conflicts: list[str] = []

    def admit(portrait: str, sid: str, tier: str) -> None:
        existing = table.get(portrait)
        if existing is None:
            table[portrait] = {"sid": sid, "source": tier}
        elif existing["sid"] != sid:
            conflicts.append(
                f"{portrait}: {existing['source']}={existing['sid']} vs {tier}={sid}")

    for portrait, (sid, tier) in _costume_portraits(costume_index, students).items():
        admit(portrait, sid, tier)

    # Tier 2 runs over every portrait the corpus could name, so it is driven by
    # the student table rather than by observed ids: PathName/DevName portraits
    # are enumerable up front.
    for entry in students.values():
        sid = str(entry["Id"])
        for key in (entry.get("PathName"), entry.get("DevName")):
            if not key:
                continue
            resolution = resolver.resolve(str(key))
            if resolution.resolved is not None and resolution.resolved.student_id == sid:
                admit(f"{PORTRAIT_PREFIX}{key}", sid, resolution.method or "path_name")

    for group_id, portrait in form_index.items():
        owner = _form_conversion_owner(group_id, dev_names)
        if owner is None:
            print(f"form-conversion group with no student prefix: {group_id}")
            continue
        admit(portrait, owner, "form_conversion")

    # SchaleDB spells PathName lowercase while the recogniser labels keep the
    # asset's capitalisation, so consumers match case-insensitively. That is
    # only safe while no two students collide once folded.
    folded_owners: dict[str, set[str]] = {}
    for portrait, row in table.items():
        folded_owners.setdefault(portrait.casefold(), set()).add(row["sid"])
    case_collisions = {key: sids for key, sids in folded_owners.items() if len(sids) > 1}
    if case_collisions:
        print(f"case-insensitive collisions ({len(case_collisions)}) -- MUST be fixed:")
        for key, sids in case_collisions.items():
            print(f"    {key}: {sorted(sids)}")

    # Duplicate SchaleDB records are merged downstream on the *JP* folded name.
    # EN is reported here purely so a new EN-only collision cannot slip in
    # unnoticed; it must never widen the merge, because that would let a
    # translation choice decide which students are considered the same.
    identities = {s.student_id: s for s in resolver.students}
    for locale, getter in (("jp", lambda s: s.display_name),
                           ("en", lambda s: s.display_name_en)):
        grouped: dict[str, list[str]] = defaultdict(list)
        for sid, student in identities.items():
            name = getter(student)
            if name:
                grouped[fold_key(name)].append(f"{sid} {name}")
        collisions = {k: v for k, v in grouped.items() if len(v) > 1}
        print(f"{locale} folded-name collisions : {len(collisions)}")
        for key, members in sorted(collisions.items()):
            print(f"    {key}: {members}")

    by_tier = Counter(row["source"] for row in table.values())
    print(f"portraits resolved : {len(table)}")
    for tier, count in by_tier.most_common():
        print(f"    {tier:16s} {count}")
    if conflicts:
        print(f"tier disagreements ({len(conflicts)}) -- first tier kept:")
        for line in conflicts:
            print(f"    {line}")

    if args.corpus:
        import duckdb

        observed: Counter[str] = Counter()
        for path in sorted(glob.glob(args.corpus)):
            try:
                connection = duckdb.connect(path, read_only=True)
            except Exception as error:  # noqa: BLE001 - corpus health is the point
                print(f"unreadable: {path} ({error})")
                continue
            try:
                for portrait, count in connection.execute(
                    "select character_id, count(*) from skill_detections "
                    "where character_id is not null group by 1").fetchall():
                    observed[portrait] += int(count)
            finally:
                connection.close()
        folded = {portrait.casefold(): row["sid"] for portrait, row in table.items()}
        missing = sorted(
            p for p in observed if p not in table and p.casefold() not in folded)
        print(f"\nportrait ids observed in corpus : {len(observed)}")
        print(f"  unresolved                    : {len(missing)}")
        for portrait in missing:
            print(f"    {portrait}  ({observed[portrait]} detections)")

    payload = {
        "schema_version": SCHEMA_VERSION,
        "portraits": dict(sorted(table.items())),
        "students": {
            sid: {
                "jp": student.display_name,
                "en": student.display_name_en,
                "dev": student.dev_name,
                "path": student.path_name,
                "role": (
                    "striker" if squad_type_by_sid.get(sid) == "Main"
                    else "special" if squad_type_by_sid.get(sid) == "Support"
                    else None
                ),
            }
            for sid, student in sorted(identities.items(), key=lambda i: int(i[0]))
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    missing_en = [sid for sid, s in identities.items() if not s.display_name_en]
    print(f"\nstudents           : {len(identities)} "
          f"({len(missing_en)} without an EN name)")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
