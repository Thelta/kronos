#!/usr/bin/env python
"""Score skill-card uses of reviewed season exports against a truth export.

Teams are matched per video by frame-interval IoU (>= --min-iou, greedy by
descending IoU, one-to-one), never by id or order.  Within a matched team pair
uses are matched one-to-one with the same card (unprefixed name; either export layout) and |dt| <= tolerance using
greedy-by-smallest-distance (ties broken by earlier truth/candidate index).
Truth teams with no candidate counterpart contribute all their uses as missed,
candidate teams with no truth counterpart contribute all their uses as extra.
Near-misses (same card, unmatched on both sides, within 2 s) are still counted
as missed/extra in the score but listed separately in --details.

Usage:
  python tools/score_skill_uses.py --truth T/season.duckdb \
      --candidate final=A/season.duckdb --candidate old=B/season.duckdb \
      [--video-id ID] [--tolerance-ms 400] [--card-family-regex "_0\\d$"] \
      [--details] [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from dataclasses import dataclass, field
from pathlib import Path

NEAR_MISS_MS = 2000
PORTRAIT_PREFIX = "Skill_Portrait_"


@dataclass(frozen=True)
class Use:
    team_index: int
    time_ms: int
    card: str


@dataclass
class Team:
    team_id: object  # string (v4) or integer (v5) id
    video_id: str
    start: int
    end: int
    index: int = 0
    uses: list = field(default_factory=list)


def uses_source(con, path):
    """v4 releases hold a skill_card_uses table; v5 keeps skill_card_uses/<source>/<video_id>.parquet
    beside the database (earlier v5 releases: flat skill_card_uses/<video_id>.parquet)."""
    if "skill_card_uses" in {r[0] for r in con.execute("show tables").fetchall()}:
        return "skill_card_uses"
    folder = Path(path).resolve().parent / "skill_card_uses"
    if not folder.is_dir():
        raise FileNotFoundError(f"{path}: no skill_card_uses table and no {folder}")
    files = sorted([*folder.glob("*.parquet"), *folder.glob("*/*.parquet")])
    if not files:
        return ("(select null::uinteger as team_id, null::bigint as video_time_ms, "
                "null::varchar as skill_card limit 0)")
    return "read_parquet([" + ", ".join("'" + f.as_posix().replace("'", "''") + "'" for f in files) + "])"


def load_export(path):
    import duckdb  # lazy

    con = duckdb.connect(str(path), read_only=True)
    try:
        rows = con.execute(
            "select team_id, video_id, start_frame, end_frame from teams "
            "order by video_id, start_frame, end_frame, team_id"
        ).fetchall()
        source = uses_source(con, path)
        # Current layout names the column skill_card; older exports have prefixed skill_card_id.
        column = "skill_card" if "skill_card" in {r[0] for r in con.execute(f"describe select * from {source}").fetchall()} else "skill_card_id"
        uses = con.execute(
            f"select team_id, video_time_ms, {column} from {source} "
            f"where {column} is not null order by team_id, video_time_ms"
        ).fetchall()
    finally:
        con.close()
    return build_videos(rows, uses)


def build_videos(team_rows, use_rows):
    videos, by_id = {}, {}
    for tid, vid, s, e in team_rows:
        lst = videos.setdefault(vid, [])
        t = Team(tid, vid, int(s), int(e), index=len(lst))
        lst.append(t)
        by_id[tid] = t
    for tid, ms, card in use_rows:
        t = by_id.get(tid)
        if t is not None and ms is not None:
            t.uses.append(Use(t.index, int(ms), card.removeprefix(PORTRAIT_PREFIX)))
    return videos


def iou(a, b):
    inter = min(a.end, b.end) - max(a.start, b.start)
    if inter <= 0:
        return 0.0
    return inter / (max(a.end, b.end) - min(a.start, b.start))


def match_teams(truth_teams, cand_teams, min_iou=0.5):
    cands = sorted(
        ((iou(t, c), ti, ci) for ti, t in enumerate(truth_teams) for ci, c in enumerate(cand_teams)),
        key=lambda x: (-x[0], x[1], x[2]),
    )
    used_t, used_c, pairs = set(), set(), []
    for v, ti, ci in cands:
        if v < min_iou:
            break
        if ti in used_t or ci in used_c:
            continue
        used_t.add(ti)
        used_c.add(ci)
        pairs.append((truth_teams[ti], cand_teams[ci], v))
    pairs.sort(key=lambda p: p[0].index)
    unt = [t for i, t in enumerate(truth_teams) if i not in used_t]
    unc = [c for i, c in enumerate(cand_teams) if i not in used_c]
    return pairs, unt, unc


def match_uses(truth, cand, tolerance_ms, key=lambda u: u.card):
    """Greedy by smallest |dt|. Returns (pairs, missed_truth, extra_cand)."""
    edges = []
    for i, t in enumerate(truth):
        for j, c in enumerate(cand):
            if key(t) == key(c):
                d = abs(t.time_ms - c.time_ms)
                if d <= tolerance_ms:
                    edges.append((d, i, j))
    edges.sort()
    ut, uc, pairs = set(), set(), []
    for d, i, j in edges:
        if i in ut or j in uc:
            continue
        ut.add(i)
        uc.add(j)
        pairs.append((truth[i], cand[j], d))
    missed = [t for i, t in enumerate(truth) if i not in ut]
    extra = [c for j, c in enumerate(cand) if j not in uc]
    return pairs, missed, extra


def near_misses(missed, extra, key=lambda u: u.card, window_ms=NEAR_MISS_MS):
    """Pair leftover missed/extra with same card within window (greedy nearest)."""
    edges = sorted(
        (abs(m.time_ms - e.time_ms), i, j)
        for i, m in enumerate(missed)
        for j, e in enumerate(extra)
        if key(m) == key(e) and abs(m.time_ms - e.time_ms) <= window_ms
    )
    um, ue, out = set(), set(), []
    for d, i, j in edges:
        if i in um or j in ue:
            continue
        um.add(i)
        ue.add(j)
        out.append((missed[i], extra[j], d))
    return out


def _stats(truth_n, cand_n, matched, dts):
    return {
        "truth": truth_n,
        "candidate": cand_n,
        "matched": matched,
        "missed": truth_n - matched,
        "extra": cand_n - matched,
        "precision": matched / cand_n if cand_n else None,
        "recall": matched / truth_n if truth_n else None,
        "median_abs_dt_ms": statistics.median(dts) if dts else None,
    }


def _u(u):
    return {"team_index": u.team_index, "time_ms": u.time_ms, "card": u.card}


def score_video(truth_teams, cand_teams, tolerance_ms, min_iou, family_re=None):
    pairs, unt, unc = match_teams(truth_teams, cand_teams, min_iou)
    fam = (lambda u: re.sub(family_re, "", u.card)) if family_re else None
    missed, extra, dts, near = [], [], [], []
    fam_matched, fam_dts = 0, []
    for t, c, _ in pairs:
        mp, mm, me = match_uses(t.uses, c.uses, tolerance_ms)
        dts += [d for _, _, d in mp]
        missed += mm
        extra += me
        near += near_misses(mm, me)
        if fam:
            fp, _, _ = match_uses(t.uses, c.uses, tolerance_ms, key=fam)
            fam_matched += len(fp)
            fam_dts += [d for _, _, d in fp]
    for t in unt:
        missed += t.uses
    for c in unc:
        extra += c.uses
    tn = sum(len(t.uses) for t in truth_teams)
    cn = sum(len(c.uses) for c in cand_teams)
    res = _stats(tn, cn, len(dts), dts)
    res["family"] = _stats(tn, cn, fam_matched, fam_dts) if fam else None
    res["teams"] = {
        "truth": len(truth_teams), "candidate": len(cand_teams), "matched": len(pairs),
        "unmatched_truth": [(t.index, t.start, t.end) for t in unt],
        "unmatched_candidate": [(c.index, c.start, c.end) for c in unc],
    }
    nm_m = {id(m) for m, _, _ in near}
    nm_e = {id(e) for _, e, _ in near}
    res["details"] = {
        "missed": [_u(u) for u in missed if id(u) not in nm_m],
        "extra": [_u(u) for u in extra if id(u) not in nm_e],
        "near_miss": [{"truth": _u(m), "candidate": _u(e), "dt_ms": e.time_ms - m.time_ms}
                      for m, e, _ in near],
    }
    res["near_miss_count"] = len(near)
    res["_dts"] = dts
    res["_fam_dts"] = fam_dts
    return res


def fmt_time(ms):
    s = ms / 1000.0
    return f"{int(s // 60)}:{s % 60:04.1f}"


def score_candidate(truth_videos, cand_videos, tolerance_ms, min_iou, family_re, video_ids):
    out = {}
    for vid, cteams in cand_videos.items():
        if video_ids and vid not in video_ids:
            continue
        if vid not in truth_videos:
            out[vid] = {"error": "video not in truth"}
            continue
        out[vid] = score_video(truth_videos[vid], cteams, tolerance_ms, min_iou, family_re)
    return out


def overall(per_video, family=False):
    tn = cn = m = 0
    dts = []
    for r in per_video.values():
        if "truth" not in r:
            continue
        s = r["family"] if family else r
        if not s:
            continue
        tn += s["truth"]
        cn += s["candidate"]
        m += s["matched"]
        dts += r["_fam_dts"] if family else r["_dts"]
    return _stats(tn, cn, m, dts)


def _fmt_stats(s):
    p = "-" if s["precision"] is None else f"{s['precision']:.3f}"
    r = "-" if s["recall"] is None else f"{s['recall']:.3f}"
    md = "-" if s["median_abs_dt_ms"] is None else f"{s['median_abs_dt_ms']:.0f}ms"
    return (f"truth={s['truth']:4d} cand={s['candidate']:4d} match={s['matched']:4d} "
            f"miss={s['missed']:3d} extra={s['extra']:3d} P={p} R={r} med|dt|={md}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--truth", required=True)
    ap.add_argument("--candidate", action="append", required=True, metavar="LABEL=PATH")
    ap.add_argument("--video-id", action="append", default=[])
    ap.add_argument("--tolerance-ms", type=int, default=400)
    ap.add_argument("--min-iou", type=float, default=0.5)
    ap.add_argument("--card-family-regex")
    ap.add_argument("--details", action="store_true")
    ap.add_argument("--json")
    args = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    truth = load_export(args.truth)
    report = {"truth": args.truth, "tolerance_ms": args.tolerance_ms, "min_iou": args.min_iou,
              "family_regex": args.card_family_regex, "candidates": {}}
    for spec in args.candidate:
        label, _, path = spec.partition("=")
        if not path:
            ap.error(f"--candidate needs LABEL=PATH, got {spec!r}")
        per = score_candidate(truth, load_export(path), args.tolerance_ms, args.min_iou,
                              args.card_family_regex, set(args.video_id))
        report["candidates"][label] = {
            "path": path, "videos": per, "overall": overall(per),
            "overall_family": overall(per, True) if args.card_family_regex else None}

    for label, c in report["candidates"].items():
        print(f"== {label} ({c['path']}) tol={args.tolerance_ms}ms")
        for vid, r in c["videos"].items():
            if "error" in r:
                print(f"  {vid}: {r['error']}")
                continue
            print(f"  {vid}: {_fmt_stats(r)} near-miss={r['near_miss_count']}")
            tm = r["teams"]
            if tm["unmatched_truth"] or tm["unmatched_candidate"]:
                print(f"    unmatched teams: truth={tm['unmatched_truth']} candidate={tm['unmatched_candidate']}")
            if r["family"]:
                print(f"    family: {_fmt_stats(r['family'])}")
            if args.details:
                d = r["details"]
                for k, lab in (("missed", "MISSED"), ("extra", "EXTRA")):
                    for u in d[k]:
                        print(f"    {lab:10s} team {u['team_index']} {fmt_time(u['time_ms'])} {u['card']}")
                for n in d["near_miss"]:
                    print(f"    NEAR-MISS  team {n['truth']['team_index']} {fmt_time(n['truth']['time_ms'])} "
                          f"{n['truth']['card']} (cand {fmt_time(n['candidate']['time_ms'])}, dt={n['dt_ms']:+d}ms)")
        print(f"  OVERALL: {_fmt_stats(c['overall'])}")
        if c["overall_family"]:
            print(f"  OVERALL family: {_fmt_stats(c['overall_family'])}")
    if args.json:
        for c in report["candidates"].values():
            for r in c["videos"].values():
                r.pop("_dts", None)
                r.pop("_fam_dts", None)
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
