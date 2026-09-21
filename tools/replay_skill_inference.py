"""Replay reviewed inference and compare against an immutable release snapshot.

Run with the repository's Python environment. Matching is chronological sequence
alignment of card IDs, not a ground-truth accuracy measurement.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def align_uses(old, new):
    """Minimum-edit chronological alignment with bounded timing differences.

    Time proximity breaks ties between repeated card cycles. A changed identity
    is only a candidate substitution when its execution is within one second.
    """
    n, m = len(old), len(new)
    costs = [[0.0] * (m + 1) for _ in range(n + 1)]
    moves = [[None] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        costs[i][0], moves[i][0] = float(i), "removed"
    for j in range(1, m + 1):
        costs[0][j], moves[0][j] = float(j), "added"
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            before, after = old[i - 1], new[j - 1]
            delta = abs(before["video_time_ms"] - after["video_time_ms"])
            same = before["skill_card_id"] == after["skill_card_id"]
            choices = [(costs[i-1][j]+1, "removed"), (costs[i][j-1]+1, "added")]
            if same and delta <= 10000:
                choices.insert(0, (costs[i-1][j-1]+delta/10000, "matched"))
            elif not same and delta <= 1000:
                choices.insert(0, (costs[i-1][j-1]+1.5+delta/4000, "identity_change"))
            costs[i][j], moves[i][j] = min(choices, key=lambda value: value[0])
    result = []
    i, j = n, m
    while i or j:
        move = moves[i][j]
        result.append((move, old[i-1] if move != "added" else None,
                       new[j-1] if move != "removed" else None))
        i -= move != "added"
        j -= move != "removed"
    return list(reversed(result))

def compare(baseline: Path, output: Path, videos=None):
    import duckdb

    def read(path):
        with duckdb.connect(str(path), read_only=True) as db:
            team_rows = db.execute("SELECT team_id,video_id,start_frame,end_frame FROM teams").fetchall()
            teams = {row[0]: {"team_id": row[0], "video_id": row[1], "start_frame": row[2], "end_frame": row[3]}
                     for row in team_rows if videos is None or row[1] in videos}
            uses = {team_id: [] for team_id in teams}
            for team_id, frame, time, card in db.execute(
                "SELECT team_id,frame_index,video_time_ms,skill_card_id FROM skill_card_uses ORDER BY video_time_ms,frame_index,skill_card_id"
            ).fetchall():
                if team_id in uses:
                    uses[team_id].append({"frame_index": frame, "video_time_ms": time, "skill_card_id": card})
            return teams, uses

    old_teams, old_uses = read(baseline)
    new_teams, new_uses = read(output)
    reasons, evidence = Counter(), Counter()
    for path in (output.parent / "skill-inference").glob("*.json"):
        if videos is not None and path.stem not in videos:
            continue
        detail = json.loads(path.read_text(encoding="utf-8"))
        for team in detail["teams"]:
            for transition in team["transitions"]:
                reasons[transition["reason"]] += 1
                if transition["status"] == "confirmed":
                    evidence[transition["reason"]] += 1
    reports = []
    for team_id in sorted(old_teams.keys() | new_teams.keys()):
        old, new = old_uses.get(team_id, []), new_uses.get(team_id, [])
        added, removed, shifts, changed = [], [], [], []
        for kind, before, after in align_uses(old, new):
            if kind == "matched":
                delta = after["video_time_ms"] - before["video_time_ms"]
                if delta or before["frame_index"] != after["frame_index"]:
                    shifts.append({"before":before,"after":after,"delta_ms":delta})
            elif kind == "identity_change":
                changed.append({"before":before,"after":after})
            elif kind == "removed":
                removed.append(before)
            else:
                added.append(after)
        reports.append({**(old_teams.get(team_id) or new_teams[team_id]),
                        "eligibility": "both" if team_id in old_teams and team_id in new_teams else
                                       "baseline_only" if team_id in old_teams else "new_only",
                        "baseline_uses":len(old), "new_uses":len(new), "added":added,
                        "removed":removed, "timing_shifts":shifts, "identity_changes":changed})
    summary = {"baseline_teams":len(old_teams),"new_teams":len(new_teams),
               "baseline_uses":sum(map(len,old_uses.values())),"new_uses":sum(map(len,new_uses.values())),
               **{key:sum(len(t[key]) for t in reports) for key in ("added","removed","timing_shifts","identity_changes")},
               "eligibility":dict(Counter(t["eligibility"] for t in reports)),
               "evidence_categories":dict(evidence),"decision_reasons":dict(reasons)}
    report={"baseline":str(baseline),"new_export":str(output),
            "comparison_method":"Time-aware minimum-edit chronological alignment: same-card matches within 10 seconds, candidate identity substitutions within 1 second. Timing proximity disambiguates repeated cycles. These are diagnostic comparisons, not ground truth.",
            "summary":summary,"teams":reports}
    (output.parent / "comparison.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    lines=["# Skill inference comparison", "", report["comparison_method"], "", "```json", json.dumps(summary,indent=2), "```", "",
           "| Video | Team | Baseline | New | Added | Removed | Timing shifts | Identity changes |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    lines.extend(f'| {t["video_id"]} | {t["team_id"]} | {t["baseline_uses"]} | {t["new_uses"]} | {len(t["added"])} | {len(t["removed"])} | {len(t["timing_shifts"])} | {len(t["identity_changes"])} |' for t in reports)
    (output.parent / "comparison.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(json.dumps(summary,indent=2),flush=True)


def _replay_video(video_id, analysis_dir, exported, rosters, diagnostic_dir):
    from dataclasses import replace
    from kronos_analyzer.analysis_reader import load_video_analysis, aggregate_video_attempts
    from kronos_analyzer.downstream import apply_cost_corrections
    from kronos_analyzer.roster_review.join import load_join
    from kronos_analyzer.roster_skill_recognition import reconcile_roster_skills
    from kronos_analyzer.skill_card_use_inference import SkillCardUseInferenceConfig, infer_video_skill_card_uses_detailed

    path = analysis_dir / f"{video_id}.analysis.duckdb"
    loaded = load_video_analysis(path)
    summaries = aggregate_video_attempts(path, loaded=loaded)
    reviewed_rosters = {bounds: tuple(rosters[team_id]) for bounds, team_id in exported.items()}
    available = {(team.started_at_frame_index, team.ended_at_frame_index)
                 for summary in summaries for team in summary.team_segments}
    if exported.keys() - available:
        raise ValueError(f"Source boundaries differ from baseline for {video_id}: {exported.keys() - available}")
    points = apply_cost_corrections(loaded.observations, summaries,
                                   reviewed_rosters=reviewed_rosters, raid_boss=loaded.raid_boss)
    resolved = {(summary.attempt_index, team.segment_index): tuple(
        point for frame, point in sorted(points.items())
        if team.started_at_frame_index <= frame <= team.ended_at_frame_index)
        for summary in summaries for team in summary.team_segments}
    observations, unresolved = reconcile_roster_skills(path, loaded.observations, reviewed_rosters, load_join())
    result = infer_video_skill_card_uses_detailed(
        path, config=replace(SkillCardUseInferenceConfig(), skill_recognition_fps=loaded.analysis_fps),
        resolved_costs_by_team=resolved, observations=observations, summaries=summaries)
    evidence = result.to_dict()
    evidence["video_id"] = video_id
    evidence["roster_source"] = "frozen_baseline_export"
    evidence["unresolved_roster_detections"] = len(unresolved)
    evidence["teams"] = [team for team in evidence["teams"]
                         if (team["start_frame"],team["end_frame"]) in exported]
    accepted, use_rows = set(), []
    for team in evidence["teams"]:
        team_id = exported[(team["start_frame"],team["end_frame"])]
        team["team_id"] = team_id
        accepted.add((team["attempt_index"],team["team_index"]))
        for transition in team["transitions"]:
            use = transition["use"]
            if use is not None:
                use_rows.append([team_id,use["frame_index"],use["video_time_ms"],use["skill_card_id"],use["character_id"]])
    evidence["uses"] = [use for use in evidence["uses"]
                        if (use["attempt_index"],use["team_index"]) in accepted]
    (diagnostic_dir / f"{video_id}.json").write_text(json.dumps(evidence,separators=(",",":"))+"\n",encoding="utf-8")
    return use_rows


def replay(baseline, output, analysis_dir, videos, workers=4):
    """Use frozen exported rosters/bounds, independent of a live review DB lock."""
    from concurrent.futures import ProcessPoolExecutor, as_completed
    import shutil
    import tempfile
    import os
    import duckdb
    from kronos_analyzer.skill_card_use_inference import SkillCardUseInferenceConfig

    output.parent.mkdir(parents=True, exist_ok=True)
    target_diagnostics = output.parent / "skill-inference"
    if output.exists() or target_diagnostics.exists():
        raise FileExistsError("Choose a new replay output or use --compare-only")
    with duckdb.connect(str(baseline), read_only=True) as source:
        teams = source.execute("SELECT team_id,video_id,start_frame,end_frame FROM teams").fetchall()
        members = source.execute("SELECT team_id,student_id FROM team_members ORDER BY slot").fetchall()
    rosters = {}
    for team_id, sid in members:
        rosters.setdefault(team_id, []).append(str(sid))
    with tempfile.TemporaryDirectory(prefix=".replay-", dir=output.parent) as staging:
        stage = Path(staging)
        database = stage / "season.duckdb"
        shutil.copyfile(baseline, database)
        diagnostics = stage / "skill-inference"
        diagnostics.mkdir()
        with duckdb.connect(str(database)) as db:
            db.execute("DELETE FROM skill_card_uses")
            for video_id, in db.execute("SELECT video_id FROM videos").fetchall():
                if video_id not in videos:
                    db.execute("DELETE FROM team_members WHERE team_id IN (SELECT team_id FROM teams WHERE video_id=?)", [video_id])
                    db.execute("DELETE FROM teams WHERE video_id=?", [video_id])
                    db.execute("DELETE FROM videos WHERE video_id=?", [video_id])
            with ProcessPoolExecutor(max_workers=workers) as pool:
                jobs = {pool.submit(_replay_video, video_id, analysis_dir,
                                    {(start,end):team_id for team_id,video,start,end in teams if video==video_id},
                                    rosters,diagnostics):video_id for video_id in videos}
                for ordinal, job in enumerate(as_completed(jobs), 1):
                    rows = job.result()
                    if rows:
                        db.executemany("INSERT INTO skill_card_uses VALUES (?,?,?,?,?)", rows)
                    print(f"Replayed {ordinal}/{len(videos)}: {jobs[job]} ({len(rows)} uses)", flush=True)
            db.execute("UPDATE season_metadata SET exported_at=current_timestamp, skill_use_inference_config_json=?", [json.dumps(SkillCardUseInferenceConfig().to_dict(),sort_keys=True)])
        # The replay only replaces inference, preserving frozen team/review data.
        os.replace(diagnostics, target_diagnostics)
        try:
            os.replace(database, output)
        except BaseException:
            os.replace(target_diagnostics, diagnostics)
            raise

def main():
    import duckdb
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline",type=Path,required=True)
    parser.add_argument("--analysis-dir",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--video",action="append")
    parser.add_argument("--compare-only",action="store_true")
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    baseline=args.baseline.resolve()
    output=args.output.resolve()
    if output.parent == baseline.parent:
        parser.error("Comparison output must use a separate directory from the baseline")
    with duckdb.connect(str(baseline),read_only=True) as db:
        videos=[row[0] for row in db.execute("SELECT video_id FROM videos ORDER BY video_id").fetchall()]
    if args.video:
        unknown=set(args.video)-set(videos)
        if unknown:
            parser.error(f"Videos absent from baseline: {sorted(unknown)}")
        videos=[video for video in videos if video in args.video]
    if not args.compare_only:
        replay(baseline,output,args.analysis_dir,videos,args.workers)
    compare(baseline,output,set(videos))


if __name__ == "__main__":
    main()
