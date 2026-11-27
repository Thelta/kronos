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
            same = before["skill_card"] == after["skill_card"]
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
    from kronos_analyzer.reviewed_export import (
        SKILL_INFERENCE_DIR, release_files, skill_card_uses_source, strip_portrait_prefix,
    )

    def read(path):
        # Either layout: a skill_card_uses table (v4, prefixed skill_card_id) or the
        # per-video skill_card_uses/[<source>/]*.parquet files (v5, skill_card). Teams are keyed by bounds
        # because team ids differ between layouts.
        with duckdb.connect(str(path), read_only=True) as db:
            source = skill_card_uses_source(db, path)
            column = "skill_card" if "skill_card" in {row[0] for row in db.execute(f"DESCRIBE SELECT * FROM {source}").fetchall()} else "skill_card_id"
            team_rows = db.execute("SELECT team_id,video_id,start_frame,end_frame FROM teams").fetchall()
            teams = {(row[1], row[2], row[3]): {"team_id": row[0], "video_id": row[1], "start_frame": row[2], "end_frame": row[3]}
                     for row in team_rows if videos is None or row[1] in videos}
            by_id = {team["team_id"]: key for key, team in teams.items()}
            uses = {key: [] for key in teams}
            for team_id, frame, time, card in db.execute(
                f"SELECT team_id,frame_index,video_time_ms,{column} FROM {source} ORDER BY video_time_ms,frame_index,{column}"
            ).fetchall():
                if team_id in by_id:
                    uses[by_id[team_id]].append({"frame_index": frame, "video_time_ms": time, "skill_card": strip_portrait_prefix(card)})
            return teams, uses

    old_teams, old_uses = read(baseline)
    new_teams, new_uses = read(output)
    reasons, evidence = Counter(), Counter()
    for path in release_files(output.parent / SKILL_INFERENCE_DIR, ".json"):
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
        reports.append({**(new_teams.get(team_id) or old_teams[team_id]),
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


def _replay_video(video_id, source, analysis_dir, exported, rosters, diagnostic_dir):
    from dataclasses import replace
    from kronos_analyzer.analysis_reader import load_video_analysis, aggregate_video_attempts
    from kronos_analyzer.downstream import apply_cost_corrections
    from kronos_analyzer.reviewed_export import release_video_path, strip_portrait_prefix, use_sid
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
    join = load_join()
    observations, unresolved = reconcile_roster_skills(path, loaded.observations, reviewed_rosters, join)
    result = infer_video_skill_card_uses_detailed(
        path, config=replace(SkillCardUseInferenceConfig(), skill_recognition_fps=loaded.analysis_fps),
        resolved_costs_by_team=resolved, observations=observations, summaries=summaries,
        rosters=reviewed_rosters)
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
                use_rows.append([team_id,use["frame_index"],use["video_time_ms"],
                                 use_sid(join,use["skill_card_id"],rosters[team_id]),strip_portrait_prefix(use["skill_card_id"]),
                                 use["copy"],use["auto"],use["dim_start_video_time_ms"],use["dim_end_video_time_ms"],
                                 use["cost_reduction"]])
    evidence["uses"] = [use for use in evidence["uses"]
                        if (use["attempt_index"],use["team_index"]) in accepted]
    path = release_video_path(diagnostic_dir, source, video_id, ".json")
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(evidence,separators=(",",":"))+"\n",encoding="utf-8")
    return use_rows


def replay(baseline, output, analysis_dir, videos, workers=4):
    """Use frozen exported rosters/bounds, independent of a live review DB lock."""
    from concurrent.futures import ProcessPoolExecutor, as_completed
    import shutil
    import tempfile
    import os
    import duckdb
    from kronos_analyzer.reviewed_export import (
        SKILL_CARD_USES_DIR, SKILL_INFERENCE_DIR, V5_SCHEMA_VERSION, migrate_release_to_v5,
        release_video_path, write_skill_card_uses,
    )
    from kronos_analyzer.skill_card_use_inference import SkillCardUseInferenceConfig

    output.parent.mkdir(parents=True, exist_ok=True)
    target_diagnostics = output.parent / SKILL_INFERENCE_DIR
    target_uses = output.parent / SKILL_CARD_USES_DIR
    if output.exists() or target_diagnostics.exists() or target_uses.exists():
        raise FileExistsError("Choose a new replay output or use --compare-only")
    with tempfile.TemporaryDirectory(prefix=".replay-", dir=output.parent) as staging:
        stage = Path(staging)
        database = stage / "season.duckdb"
        shutil.copyfile(baseline, database)
        diagnostics = stage / SKILL_INFERENCE_DIR
        diagnostics.mkdir()
        uses = stage / SKILL_CARD_USES_DIR
        uses.mkdir()
        with duckdb.connect(str(database)) as db:
            # A v4 / earlier-v5 baseline copy is converted to the current layout first, so rosters read from sid.
            # Its own uses are discarded: only the replayed inference is kept.
            migrate_release_to_v5(db, uses_dir=stage / "baseline-uses")
            teams = db.execute("SELECT team_id,video_id,start_frame,end_frame FROM teams").fetchall()
            rosters = {}
            for team_id, sid in db.execute("SELECT team_id,sid FROM team_members ORDER BY slot").fetchall():
                rosters.setdefault(team_id, []).append(str(sid))
            # v4/v5 copies are now v5 (season_metadata); v6 copies keep their seasons table.
            metadata_table = "seasons" if "seasons" in {
                str(row[0]) for row in db.execute("SHOW TABLES").fetchall()} else "season_metadata"
            if metadata_table == "season_metadata":
                db.execute("UPDATE season_metadata SET schema_version=?", [V5_SCHEMA_VERSION])
            sources = {}
            for video_id, source in db.execute("SELECT video_id, CAST(source AS VARCHAR) FROM videos").fetchall():
                sources[video_id] = source
                if video_id not in videos:
                    db.execute("DELETE FROM team_members WHERE team_id IN (SELECT team_id FROM teams WHERE video_id=?)", [video_id])
                    db.execute("DELETE FROM teams WHERE video_id=?", [video_id])
                    db.execute("DELETE FROM videos WHERE video_id=?", [video_id])
            with ProcessPoolExecutor(max_workers=workers) as pool:
                jobs = {pool.submit(_replay_video, video_id, sources[video_id], analysis_dir,
                                    {(start,end):team_id for team_id,video,start,end in teams if video==video_id},
                                    rosters,diagnostics):video_id for video_id in videos}
                for ordinal, job in enumerate(as_completed(jobs), 1):
                    rows = job.result()
                    # One uses file per video, like the export (empty when it has none).
                    path = release_video_path(uses, sources[jobs[job]], jobs[job], ".parquet")
                    path.parent.mkdir(exist_ok=True)
                    write_skill_card_uses(path, rows)
                    print(f"Replayed {ordinal}/{len(videos)}: {jobs[job]} ({len(rows)} uses)", flush=True)
            if metadata_table == "seasons":  # v6 keeps no inference config in the database
                db.execute("UPDATE seasons SET exported_at=current_timestamp")
            else:
                db.execute("UPDATE season_metadata SET exported_at=current_timestamp, skill_use_inference_config_json=?", [json.dumps(SkillCardUseInferenceConfig().to_dict(),sort_keys=True)])
        # The replay only replaces inference, preserving frozen team/review data.
        # The database is the publication marker and moves last.
        os.replace(diagnostics, target_diagnostics)
        try:
            os.replace(uses, target_uses)
            try:
                os.replace(database, output)
            except BaseException:
                os.replace(target_uses, uses)
                raise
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
