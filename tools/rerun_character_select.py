"""Re-run character-select extraction on an existing analysis artifact.

Only frames already classified ``character_select`` are touched: their stored
OCR lines are reused, the frames are decoded from the source video for the star
crops, and ``extract_students`` plus ``detect_selected_squad_in_dump`` rewrite
each frame's ``scene_payload_json`` (students and ``selected_squad``) and its
diagnostics. The artifact is then re-normalized so team segments and
rosters reflect the new payloads. No other scene is re-analyzed, and scene
classification is not re-run.

By default the artifact is copied to ``--out`` and the copy is modified; pass
``--in-place`` to modify the original.

Run with the repository environment (TorchCodec needs the shared FFmpeg on
PATH; use PowerShell on Windows):

    uv run python tools/rerun_character_select.py <artifact> --out <copy>
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def _select_frames(connection):
    return connection.execute(
        "SELECT frame_index, image_name, ocr_lines_json, scene_payload_json "
        "FROM frame_events WHERE scene = 'character_select' ORDER BY frame_index"
    ).fetchall()


def _decode(video_path: Path, frame_indices: list[int], device: str, batch: int = 16):
    """Yield (frame_index, BGR image) exactly as the analyzer materializes them."""
    from torchcodec.decoders import VideoDecoder, set_cuda_backend

    from kronos_analyzer.video import (
        ANALYSIS_FRAME_SIZE,
        _resize_video_frame_tensor,
        _torchcodec_tensor_to_bgr,
    )

    options = {"dimension_order": "NHWC", "seek_mode": "exact", "device": device}
    if device.startswith("cuda"):
        # Same backend choice as kronos_analyzer.video: the FFmpeg CUDA backend
        # matches CPU colours on Windows; the default CUDA backend does not.
        with set_cuda_backend("ffmpeg"):
            decoder = VideoDecoder(str(video_path), **options)
    else:
        decoder = VideoDecoder(str(video_path), **options)
    for start in range(0, len(frame_indices), batch):
        chunk = frame_indices[start:start + batch]
        frames = decoder.get_frames_at(indices=chunk)
        for offset, frame_index in enumerate(chunk):
            tensor = _resize_video_frame_tensor(frames.data[offset], ANALYSIS_FRAME_SIZE)
            yield frame_index, _torchcodec_tensor_to_bgr(tensor)


def _roster_summary(connection) -> list[tuple]:
    return connection.execute(
        "SELECT attempt_index, team_index, started_frame_index, roster_json "
        "FROM raid_team_segments ORDER BY started_frame_index"
    ).fetchall()


def _names(payload_json: str | None) -> list[tuple[int, str, object]]:
    payload = json.loads(payload_json) if payload_json else {}
    return [
        (int(s.get("slot_index") or 0), str(s.get("raw_name") or ""), s.get("eligible"))
        for s in payload.get("students") or []
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("artifact", type=Path)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--out", type=Path, help="write a modified copy here")
    target.add_argument("--in-place", action="store_true")
    parser.add_argument("--device", default="cuda", help="video decode device (cuda or cpu)")
    parser.add_argument("--verbose", action="store_true", help="print every changed frame")
    args = parser.parse_args(argv)

    import duckdb

    from kronos_analyzer.analysis_diagnostics import build_character_select_diagnostics
    from kronos_analyzer.analysis_normalization import normalize_analysis_database
    from kronos_analyzer.analysis_reader import _load_ocr_lines
    from kronos_analyzer.character_select import detect_selected_squad_in_dump, extract_students
    from kronos_analyzer.config import CHARACTER_SELECT_CONFIG
    from kronos_analyzer.formation_frames import is_deployable_formation_frame
    from kronos_analyzer.ocr_engine import OCRBackendConfig, create_ocr_engine
    from kronos_analyzer.schemas import OCRDump

    source = args.artifact.resolve()
    artifact = source
    if args.out is not None:
        artifact = args.out.resolve()
        artifact.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, artifact)

    connection = duckdb.connect(str(artifact))
    video_path, raid_boss = connection.execute(
        "SELECT source_video_path, raid_boss FROM analysis_run").fetchone()
    rows = _select_frames(connection)
    before_rosters = _roster_summary(connection)
    print(f"{artifact.name}: {len(rows)} character_select frames; video {video_path}", flush=True)

    engine = create_ocr_engine(OCRBackendConfig())
    by_index = {int(row[0]): row for row in rows}
    changed = ineligible = 0
    squads: dict[int | None, int] = {}
    updates: list[tuple[str, str | None, int]] = []
    for done, (frame_index, image) in enumerate(
            _decode(Path(video_path), sorted(by_index), args.device), 1):
        if done % 20 == 0:
            print(f"  {done}/{len(by_index)} frames", flush=True)
        _, image_name, ocr_json, old_payload = by_index[frame_index]
        lines = list(_load_ocr_lines(ocr_json, artifact, frame_index))
        dump = OCRDump(
            image=image_name,
            line_count=len(lines),
            combined_text="\n".join(line.text for line in lines),
            lines=lines,
        )
        students, star_results = extract_students(
            dump=dump,
            image_array=image,
            image_stem=Path(image_name).stem,
            output_dir=None,
            engine=engine,
            config=CHARACTER_SELECT_CONFIG,
            model_preset="mobile",
        )
        squad = detect_selected_squad_in_dump(dump, image, CHARACTER_SELECT_CONFIG)
        squads[squad.selected_squad] = squads.get(squad.selected_squad, 0) + 1
        payload = json.dumps(
            {"students": [asdict(student) for student in students],
             "selected_squad": squad.selected_squad}, ensure_ascii=False)
        diagnostics = build_character_select_diagnostics(
            dump, star_results=star_results, squad_selection=squad)
        updates.append((payload, json.dumps(diagnostics, ensure_ascii=False) if diagnostics else None,
                        frame_index))
        if not is_deployable_formation_frame(students):
            ineligible += 1
        old_names = [(s, n) for s, n, _ in _names(old_payload)]
        new_names = [(s, n) for s, n, _ in _names(payload)]
        if old_names != new_names:
            changed += 1
            if args.verbose:
                print(f"  frame {frame_index}: {old_names} -> {new_names}")

    connection.executemany(
        "UPDATE frame_events SET scene_payload_json = ?, scene_diagnostics_json = ? "
        "WHERE frame_index = ?", updates)
    connection.close()
    print(f"re-extracted {len(updates)} frames; slot names changed on {changed}; "
          f"not deployable (参加不可) {ineligible}; selected squad "
          + ", ".join(f"{key}: {count}" for key, count in sorted(
              squads.items(), key=lambda item: (item[0] is None, item[0] or 0))))

    normalize_analysis_database(artifact, raid_boss=raid_boss)

    connection = duckdb.connect(str(artifact), read_only=True)
    after_rosters = _roster_summary(connection)
    connection.close()
    print("segments before:", len(before_rosters), "after:", len(after_rosters))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
