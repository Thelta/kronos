#!/usr/bin/env python
"""Star-reader debug report: compare portrait checkpoints part by part.

The star branch is two independent modules joined only by box coordinates:
a locator (image -> normalized star box) and a reader (crop -> star state).
This report scores them separately so a change can be traced to one part:

* swap matrix   - every reader run on every locator's boxes, on real S89 cards
* locators      - box spread on real cards, offset from the other locators,
                  and IoU / centre error against the true box on synthetic cards
* readers       - real accuracy by class and unknown cut-off; synthetic readable
                  accuracy clean and small/compressed; P(unknown) by star-switch
                  dominance band
* error gallery - per checkpoint, each real misread: the card with its box, the
                  exact crop the reader saw, top answers and hints

Real cards are the recognized thumbnail slots aligned to reviewed roster truth
(a thumbnail shows yellow 5 for blue students, so yellow 5 matches any blue
truth). Building them reads every thumbnail analysis; --real-cache keeps them.

Usage:
  python tools/star_debug_report.py --out star_report.html \
      --model old=training_runs/kronos_arcface/best.pt \
      --model control=training_runs/kronos_arcface_v3_stage2_control10/best.pt \
      [--review-store outputs/roster-review/S89.duckdb] [--path-map D:\\projects\\kronos=F:\\projects\\kronos] \
      [--synthetic "F:/kronos-training/portrait_cls_v3/classification-test-*.tar"] \
      [--real-cache tmp/star_real_cards.pkl] [--cutoff 0.5] [--device cuda]
"""
from __future__ import annotations

import argparse
import base64
import collections
import contextlib
import glob
import html
import json
import pickle
import statistics
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATES = tuple(f"{c}_{v}" for c in ("yellow", "blue") for v in range(1, 6)) + ("unknown",)
UNKNOWN = len(STATES) - 1
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
DEGRADATIONS = (("clean", None, None), ("90px q60", 90, 60), ("70px q50", 70, 50))
DOMINANCE_BANDS = ((0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.01))
CUTOFFS = (0.5, 0.7, 0.9)


# ---------------------------------------------------------------- pure helpers

def star_matches(truth: str, pred: str) -> bool:
    """A thumbnail shows yellow 5 for a blue student; the blue level is external."""
    return pred == truth or (pred == "yellow_5" and truth.startswith("blue"))


def decide(probabilities, cutoff: float) -> str:
    """Unknown only when its probability reaches the cut-off, else the best readable state."""
    if len(probabilities) > UNKNOWN and probabilities[UNKNOWN] >= cutoff:
        return STATES[UNKNOWN]
    readable = list(probabilities[:UNKNOWN])
    return STATES[readable.index(max(readable))]


def box_iou(a, b) -> float:
    """IoU of two (cx, cy, w, h) boxes."""
    ax0, ay0, ax1, ay1 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx0, by0, bx1, by1 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    inter = max(0.0, min(ax1, bx1) - max(ax0, bx0)) * max(0.0, min(ay1, by1) - max(ay0, by0))
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def centre_offset(box, reference) -> float:
    """Distance between box centres in units of the reference box size."""
    dx = (box[0] - reference[0]) / reference[2]
    dy = (box[1] - reference[1]) / reference[3]
    return (dx * dx + dy * dy) ** 0.5


def dominance_band(dominance: float) -> tuple[float, float] | None:
    return next((band for band in DOMINANCE_BANDS if band[0] <= dominance < band[1]), None)


# ---------------------------------------------------------------- data

@contextlib.contextmanager
def mapped_paths(path_map: list[tuple[str, str]]):
    """Thumbnail analyses store absolute image paths from wherever they ran;
    rewrite those prefixes while hashing and reading the source images."""
    from kronos_analyzer.skill_review import thumbnail

    original = thumbnail.file_hash

    def file_hash(path):
        return original(remap(str(path), path_map))

    thumbnail.file_hash = file_hash
    try:
        yield
    finally:
        thumbnail.file_hash = original


def remap(path: str, path_map: list[tuple[str, str]]) -> str:
    for old, new in path_map:
        if path.lower().startswith(old.lower()):
            return new + path[len(old):]
    return path


def load_real_cards(review_store: str, path_map: list[tuple[str, str]]) -> tuple[list[dict], collections.Counter]:
    import cv2

    from kronos_analyzer.roster_review.stars import decode
    from kronos_analyzer.skill_review import thumbnail
    from kronos_analyzer.skill_review.star_review import sources_with_stars

    sources = sources_with_stars(review_store)
    marks = thumbnail.evidence_marks(review_store, sources)
    skipped: collections.Counter = collections.Counter()
    cards = []
    with mapped_paths(path_map):
        for source in sources:
            try:
                frozen = thumbnail.read_source(source, marks[source["video"]])
            except (OSError, ValueError) as exc:
                skipped[str(exc).split(":")[0][:60]] += 1
                continue
            image = cv2.imread(remap(frozen["image_path"], path_map))
            for team in frozen["teams"]:
                for slot in team["slots"]:
                    sid = str(slot["student_id"])
                    if slot["state"] != "recognized" or sid not in team["members"]:
                        continue
                    truth = decode(team["stars"].get(sid))
                    if truth is None:
                        continue
                    x1, y1, x2, y2 = (slot[k] for k in ("box_x1", "box_y1", "box_x2", "box_y2"))
                    cards.append(dict(crop=image[y1:y2, x1:x2].copy(), truth=f"{truth.color}_{truth.count}",
                                      video=frozen["video"], character=slot["character_id"], width=x2 - x1))
    return cards, skipped


def load_synthetic_cards(pattern: str) -> list[dict]:
    import cv2
    import numpy as np

    cards = []
    for shard in sorted(glob.glob(pattern)):
        with tarfile.open(shard) as tar:
            for name in tar.getnames():
                if not name.endswith(".json"):
                    continue
                meta = json.load(tar.extractfile(name))
                if meta["empty"]:
                    continue
                image = cv2.imdecode(np.frombuffer(tar.extractfile(name[:-5] + ".jpg").read(), np.uint8), 1)
                h, w = image.shape[:2]
                x0, y0, x1, y1 = meta["star_box"]
                card = dict(image=image, box=((x0 + x1) / 2 / w, (y0 + y1) / 2 / h, (x1 - x0) / w, (y1 - y0) / h),
                            truth=None, dominance=1.0, dominant=None)
                if meta.get("star_yellow_alpha") is not None:
                    yellow, blue = meta["star_yellow_alpha"], meta["star_blue_alpha"]
                    card["dominance"] = max(yellow, blue)
                    card["dominant"] = f"yellow_{meta['star_yellow_value']}" if yellow >= blue else f"blue_{meta['star_blue_value']}"
                elif meta.get("star_unknown"):
                    card["truth"] = STATES[UNKNOWN]
                else:
                    card["truth"] = f"{meta['star_color']}_{meta['star_value']}"
                cards.append(card)
    return cards


def degrade(image, width, quality):
    import cv2

    if width is None:
        return image
    height = round(image.shape[0] * width / image.shape[1])
    small = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    return cv2.imdecode(cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, quality])[1], 1)


# ---------------------------------------------------------------- models

def load_model(path: str, device):
    import torch

    sys.path.insert(0, str(ROOT / "packages" / "kronos-train" / "src"))
    from kronos_train.model import build_model
    from kronos_train.training_config import config_from_dict

    payload = torch.load(path, map_location="cpu", weights_only=False)
    config = config_from_dict(payload["config"])
    config.model.pretrained = False
    model = build_model(config, len(payload["identities"]))
    model.load_state_dict(payload["model_state"])
    return model.eval().to(device)


def to_tensor(images, device):
    import cv2
    import numpy as np
    import torch

    mean, std = np.array(MEAN, np.float32), np.array(STD, np.float32)
    batch = []
    for image in images:
        interp = cv2.INTER_AREA if max(image.shape[:2]) > 224 else cv2.INTER_LINEAR
        rgb = cv2.cvtColor(cv2.resize(image, (224, 224), interpolation=interp), cv2.COLOR_BGR2RGB)
        batch.append(((rgb.astype(np.float32) / 255 - mean) / std).transpose(2, 0, 1))
    return torch.tensor(np.stack(batch), device=device)


def read_states(model, images, boxes):
    """Reader probabilities over the 11 states for the given boxes (10-state readers get P(unknown) = 0)."""
    import torch

    from kronos_train.model import compose_star_state_logits

    probabilities = compose_star_state_logits(*model.classify_star(model.crop_star(images, boxes))).softmax(1)
    if probabilities.shape[1] == UNKNOWN:
        probabilities = torch.cat([probabilities, probabilities.new_zeros((len(probabilities), 1))], dim=1)
    return probabilities


def run_pairs(models: dict, images: list, pairs: list[tuple[str, str]], device, batch_size=128):
    """Boxes from every locator and probabilities for each (reader, locator) pair."""
    import torch

    boxes = {name: [] for name in models}
    probabilities = {pair: [] for pair in pairs}
    with torch.no_grad():
        for start in range(0, len(images), batch_size):
            batch = to_tensor(images[start : start + batch_size], device)
            located = {name: model.locate_star(batch) for name, model in models.items()}
            for name, box in located.items():
                boxes[name].extend(box.cpu().tolist())
            for reader, locator in pairs:
                probabilities[(reader, locator)].extend(read_states(models[reader], batch, located[locator]).cpu().tolist())
    return boxes, probabilities


# ---------------------------------------------------------------- report

def png(image) -> str:
    import cv2

    return "data:image/png;base64," + base64.b64encode(cv2.imencode(".png", image)[1].tobytes()).decode()


def table(header: list[str], rows: list[list]) -> str:
    head = "".join(f"<th>{html.escape(str(h))}</th>" for h in header)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
    return f"<table><tr>{head}</tr>{body}</table>"


def pct(value) -> str:
    return "–" if value is None else f"{100 * value:.1f}%"


def error_tile(card, model, box, probabilities, consensus, device) -> str:
    """The card with the located box and crop region, and the exact crop the reader saw."""
    import cv2
    import numpy as np
    import torch

    image = card["crop"]
    h, w = image.shape[:2]
    scale = 160 / h
    shown = cv2.resize(image, (max(1, round(w * scale)), 160), interpolation=cv2.INTER_CUBIC)
    cx, cy, bw, bh = box
    cv2.rectangle(shown, (round((cx - bw / 2) * w * scale), round((cy - bh / 2) * h * scale)),
                  (round((cx + bw / 2) * w * scale), round((cy + bh / 2) * h * scale)), (255, 255, 0), 1)
    ex, ey = 1 + 2 * model.star_box_expand_x, 1 + 2 * model.star_box_expand_y
    cv2.rectangle(shown, (round((cx - bw * ex / 2) * w * scale), round((cy - bh * ey / 2) * h * scale)),
                  (round((cx + bw * ex / 2) * w * scale), round((cy + bh * ey / 2) * h * scale)), (0, 200, 255), 1)
    with torch.no_grad():
        crop = model.crop_star(to_tensor([image], device), torch.tensor([box], device=device))[0].cpu().numpy()
    crop = ((crop.transpose(1, 2, 0) * np.array(STD) + np.array(MEAN)).clip(0, 1) * 255).astype(np.uint8)
    crop = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_RGB2BGR), (160, 160), interpolation=cv2.INTER_NEAREST)
    ranked = sorted(range(len(probabilities)), key=probabilities.__getitem__, reverse=True)[:3]
    top = ", ".join(f"{STATES[i]} {probabilities[i]:.2f}" for i in ranked)
    hints = f"card {card['width']}px · box offset from other locators {centre_offset(box, consensus):.2f} box · P(unknown) {probabilities[UNKNOWN]:.2f}"
    return (f"<div class=tile><img src='{png(shown)}'><img src='{png(crop)}'>"
            f"<div><b>truth {card['truth']}</b> → {html.escape(top)}</div>"
            f"<div class=hint>{html.escape(card['video'])} {html.escape(str(card['character']))} · {html.escape(hints)}</div></div>")


def build_report(args) -> str:
    import torch

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    models = {name: load_model(path, device) for name, path in args.model}
    names = list(models)
    sections = []

    # Real cards.
    if args.real_cache and Path(args.real_cache).is_file():
        real, skipped = pickle.load(open(args.real_cache, "rb"))
    else:
        real, skipped = load_real_cards(args.review_store, args.path_map)
        if args.real_cache:
            Path(args.real_cache).parent.mkdir(parents=True, exist_ok=True)
            pickle.dump((real, skipped), open(args.real_cache, "wb"))
    pairs = [(reader, locator) for reader in names for locator in names]
    real_boxes, real_probs = run_pairs(models, [c["crop"] for c in real], pairs, device)

    def real_accuracy(probabilities, cutoff, subset=None):
        idx = subset if subset is not None else range(len(real))
        return statistics.fmean(star_matches(real[i]["truth"], decide(probabilities[i], cutoff)) for i in idx)

    sections.append(f"<h2>Real S89 cards</h2><p>{len(real)} cards; sources skipped: "
                    f"{html.escape(', '.join(f'{k} ({v})' for k, v in skipped.items()) or 'none')}</p>")
    sections.append("<h3>Swap matrix: reader (row) on locator (column), cut-off "
                    f"{args.cutoff}</h3>" + table(["reader \\ locator"] + names,
                    [[f"<b>{r}</b>"] + [pct(real_accuracy(real_probs[(r, loc)], args.cutoff)) for loc in names] for r in names]))

    consensus = [tuple(statistics.median(real_boxes[n][i][k] for n in names) for k in range(4)) for i in range(len(real))]
    rows = []
    for name in names:
        boxes = real_boxes[name]
        rows.append([f"<b>{name}</b>"] + [f"{statistics.fmean(b[k] for b in boxes):.3f} ± {statistics.pstdev(b[k] for b in boxes):.3f}" for k in range(4)]
                    + [f"{statistics.median(centre_offset(b, c) for b, c in zip(boxes, consensus)):.3f}"])
    sections.append("<h3>Locators on real cards (normalized cx, cy, w, h)</h3>"
                    + table(["locator", "cx", "cy", "w", "h", "median offset from consensus (box sizes)"], rows))

    classes = sorted({c["truth"] for c in real})
    rows = []
    for name in names:
        own = real_probs[(name, name)]
        rows.append([f"<b>{name}</b>"] + [pct(real_accuracy(own, cutoff)) for cutoff in CUTOFFS]
                    + [pct(statistics.fmean(decide(p, 0.5) == STATES[UNKNOWN] for p in own))]
                    + [pct(real_accuracy(own, args.cutoff, [i for i, c in enumerate(real) if c["truth"] == k])) for k in classes])
    sections.append("<h3>Readers on their own locator</h3>" + table(
        ["model"] + [f"acc @ {c}" for c in CUTOFFS] + ["called unknown @0.5"] + [f"{k} (n={sum(c['truth'] == k for c in real)})" for k in classes], rows))

    # Synthetic cards.
    if args.synthetic:
        synthetic = load_synthetic_cards(args.synthetic)
        readable = [i for i, c in enumerate(synthetic) if c["truth"] not in (None, STATES[UNKNOWN])]
        switch = [i for i, c in enumerate(synthetic) if c["dominant"] is not None]
        loc_rows, read_rows, band_rows = [], [], []
        for label, width, quality in DEGRADATIONS:
            images = [degrade(c["image"], width, quality) for c in synthetic]
            boxes, probabilities = run_pairs(models, images, [(n, n) for n in names], device)
            for name in names:
                ious = [box_iou(b, c["box"]) for b, c in zip(boxes[name], synthetic)]
                offsets = [centre_offset(b, c["box"]) for b, c in zip(boxes[name], synthetic)]
                loc_rows.append([f"<b>{name}</b>", label, f"{statistics.fmean(ious):.3f}", f"{statistics.median(offsets):.3f}",
                                 pct(statistics.fmean(o > 0.25 for o in offsets))])
                own = probabilities[(name, name)]
                read_rows.append([f"<b>{name}</b>", label,
                                  pct(statistics.fmean(decide(own[i], args.cutoff) == synthetic[i]["truth"] for i in readable)),
                                  pct(statistics.fmean(decide(own[i], args.cutoff) == STATES[UNKNOWN] for i in readable))])
                cells = []
                for band in DOMINANCE_BANDS:
                    idx = [i for i in switch if dominance_band(synthetic[i]["dominance"]) == band]
                    cells.append("–" if not idx else f"{statistics.fmean(own[i][UNKNOWN] for i in idx):.2f} / "
                                 f"{pct(statistics.fmean(decide(own[i], args.cutoff) == synthetic[i]['dominant'] for i in idx))}")
                band_rows.append([f"<b>{name}</b>", label] + cells)
        sections.append(f"<h2>Synthetic cards</h2><p>{len(synthetic)} cards from {html.escape(args.synthetic)}: "
                        f"{len(readable)} readable, {len(switch)} star-switch frames</p>")
        sections.append("<h3>Locators against the true star box</h3>"
                        + table(["locator", "cards", "mean IoU", "median centre error (box sizes)", "centre error > 0.25"], loc_rows))
        sections.append(f"<h3>Readers on readable cards (cut-off {args.cutoff})</h3>"
                        + table(["model", "cards", "accuracy", "called unknown"], read_rows))
        if switch:
            sections.append("<h3>Star-switch frames by dominant opacity: mean P(unknown) / read as dominant star</h3>"
                            + table(["model", "cards"] + [f"{lo:.1f}–{min(hi, 1.0):.1f}" for lo, hi in DOMINANCE_BANDS], band_rows))

    # Error galleries.
    for name in names:
        own = real_probs[(name, name)]
        wrong = [i for i in range(len(real)) if not star_matches(real[i]["truth"], decide(own[i], args.cutoff))]
        groups = collections.defaultdict(list)
        for i in wrong:
            groups[(real[i]["truth"], decide(own[i], args.cutoff))].append(i)
        parts = [f"<h2>Errors: {html.escape(name)} ({len(wrong)})</h2>"
                 "<p class=hint>Cyan: located box. Orange: crop region the reader samples. Right: the crop it saw.</p>"]
        for (truth, pred), idx in sorted(groups.items(), key=lambda kv: -len(kv[1])):
            tiles = "".join(error_tile(real[i], models[name], real_boxes[name][i], own[i], consensus[i], device)
                            for i in idx[: args.max_tiles])
            parts.append(f"<h3>{truth} → {pred} ({len(idx)})</h3><div class=grid>{tiles}</div>")
        sections.append("".join(parts))

    style = ("body{font:13px system-ui,sans-serif;margin:16px;color:#222}table{border-collapse:collapse;margin:8px 0}"
             "td,th{border:1px solid #ccc;padding:3px 7px;text-align:right}th{background:#f2f2f2}"
             ".grid{display:flex;flex-wrap:wrap;gap:8px}.tile{border:1px solid #ddd;padding:4px;max-width:360px}"
             ".tile img{height:160px;margin-right:4px}.hint{color:#666;font-size:11px}")
    models_list = "".join(f"<li><b>{html.escape(n)}</b>: {html.escape(p)}</li>" for n, p in args.model)
    return (f"<!doctype html><meta charset=utf-8><title>Star debug report</title><style>{style}</style>"
            f"<h1>Star debug report</h1><ul>{models_list}</ul>" + "".join(sections))


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", required=True, type=lambda s: tuple(s.split("=", 1)),
                    help="name=checkpoint.pt; repeat to compare")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--review-store", default="outputs/roster-review/S89.duckdb")
    ap.add_argument("--path-map", action="append", default=[], type=lambda s: tuple(s.split("=", 1)),
                    help="OLD=NEW prefix rewrite for thumbnail image paths stored in analyses")
    ap.add_argument("--synthetic", default=None, help="glob of classification test shards")
    ap.add_argument("--real-cache", default=None)
    ap.add_argument("--cutoff", type=float, default=0.5, help="P(unknown) needed to answer unknown")
    ap.add_argument("--max-tiles", type=int, default=12)
    ap.add_argument("--device", default="cuda")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    args.out.write_text(build_report(args), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
