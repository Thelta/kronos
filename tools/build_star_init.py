"""Build a star-reader init checkpoint: identity weights from a stage-1 run plus
the star locator from an older checkpoint.

This reproduces ``training_runs/star_gap_inits/v3ids_oldloc.pt`` (verified
tensor-for-tensor): every non-locator tensor comes from the stage-1 checkpoint,
every ``star_locator_*`` tensor from the July ``kronos_arcface`` checkpoint.
The identity list and config come from the stage-1 checkpoint.
"""
from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    import torch

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage1", type=Path, default=Path("training_runs/kronos_arcface_v6_stage1/best.pt"))
    ap.add_argument("--locator", type=Path, default=Path("training_runs/kronos_arcface/best.pt"))
    ap.add_argument("--output", type=Path, default=Path("training_runs/star_gap_inits/v6ids_oldloc.pt"))
    args = ap.parse_args()

    payload = torch.load(args.stage1, map_location="cpu", weights_only=False)
    locator = torch.load(args.locator, map_location="cpu", weights_only=False)["model_state"]
    state = dict(payload["model_state"])
    replaced = 0
    for key in state:
        if key.startswith("star_locator") and key in locator and locator[key].shape == state[key].shape:
            state[key] = locator[key]
            replaced += 1
    if replaced == 0:
        raise SystemExit("no star_locator tensors replaced; wrong checkpoints?")
    payload["model_state"] = state
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.output)
    print(f"wrote {args.output} ({replaced} locator tensors from {args.locator}, identities={len(payload['identities'])})")


if __name__ == "__main__":
    main()
