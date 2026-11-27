# Portrait v6 training on the RTX 5070 Ti (16 GB). Run from the kronos repo root:
#   pwsh tools/train_portrait_v6.ps1                # stage 1, init file, star reader
#   pwsh tools/train_portrait_v6.ps1 -SkipStage1    # reuse an existing stage-1 run
# Everything is fp32 on purpose (portrait/star models were trained and scored in fp32).
param([switch]$SkipStage1)
$ErrorActionPreference = "Stop"
$cfg = "packages/kronos-train/configs"

if (-not $SkipStage1) {
    uv run kronos-train train --config "$cfg/arcface_v6_stage1.sample.json" --device cuda
}
uv run python tools/build_star_init.py
uv run kronos-train train --config "$cfg/star_compress_v6.sample.json" --device cuda
