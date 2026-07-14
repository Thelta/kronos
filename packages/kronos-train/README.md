# Kronos Train

Training commands for synthetic Blue Archive card recognition.

Typical flow:

1. Generate synthetic card WebDataset shards in `shittim`.
2. Train from the shards; `kronos-train` derives gallery/query subsets internally from `train`/`val`/`test`.
3. Evaluate retrieval and export gallery prototypes.

Skill retrieval notes:

- `evaluate-skill`, confusion analysis, and gallery export accept repeatable `--canonical-shards` overrides.
- `train-skill` validates against `data.canonical_gallery_webdataset_shards` when configured.
- Every canonical skill sample must contain both `skill_card_id` and `character_id`.
- `skill_arcface_v1.sample.json` exposes `data.train_sampler`, which can be set to `balanced_identity_mode` to interleave training rows more evenly by identity and `render_mode`.

YOLO26 detector training is also available, but only for the merged workflow from `re123`: synthetic data plus reviewed real data combined into one Ultralytics-style dataset before training.

## WebDataset training

Character, skill, and YOLO training accept the uncompressed `.tar` shards produced
by `shittim`. Shard settings accept literal paths, glob patterns, and numeric brace
patterns. Images remain encoded in the archives; workers memory-map the shards and
decode only selected samples.

For character or skill training, clear `data.manifest_path` and configure shards:

```json
{
  "data": {
    "manifest_path": "",
    "webdataset_shards": ["D:/datasets/cards/classification-*.tar"]
  }
}
```

Character and skill training use `data.canonical_gallery_webdataset_shards`
for canonical validation. The configured
canonical gallery is used for epoch validation, early stopping, best-checkpoint selection,
and `evaluate` after loading the checkpoint.

The included portrait config is runnable against the local canonical archives:

```json
{
  "data": {
    "manifest_path": "",
    "webdataset_shards": ["D:/kronos-training/portrait_cls/classification-*.tar"],
    "canonical_gallery_webdataset_shards": ["D:/kronos-training/portrait-canonical/portrait-canonical-*.tar"]
  }
}
```

For YOLO, select the archive source explicitly. WebDataset mode consumes only the
configured shards and does not merge the legacy reviewed-real directories:

```json
{
  "dataset": {
    "source_type": "webdataset",
    "webdataset_shards": ["D:/datasets/detection/detection-*.tar"]
  }
}
```

`prepare-yolo` validates the shard components and splits, then writes only
`data.yaml` and `dataset_manifest.json`. Training reads images and labels directly
from the archives through the pinned Ultralytics 8.4.53 adapter.

Portrait and skill evaluation and gallery export support archive-backed checkpoints.
When separate canonical shards are absent, gallery export can use the gallery subset
from the main training WebDataset.

## ONNX export

Export any training checkpoint with the same command and select its model family explicitly:

```powershell
uv run --package kronos-train kronos-train export-onnx `
  --kind character `
  --checkpoint training_runs/kronos_arcface/best.pt `
  --output outputs/kronos_arcface.onnx

uv run --package kronos-train kronos-train export-onnx `
  --kind skill `
  --checkpoint training_runs/kronos_skill_arcface/best.pt `
  --output outputs/kronos_skill_arcface.onnx

uv run --package kronos-train kronos-train export-onnx `
  --kind yolo `
  --checkpoint training_runs/yolo/portrait_merged_yolo26n/weights/best.pt `
  --output outputs/portrait_detector.onnx `
  --image-size 1280
```

ArcFace input is RGB `float32` in `NCHW` layout at the checkpoint's configured image size, normalized with ImageNet mean `[0.485, 0.456, 0.406]` and standard deviation `[0.229, 0.224, 0.225]`. Exports use a dynamic batch dimension by default; pass `--fixed-batch` for a fixed batch of one. The command validates the finished ONNX graph and embeds preprocessing metadata and the ArcFace identity ordering.

ArcFace exports also embed `data.inference_batch_size`, which defaults to 512 and is
independent of the training loader's `data.batch_size`. Inference-side artifact
builders use that value when the ONNX batch dimension is dynamic; fixed-batch graphs
use their declared batch dimension instead.
