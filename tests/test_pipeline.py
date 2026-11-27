from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packages" / "kronos-shared" / "src"))
sys.path.insert(0, str(ROOT / "packages" / "kronos-train" / "src"))

from kronos_shared import SyntheticClassificationRow  # noqa: E402
from kronos_train.model import compose_star_state_logits  # noqa: E402
from kronos_train.pipeline import (  # noqa: E402
    CanonicalGalleryTensorStore,
    CanonicalPortraitRecord,
    build_loaders,
    evaluate_checkpoint,
    evaluate_retrieval_against_canonical,
    star_boxes_to_normalized_cxcywh,
    train_from_config,
)
from kronos_train.training_config import TrainConfig  # noqa: E402


def make_card_row(character_id: str, *, empty: bool = False) -> SyntheticClassificationRow:
    return SyntheticClassificationRow(
        image_path="images/sample.jpg",
        subset="train",
        mode="classification",
        character_id=character_id,
        portrait_path=None if empty else "portraits/sample.png",
        attack_type=None if empty else "Explosion",
        role=None if empty else "Supporter",
        level=None if empty else 90,
        star_value=None if empty else 3,
        star_color=None if empty else "yellow",
        assist=False,
        starter=False,
        seed=1,
        background_kind="gradient",
        card_box=[0, 0, 10, 10],
        portrait_box=[0, 0, 8, 8],
        empty=empty,
    )


class StarBoxTargetTests(unittest.TestCase):
    def test_valid_box_converts_to_normalized_cxcywh(self) -> None:
        if find_spec("torch") is None:
            self.skipTest("torch is not installed in this environment")
        import torch

        # Box in the bottom-left quadrant of a 224px card.
        star_boxes = torch.tensor([[10.0, 150.0, 90.0, 210.0]], dtype=torch.float32)
        target, valid = star_boxes_to_normalized_cxcywh(star_boxes, image_size=224)

        self.assertTrue(bool(valid[0]))
        cx, cy, w, h = target[0].tolist()
        self.assertAlmostEqual(cx, 50.0 / 224.0, places=5)
        self.assertAlmostEqual(cy, 180.0 / 224.0, places=5)
        self.assertAlmostEqual(w, 80.0 / 224.0, places=5)
        self.assertAlmostEqual(h, 60.0 / 224.0, places=5)

    def test_non_finite_box_is_flagged_invalid_and_zeroed(self) -> None:
        if find_spec("torch") is None:
            self.skipTest("torch is not installed in this environment")
        import torch

        star_boxes = torch.tensor(
            [[10.0, 150.0, 90.0, 210.0], [float("nan")] * 4], dtype=torch.float32
        )
        target, valid = star_boxes_to_normalized_cxcywh(star_boxes, image_size=224)
        self.assertEqual(valid.tolist(), [True, False])
        self.assertEqual(target[1].tolist(), [0.0, 0.0, 0.0, 0.0])


class StarStateCompositionTests(unittest.TestCase):
    def test_composed_layout_is_color_major_digit_minor(self) -> None:
        if find_spec("torch") is None:
            self.skipTest("torch is not installed in this environment")
        import torch

        # blue (index 1) with digit 4 (index 3) must land at state 1 * 5 + 3 = 8.
        digit_logits = torch.tensor([[0.0, 0.0, 0.0, 9.0, 0.0]])
        color_logits = torch.tensor([[0.0, 7.0]])
        state_logits = compose_star_state_logits(digit_logits, color_logits)

        self.assertEqual(state_logits.shape, (1, 10))
        self.assertEqual(int(state_logits.argmax(dim=1)), 8)
        # Composition must be additive: state = color + digit.
        self.assertAlmostEqual(float(state_logits[0, 8]), 16.0, places=5)
        self.assertAlmostEqual(float(state_logits[0, 3]), 9.0, places=5)


class PipelineTests(unittest.TestCase):
    def test_build_loaders_requires_exactly_one_training_source(self) -> None:
        config = TrainConfig()
        with self.assertRaisesRegex(ValueError, "exactly one"):
            build_loaders(config)
        config.data.manifest_path = "manifest.jsonl"
        config.data.webdataset_shards = ["cards.tar"]
        with self.assertRaisesRegex(ValueError, "exactly one"):
            build_loaders(config)

    def test_build_loaders_uses_configured_webdataset_store(self) -> None:
        config = TrainConfig()
        config.data.manifest_path = ""
        config.data.webdataset_shards = ["cards-*.tar"]
        config.data.gallery_count_per_identity = 1
        rows = [
            make_card_row("1001"),
            make_card_row("1001"),
            make_card_row("empty", empty=True),
        ]
        rows[0].subset = "train"
        rows[1].subset = "train"
        rows[2].subset = "train"
        val_row = make_card_row("1001")
        val_row.subset = "val"
        rows.append(val_row)
        image_store = object()

        def dataset_factory(**kwargs):
            return kwargs

        with (
            patch(
                "kronos_train.pipeline.load_webdataset_rows",
                return_value=(rows, image_store, Path("D:/cards")),
            ),
            patch("kronos_train.pipeline.SyntheticCardDataset", side_effect=dataset_factory),
            patch("torch.utils.data.DataLoader", side_effect=lambda dataset, **kwargs: dataset),
        ):
            train_loader, gallery_loader, val_loader, identities, root = build_loaders(config)

        self.assertEqual(identities, ["1001"])
        self.assertEqual(root, Path("D:/cards"))
        self.assertIs(train_loader["image_store"], image_store)
        self.assertIs(gallery_loader["image_store"], image_store)
        self.assertIs(val_loader["image_store"], image_store)

    def test_canonical_evaluation_deduplicates_gallery_identities(self) -> None:
        if find_spec("torch") is None:
            self.skipTest("torch is not installed in this environment")
        import torch

        class Model:
            def eval(self):  # noqa: ANN201
                return self

            def __call__(self, images, labels=None, card_boxes=None, star_boxes=None):  # noqa: ANN001, ANN201
                return {
                    "embedding": torch.tensor([[1.0, 0.0]], device=images.device),
                    "empty_logits": torch.tensor([-10.0], device=images.device),
                    "star_state_logits": torch.tensor([[0.0, 0.0, 10.0] + [0.0] * 7], device=images.device),
                    "assist_logits": torch.tensor([-10.0], device=images.device),
                }

        row = make_card_row("B")
        batch = {
            "images": torch.zeros((1, 3, 8, 8)),
            "identity_indices": torch.zeros(1, dtype=torch.long),
            "empty_labels": torch.zeros(1),
            "non_empty_mask": torch.tensor([True]),
            "star_indices": torch.tensor([2]),
            "star_color_indices": torch.tensor([0]),
            "star_state_indices": torch.tensor([2]),
            "star_slot_indices": torch.zeros((1, 5), dtype=torch.long),
            "assist": torch.tensor([False]),
            "card_boxes": torch.tensor([[0.0, 0.0, 8.0, 8.0]]),
            "star_boxes": torch.tensor([[0.0, 0.0, 1.0, 1.0]]),
            "rows": [row],
        }
        records = [CanonicalPortraitRecord("A", f"a-{index}.png") for index in range(4)]
        records.append(CanonicalPortraitRecord("B", "b.png"))
        gallery = CanonicalGalleryTensorStore(records=records, tensor_batches=[], counts={"A": 4, "B": 1}, source="canonical.tar")
        embeddings = torch.tensor([[0.99, 0.0], [0.98, 0.0], [0.97, 0.0], [0.96, 0.0], [0.95, 0.0]])

        with patch(
            "kronos_train.pipeline.embed_canonical_gallery_tensor_store",
            return_value=(records, embeddings, {"A": 4, "B": 1}),
        ):
            metrics = evaluate_retrieval_against_canonical(
                model=Model(),
                config=TrainConfig(),
                query_loader=[batch],
                canonical_gallery=gallery,
                device=torch.device("cpu"),
            )

        self.assertEqual(metrics["gallery_type"], "canonical_image")
        self.assertEqual(metrics["gallery_image_count"], 5)
        self.assertEqual(metrics["gallery_sample_count"], {"A": 4, "B": 1})
        self.assertEqual(metrics["gallery_missing_query_identity_count"], 0)
        self.assertEqual(metrics["all"]["retrieval_top1"], 0.0)
        self.assertEqual(metrics["all"]["retrieval_top3"], 1.0)

        row.identity_only = True
        row.star_value = None
        row.star_color = None
        with patch("kronos_train.pipeline.embed_canonical_gallery_tensor_store",
                   return_value=(records, embeddings, {"A": 4, "B": 1})):
            identity_metrics = evaluate_retrieval_against_canonical(
                model=Model(), config=TrainConfig(), query_loader=[batch],
                canonical_gallery=gallery, device=torch.device("cpu"))
        self.assertEqual(identity_metrics["all"]["retrieval_top3"], 1.0)
        self.assertIsNone(identity_metrics["all"]["star_accuracy"])
        self.assertIsNone(identity_metrics["all"]["assist_accuracy"])
        row.identity_only = False
        row.stars_only = True
        row.star_value = 3
        row.star_color = "yellow"
        with patch("kronos_train.pipeline.embed_canonical_gallery_tensor_store",
                   return_value=(records, embeddings, {"A": 4, "B": 1})):
            star_metrics = evaluate_retrieval_against_canonical(
                model=Model(), config=TrainConfig(), query_loader=[batch],
                canonical_gallery=gallery, device=torch.device("cpu"))
        self.assertIsNone(star_metrics["all"]["retrieval_top1"])
        self.assertIsNone(star_metrics["all"]["assist_accuracy"])
        self.assertEqual(star_metrics["all"]["star_accuracy"], 1.0)


    def test_training_uses_configured_canonical_webdataset_gallery(self) -> None:
        config = TrainConfig()
        config.data.manifest_path = "D:/fake/portrait_cls/manifest.jsonl"
        config.data.canonical_gallery_webdataset_shards = ["D:/canonical/*.tar"]
        config.trainer.output_dir = tempfile.mkdtemp()
        model = Mock()
        model.to.return_value = model

        with (
            patch(
                "kronos_train.pipeline.build_loaders",
                return_value=(object(), None, object(), ["Airi"], Path("D:/fake/portrait_cls")),
            ) as build_loaders_mock,
            patch(
                "kronos_train.pipeline.load_canonical_gallery_webdataset_tensor_store",
                return_value=object(),
            ) as canonical_store_mock,
            patch("kronos_train.pipeline.build_model", return_value=model),
            patch("kronos_train.pipeline.build_optimizer", return_value=(Mock(), Mock())),
            patch("kronos_train.pipeline.train_one_epoch", return_value={"loss": 0.1}),
            patch(
                "kronos_train.pipeline.evaluate_retrieval_against_canonical",
                return_value={"all": {"retrieval_top1": 1.0, "star_accuracy": 1.0}},
            ) as canonical_eval_mock,
            patch("kronos_train.pipeline.evaluate_retrieval", side_effect=AssertionError("synthetic gallery should not be used")),
            patch("kronos_train.pipeline.save_checkpoint"),
        ):
            train_from_config(config, "cpu", dry_run=True)

        self.assertFalse(build_loaders_mock.call_args.kwargs["use_training_gallery"])
        self.assertEqual(canonical_store_mock.call_args.args[0], ["D:/canonical/*.tar"])
        self.assertIs(canonical_eval_mock.call_args.kwargs["canonical_gallery"], canonical_store_mock.return_value)

    def test_checkpoint_evaluation_uses_webdataset_and_canonical_gallery(self) -> None:
        if find_spec("torch") is None:
            self.skipTest("torch is not installed in this environment")
        import torch

        config = TrainConfig()
        config.data.manifest_path = ""
        config.data.webdataset_shards = ["D:/portrait/*.tar"]
        config.data.canonical_gallery_webdataset_shards = ["D:/canonical/*.tar"]
        rows = [make_card_row("Airi"), make_card_row("empty", empty=True)]
        rows[0].subset = "test"
        rows[1].subset = "test"
        image_store = object()
        output = io.StringIO()

        def dataset_factory(**kwargs):
            return kwargs

        with (
            patch("kronos_train.pipeline.load_model_from_checkpoint", return_value=(object(), config, ["Airi"], torch.device("cpu"))),
            patch("kronos_train.pipeline.load_training_source", return_value=(rows, image_store, Path("D:/portrait"))) as source_mock,
            patch("kronos_train.pipeline.prepare_runtime_subsets", return_value={"gallery": [], "train_query": rows, "val_query": rows, "test_query": rows}),
            patch("kronos_train.pipeline.SyntheticCardDataset", side_effect=dataset_factory),
            patch("torch.utils.data.DataLoader", side_effect=lambda dataset, **kwargs: dataset),
            patch("kronos_train.pipeline.load_canonical_gallery_webdataset_tensor_store", return_value=object()) as canonical_store_mock,
            patch("kronos_train.pipeline.evaluate_retrieval_against_canonical", return_value={"gallery_type": "canonical_image"}) as canonical_eval_mock,
            patch("kronos_train.pipeline.evaluate_retrieval", side_effect=AssertionError("synthetic gallery should not be used")),
            redirect_stdout(output),
        ):
            evaluate_checkpoint(Path("checkpoint.pt"), "test_query", "cpu")

        self.assertIs(source_mock.call_args.args[0], config)
        self.assertEqual(canonical_store_mock.call_args.args[0], ["D:/canonical/*.tar"])
        self.assertIs(canonical_eval_mock.call_args.kwargs["query_loader"]["image_store"], image_store)
        self.assertEqual(json.loads(output.getvalue())["gallery_type"], "canonical_image")

if __name__ == "__main__":
    unittest.main()
