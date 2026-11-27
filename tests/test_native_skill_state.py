from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packages/kronos-train/src"))
sys.path.insert(0, str(ROOT / "packages/kronos-shared/src"))

from kronos_shared import SkillClassificationRow, NATIVE_SKILL_STATES, NATIVE_SKILL_COMBINATIONS, derived_skill_flags
from kronos_shared.synthetic import skill_row_from_dict
from kronos_train.skill_data import collate_samples, native_label_coverage, SkillClassificationDataset
from kronos_train.skill_training_config import SkillTrainConfig, skill_config_from_dict
from kronos_train.skill_pipeline import compute_losses, load_checkpoint, NativeSkillMetrics, save_checkpoint
from kronos_train.skill_model import build_skill_model
from kronos_analyzer.inference_layers import SkillArcFaceLayer, ArcFaceModelConfig
from kronos_analyzer.ort_runtime import OrtSessionBinding


def row(state=None, copy=None):
    empty = state == "empty"
    return SkillClassificationRow(image_path="x.png", subset="train", mode="classification", character_id=None if empty else "A", assist=False, seed=1, background_kind="solid", card_box=[0,0,4,4], portrait_box=[0,0,4,4], empty=empty, native_state=state, native_copy_state=copy)


class NativeSkillTests(unittest.TestCase):
    def test_nine_combinations_roundtrip_and_derived_flags(self):
        self.assertEqual(len(NATIVE_SKILL_COMBINATIONS), 9)
        rows = [row(state, copy) for state, copy in NATIVE_SKILL_COMBINATIONS]
        self.assertEqual(sum(native_label_coverage(rows, require_complete=True).values()), 9)
        for item in rows:
            restored = skill_row_from_dict(json.loads(json.dumps(item.to_dict())))
            self.assertEqual(restored, item)
            self.assertEqual(sum(derived_skill_flags(item.native_state).values()), 1)
        self.assertFalse(row("empty").native_copy_state)
        unlabeled_empty = SkillClassificationRow(image_path="x.png", subset="train", mode="classification", character_id=None, assist=False, seed=1, background_kind="solid", card_box=[0,0,4,4], portrait_box=[0,0,4,4], empty=True)
        self.assertEqual((unlabeled_empty.native_state, unlabeled_empty.native_copy_state), ("empty", False))

    def test_invalid_native_labels_and_contradictions(self):
        for state, copy in (("invalid", False), ("normal", 1), ("empty", True)):
            with self.subTest(state=state, copy=copy), self.assertRaises(ValueError):
                row(state, copy)
        for change in ({"native_state": "empty"}, {"empty": True}, {"character_id": "empty", "skill_card_id": "A"}):
            payload = row("normal", False).to_dict(); payload.update(change)
            with self.assertRaises(ValueError):
                skill_row_from_dict(payload)
        with self.assertRaisesRegex(ValueError, "all five native states"):
            native_label_coverage([row("normal", False), row("empty", False)], require_complete=True)

    def test_omitted_labels_mask_state_and_copy_without_render_inference(self):
        import torch
        from PIL import Image
        with tempfile.TemporaryDirectory() as temp:
            Image.new("RGB", (4,4)).save(Path(temp) / "x.png")
            item = row(); item.render_mode = "full_color_flash"
            with patch("kronos_train.skill_data.build_transforms", return_value=lambda image: torch.zeros(3,4,4)):
                dataset = SkillClassificationDataset(rows=[item, row("empty")], dataset_root=Path(temp), identity_to_index={"A":0}, image_size=4)
            batch = collate_samples([dataset[0], dataset[1]])
        self.assertEqual(batch["state_labels"].tolist(), [-1,4])
        self.assertEqual(batch["state_mask"].tolist(), [False,True])
        self.assertEqual(batch["copy_mask"].tolist(), [False,False])

    def test_masked_losses_and_zero_supervision_backward(self):
        import torch
        config = SkillTrainConfig()
        outputs = {"identity_logits": torch.randn(3,2,requires_grad=True), "state_logits": torch.randn(3,5,requires_grad=True), "copy_logits": torch.randn(3,requires_grad=True)}
        batch = {"identity_indices": torch.tensor([0,-1,1]), "state_labels": torch.tensor([1,4,-1]), "copy_labels": torch.tensor([1.,0.,-1.]), "non_empty_mask": torch.tensor([True,False,True]), "state_mask": torch.tensor([True,True,False]), "copy_mask": torch.tensor([True,False,False])}
        loss, metrics = compute_losses(config, outputs, batch); loss.backward()
        self.assertEqual(outputs["state_logits"].grad[2].abs().sum().item(), 0)
        self.assertEqual(outputs["copy_logits"].grad[1:].abs().sum().item(), 0)
        self.assertEqual(set(metrics), {"identity_loss", "state_loss", "copy_loss"})
        for key in ("non_empty_mask", "state_mask", "copy_mask"):
            batch[key][:] = False
        loss, _ = compute_losses(config, outputs, batch)
        self.assertEqual(loss.item(), 0); loss.backward()

    def test_config_and_old_checkpoint_rejection(self):
        import torch
        config = SkillTrainConfig()
        self.assertEqual(skill_config_from_dict(config.to_dict()), config)
        for payload in ({}, {**config.to_dict(), "losses": {"empty_weight": .2}}):
            with self.assertRaisesRegex(ValueError, "Obsolete skill config"):
                skill_config_from_dict(payload)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "old.pt"; torch.save({"config": {}}, path)
            with self.assertRaisesRegex(ValueError, "Retrain"):
                load_checkpoint(path, "cpu")

    def test_state_confusion_and_copy_metrics(self):
        import torch
        metrics = NativeSkillMetrics()
        metrics.update({"state_logits": torch.tensor([[10.,0,0,0,0], [0,0,0,0,10.], [10.,0,0,0,0]]), "copy_logits": torch.tensor([10.,10.,-10.])}, [row("normal", True), row("normal", True), row("normal", False)])
        result = metrics.result()
        self.assertEqual(result["native_state"]["confusion_matrix"][0], [2,0,0,0,1])
        self.assertEqual(result["native_copy"]["precision"], 1)
        self.assertEqual(result["native_copy"]["recall"], .5)

    def test_synthetic_train_checkpoint_and_export_wrapper_smoke(self):
        import torch
        from kronos_train.onnx_export import _skill_export_wrapper
        class Backbone(torch.nn.Module):
            num_features = 3
            def forward_features(self, images): return images
            def forward_head(self, features, pre_logits=True): return features.mean((2,3))
        config = SkillTrainConfig(); config.model.embedding_dim = 4
        with patch.dict(sys.modules, {"timm": SimpleNamespace(create_model=lambda *a, **k: Backbone())}):
            model = build_skill_model(config, 2)
        inputs = torch.rand(9,3,4,4)
        optimizer = torch.optim.SGD(model.parameters(), lr=.01)
        batch = {"identity_indices": torch.tensor([0]*8+[-1]), "state_labels": torch.tensor([0,0,1,1,2,2,3,3,4]), "copy_labels": torch.tensor([0.,1.]*4+[0.]), "non_empty_mask": torch.tensor([True]*8+[False]), "state_mask": torch.ones(9,dtype=torch.bool), "copy_mask": torch.tensor([True]*8+[False])}
        outputs = model(inputs)
        loss, _ = compute_losses(config, outputs, batch); loss.backward(); optimizer.step()
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1)
        with tempfile.TemporaryDirectory() as temp:
            save_checkpoint(output_dir=Path(temp), filename="new.pt", model=model, optimizer=optimizer, scheduler=scheduler, epoch=0, best_top1=0, config=config, identities=["A","B"])
            _, identities, payload = load_checkpoint(Path(temp)/"new.pt", "cpu")
            self.assertEqual(identities,["A","B"]); model.load_state_dict(payload["model_state"])
        model.eval()
        exported = _skill_export_wrapper(model)(inputs)
        self.assertEqual([tuple(x.shape) for x in exported], [(9,4),(9,2),(9,5),(9,)])

    def test_runtime_contract_shapes_decoding_and_batch_parity(self):
        class Session:
            def __init__(self):
                self.metadata = {"model_kind":"skill", "image_size":"2", "input_layout":"NCHW", "input_color":"RGB", "input_mean":"[0,0,0]", "input_std":"[1,1,1]", "skill_state_contract_version":"1", "native_skill_states":json.dumps(NATIVE_SKILL_STATES)}
                self.state_shape = ("batch",5)
            def get_inputs(self): return [SimpleNamespace(name="images",shape=("batch",3,2,2))]
            def get_outputs(self): return [SimpleNamespace(name=name,shape=self.state_shape if name=="state_logits" else ("batch",)) for name in ("embedding","identity_logits","state_logits","copy_logits")]
            def get_modelmeta(self): return SimpleNamespace(custom_metadata_map=self.metadata)
            def get_providers(self): return ["CPUExecutionProvider"]
            def run(self,names,feeds):
                n=feeds["images"].shape[0]
                return [{"embedding":np.tile([3.,4.],(n,1)), "state_logits":np.tile([0.,0.,0.,0.,.1],(n,1)), "copy_logits":np.full(n,10.)}[name] for name in names]
        session=Session()
        binding=OrtSessionBinding(session=session,model_path=Path("skill.onnx"),model_sha256="hash",active_providers=("CPUExecutionProvider",),engine_cache_path=Path("engine"),timing_cache_path=Path("timing"))
        layer=SkillArcFaceLayer(ArcFaceModelConfig(Path("skill.onnx")),binding=binding)
        image=np.zeros((2,2,3),dtype=np.uint8)
        single=layer.predict_batch([image]); batch=layer.predict_batch([image,image])
        self.assertEqual(single.native_states,("empty",))
        self.assertLess(single.empty_probabilities[0],.5)
        np.testing.assert_allclose(batch.state_probabilities[0],single.state_probabilities[0])
        np.testing.assert_allclose(batch.copy_probabilities[0],single.copy_probabilities[0])
        for metadata in ({"skill_state_contract_version":"0"}, {"native_skill_states":json.dumps(list(reversed(NATIVE_SKILL_STATES)))}, {"native_skill_states":"bad"}):
            old=session.metadata.copy(); session.metadata.update(metadata)
            with self.assertRaisesRegex(ValueError,"[Rr]e-export"):
                SkillArcFaceLayer(ArcFaceModelConfig(Path("skill.onnx")),binding=binding)
            session.metadata=old
        session.state_shape=("batch",4)
        with self.assertRaisesRegex(ValueError,"Re-export"):
            SkillArcFaceLayer(ArcFaceModelConfig(Path("skill.onnx")),binding=binding)


if __name__ == "__main__":
    unittest.main()
