from __future__ import annotations

import gc
import os
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import threading
import unittest
import weakref
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kronos_analyzer import ort_runtime  # noqa: E402
from kronos_analyzer.ort_runtime import (  # noqa: E402
    OrtRuntimeConfig,
    TensorRTShapeProfile,
    bind_ort_session,
    configure_cuda_device_schedule,
    create_ort_session,
)


class FakeSession:
    def __init__(self, providers=None):
        self.providers = providers or ["CPUExecutionProvider"]
        self.runs = []

    def set_providers(self, providers):
        self.providers = providers

    def get_providers(self):
        return [item[0] if isinstance(item, tuple) else item for item in self.providers]

    def run(self, output_names, feeds):
        self.runs.append((output_names, feeds))
        return ["output"]


class FakeOrtValue:
    def __init__(self, shape, data_type="tensor(float)"):
        self._shape = shape
        self._data_type = data_type

    def shape(self):
        return self._shape

    def data_type(self):
        return self._data_type


class FakeIOBinding:
    def __init__(self, outputs):
        self.outputs = outputs
        self.input_bindings = []
        self.output_bindings = []
        self.events = []

    def bind_input(self, **kwargs):
        self.input_bindings.append(kwargs)

    def bind_output(self, *args):
        self.output_bindings.append(args)

    def synchronize_inputs(self):
        self.events.append("synchronize_inputs")

    def synchronize_outputs(self):
        self.events.append("synchronize_outputs")

    def get_outputs(self):
        return self.outputs

    def copy_outputs_to_cpu(self):
        self.events.append("copy_outputs_to_cpu")
        return ["cpu-output"]


class FakeIOBindingSession(FakeSession):
    def __init__(self, outputs):
        super().__init__(["CUDAExecutionProvider", "CPUExecutionProvider"])
        self.outputs = outputs
        self.last_binding = None

    def get_inputs(self):
        return [SimpleNamespace(name="images")]

    def get_outputs(self):
        return [SimpleNamespace(name=f"output_{index}") for index in range(len(self.outputs))]

    def io_binding(self):
        self.last_binding = FakeIOBinding(self.outputs)
        return self.last_binding

    def run_with_iobinding(self, binding):
        binding.events.append("run")


class FakeTensor:
    is_cuda = True
    dtype = "float32"
    shape = (1, 3, 4, 4)
    device = SimpleNamespace(index=2)

    @staticmethod
    def is_contiguous():
        return True

    @staticmethod
    def data_ptr():
        return 12345


def fake_tensor_runtime():
    stream = SimpleNamespace(synchronize=lambda: None)
    torch = SimpleNamespace(
        Tensor=FakeTensor,
        float32=FakeTensor.dtype,
        cuda=SimpleNamespace(current_stream=lambda _device: stream),
    )
    np = SimpleNamespace(float32="numpy.float32")
    return np, torch


class OrtRuntimeTests(unittest.TestCase):
    @staticmethod
    def _io_binding(outputs):
        session = FakeIOBindingSession(outputs)
        binding = ort_runtime.OrtSessionBinding(
            session=session,
            model_path=Path("fake.onnx"),
            model_sha256="fake",
            active_providers=("CUDAExecutionProvider", "CPUExecutionProvider"),
            engine_cache_path=None,
            timing_cache_path=None,
        )
        return binding, session

    def test_cuda_output_path_binds_outputs_on_input_device(self) -> None:
        binding, session = self._io_binding([FakeOrtValue((1, 10))])
        tensor = FakeTensor()

        with patch.object(ort_runtime, "_lazy_tensor_runtime", side_effect=fake_tensor_runtime):
            lease = binding.run_torch_input_cuda_outputs(tensor)

        assert session.last_binding is not None
        self.assertEqual(
            session.last_binding.output_bindings,
            [("output_0", "cuda", 2)],
        )
        self.assertEqual(
            session.last_binding.events,
            ["synchronize_inputs", "run", "synchronize_outputs"],
        )
        self.assertEqual(lease.outputs, tuple(session.outputs))
        self.assertEqual(lease.output_names, ("output_0",))
        self.assertEqual(lease.device_id, 2)

    def test_cuda_output_lease_retains_owners_until_release(self) -> None:
        output = FakeOrtValue((2, 3), "tensor(float16)")
        binding, session = self._io_binding([output])
        tensor = FakeTensor()
        tensor_ref = weakref.ref(tensor)
        output_ref = weakref.ref(output)

        with patch.object(ort_runtime, "_lazy_tensor_runtime", side_effect=fake_tensor_runtime):
            lease = binding.run_torch_input_cuda_outputs(tensor)
        session.outputs = []
        assert session.last_binding is not None
        session.last_binding.outputs = []
        session.last_binding = None
        del tensor, output
        gc.collect()

        self.assertIsNotNone(tensor_ref())
        self.assertIsNotNone(output_ref())
        lease.release()
        gc.collect()
        self.assertIsNone(tensor_ref())
        self.assertIsNone(output_ref())

    def test_cuda_output_lease_rejects_double_release_and_use_after_release(self) -> None:
        lease = ort_runtime.OrtCudaOutputLease(
            outputs=[FakeOrtValue((1,))],
            output_names=["output"],
            device_id=0,
            input_tensor=FakeTensor(),
            binding=object(),
        )

        lease.release()

        self.assertTrue(lease.released)
        with self.assertRaisesRegex(RuntimeError, "has been released"):
            _ = lease.outputs
        with self.assertRaisesRegex(RuntimeError, "already been released"):
            lease.release()
        with self.assertRaisesRegex(RuntimeError, "has been released"):
            lease.__enter__()

    def test_cuda_output_lease_estimates_dense_tensor_bytes(self) -> None:
        lease = ort_runtime.OrtCudaOutputLease(
            outputs=[
                FakeOrtValue((2, 3, 4), "tensor(float)"),
                FakeOrtValue((5,), "tensor(int64)"),
                FakeOrtValue((1,), "tensor(string)"),
            ],
            output_names=["first", "second", "unknown"],
            device_id=1,
            input_tensor=FakeTensor(),
            binding=object(),
        )

        self.assertEqual(lease.estimated_bytes, 2 * 3 * 4 * 4 + 5 * 8)

    def test_cuda_output_lease_bounds_full_logits_until_release(self) -> None:
        binding, _session = self._io_binding([FakeOrtValue((1, 4, 8))])
        with patch.object(ort_runtime, "_lazy_tensor_runtime", side_effect=fake_tensor_runtime):
            first = binding.run_torch_input_cuda_outputs(FakeTensor())
            with self.assertRaisesRegex(RuntimeError, "only one in-flight"):
                binding.run_torch_input_cuda_outputs(FakeTensor())
            first.release()
            second = binding.run_torch_input_cuda_outputs(FakeTensor())
        second.release()

    def test_cuda_output_lease_waits_without_exceeding_bound(self) -> None:
        binding, _session = self._io_binding([FakeOrtValue((1, 4, 8))])
        started = threading.Event()
        acquired = threading.Event()
        leases = []

        with patch.object(ort_runtime, "_lazy_tensor_runtime", side_effect=fake_tensor_runtime):
            first = binding.run_torch_input_cuda_outputs(FakeTensor())

            def acquire_second() -> None:
                started.set()
                leases.append(
                    binding.run_torch_input_cuda_outputs(
                        FakeTensor(), wait_for_output_lease=True
                    )
                )
                acquired.set()

            worker = threading.Thread(target=acquire_second)
            worker.start()
            self.assertTrue(started.wait(timeout=1.0))
            self.assertFalse(acquired.wait(timeout=0.05))
            first.release()
            self.assertTrue(acquired.wait(timeout=1.0))
            worker.join(timeout=1.0)

        self.assertFalse(worker.is_alive())
        self.assertEqual(len(leases), 1)
        leases[0].release()

    def test_cuda_output_compaction_releases_on_success_and_failure(self) -> None:
        events: list[str] = []
        lease = ort_runtime.OrtCudaOutputLease(
            outputs=[FakeOrtValue((1, 2, 3))],
            output_names=["output"],
            device_id=0,
            input_tensor=FakeTensor(),
            binding=object(),
            on_release=lambda: events.append("released"),
        )
        self.assertEqual(lease.compact(lambda outputs, _device: len(outputs)), 1)
        self.assertEqual(events, ["released"])
        self.assertTrue(lease.released)

        failing = ort_runtime.OrtCudaOutputLease(
            outputs=[FakeOrtValue((1, 2, 3))],
            output_names=["output"],
            device_id=0,
            input_tensor=FakeTensor(),
            binding=object(),
        )
        with self.assertRaisesRegex(ValueError, "compact failed"):
            failing.compact(
                lambda _outputs, _device: (_ for _ in ()).throw(ValueError("compact failed"))
            )
        self.assertTrue(failing.released)

    def test_legacy_torch_input_path_still_copies_outputs_to_cpu(self) -> None:
        binding, session = self._io_binding([FakeOrtValue((1, 10))])

        with patch.object(ort_runtime, "_lazy_tensor_runtime", side_effect=fake_tensor_runtime):
            outputs = binding.run_torch_input(FakeTensor())

        assert session.last_binding is not None
        self.assertEqual(outputs, ["cpu-output"])
        self.assertEqual(session.last_binding.output_bindings, [("output_0", "cpu")])
        self.assertIn("copy_outputs_to_cpu", session.last_binding.events)

    def test_cuda_blocking_schedule_configures_unique_devices_and_restores_current(self) -> None:
        import ctypes

        class FakeCudaRuntime:
            def __init__(self) -> None:
                self.current_device = 3
                self.flags: dict[int, int] = {}
                self.set_devices: list[int] = []

            def cudaGetDevice(self, destination) -> int:
                ctypes.cast(destination, ctypes.POINTER(ctypes.c_int))[0] = self.current_device
                return 0

            def cudaSetDevice(self, device_id) -> int:
                self.current_device = int(device_id)
                self.set_devices.append(self.current_device)
                return 0

            def cudaSetDeviceFlags(self, flags) -> int:
                self.flags[self.current_device] = int(flags)
                return 0

            def cudaGetDeviceFlags(self, destination) -> int:
                value = self.flags.get(self.current_device, 0)
                ctypes.cast(destination, ctypes.POINTER(ctypes.c_uint))[0] = value
                return 0

            @staticmethod
            def cudaGetErrorString(_status):
                return b"success"

        runtime = FakeCudaRuntime()
        with patch.object(
            ort_runtime,
            "_load_packaged_cuda_runtime",
            return_value=runtime,
        ):
            configure_cuda_device_schedule("blocking", device_ids=(0, 2, 0))

        self.assertEqual(runtime.flags, {0: 0x04, 2: 0x04})
        self.assertEqual(runtime.set_devices, [0, 2, 3])
        self.assertEqual(runtime.current_device, 3)

    def test_cuda_auto_schedule_does_not_load_runtime(self) -> None:
        with patch.object(ort_runtime, "_load_packaged_cuda_runtime") as loader:
            configure_cuda_device_schedule("auto")

        loader.assert_not_called()

    def test_cuda_schedule_reports_runtime_failure(self) -> None:
        runtime = SimpleNamespace(
            cudaGetDevice=lambda _destination: 46,
            cudaGetErrorString=lambda _status: b"devices unavailable",
        )
        with (
            patch.object(
                ort_runtime,
                "_load_packaged_cuda_runtime",
                return_value=runtime,
            ),
            self.assertRaisesRegex(RuntimeError, "devices unavailable"),
        ):
            configure_cuda_device_schedule("blocking")

    def test_defaults_use_tensorrt_fp32_and_persistent_caches(self) -> None:
        config = OrtRuntimeConfig()

        self.assertEqual(config.preferred_provider, "tensorrt")
        self.assertFalse(config.fp16)
        self.assertTrue(config.engine_cache_enable)
        self.assertTrue(config.timing_cache_enable)

    def test_shape_profile_validates_and_serializes(self) -> None:
        profile = TensorRTShapeProfile(
            min_shapes={"images": (1, 3, 320, 320)},
            opt_shapes={"images": (2, 3, 640, 640)},
            max_shapes={"images": (4, 3, 1280, 1280)},
        )

        self.assertEqual(
            profile.provider_options(),
            {
                "trt_profile_min_shapes": "images:1x3x320x320",
                "trt_profile_opt_shapes": "images:2x3x640x640",
                "trt_profile_max_shapes": "images:4x3x1280x1280",
            },
        )

    def test_shape_profile_rejects_mismatched_or_non_monotonic_shapes(self) -> None:
        with self.assertRaisesRegex(ValueError, "same non-empty input names"):
            TensorRTShapeProfile(
                min_shapes={"images": (1, 3)},
                opt_shapes={"other": (1, 3)},
                max_shapes={"images": (2, 3)},
            )

        with self.assertRaisesRegex(ValueError, "min <= opt <= max"):
            TensorRTShapeProfile(
                min_shapes={"images": (2, 3)},
                opt_shapes={"images": (1, 3)},
                max_shapes={"images": (4, 3)},
            )

    def test_cache_namespace_uses_model_content_and_profile(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            first_model = root / "first.onnx"
            same_model = root / "renamed.onnx"
            changed_model = root / "changed.onnx"
            first_model.write_bytes(b"same graph")
            same_model.write_bytes(b"same graph")
            changed_model.write_bytes(b"changed graph")
            config = OrtRuntimeConfig(cache_root=root / "cache")
            profile_a = TensorRTShapeProfile(
                {"images": (1, 3, 32, 32)},
                {"images": (1, 3, 64, 64)},
                {"images": (4, 3, 128, 128)},
            )
            profile_b = TensorRTShapeProfile(
                {"images": (1, 3, 32, 32)},
                {"images": (2, 3, 64, 64)},
                {"images": (8, 3, 128, 128)},
            )

            first = ort_runtime._resolve_tensorrt_cache_paths(first_model, config, profile_a)
            repeated = ort_runtime._resolve_tensorrt_cache_paths(first_model, config, profile_a)
            renamed = ort_runtime._resolve_tensorrt_cache_paths(same_model, config, profile_a)
            changed = ort_runtime._resolve_tensorrt_cache_paths(changed_model, config, profile_a)
            changed_profile = ort_runtime._resolve_tensorrt_cache_paths(
                first_model, config, profile_b
            )
            fp16 = ort_runtime._resolve_tensorrt_cache_paths(
                first_model,
                OrtRuntimeConfig(cache_root=root / "cache", fp16=True),
                profile_a,
            )

        self.assertEqual(first, repeated)
        self.assertEqual(first.model_sha256, renamed.model_sha256)
        self.assertEqual(first.engine, renamed.engine)
        self.assertNotEqual(first.engine, changed.engine)
        self.assertNotEqual(first.engine, changed_profile.engine)
        self.assertNotEqual(first.engine, fp16.engine)
        self.assertEqual(first.timing, changed.timing)
        self.assertEqual(first.timing, changed_profile.timing)
        self.assertNotEqual(first.timing, fp16.timing)

    def test_disabled_caches_do_not_allocate_cache_paths(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            model_path = root / "model.onnx"
            model_path.write_bytes(b"model")
            config = OrtRuntimeConfig(
                cache_root=root / "cache",
                engine_cache_enable=False,
                timing_cache_enable=False,
            )

            paths = ort_runtime._resolve_tensorrt_cache_paths(model_path, config, None)
            options = ort_runtime._build_tensorrt_provider_options(config, paths, None)

        self.assertIsNone(paths.engine)
        self.assertIsNone(paths.timing)
        self.assertNotIn("trt_engine_cache_path", options)
        self.assertNotIn("trt_timing_cache_path", options)

    def test_builder_optimization_level_is_validated(self) -> None:
        self.assertIsNone(OrtRuntimeConfig().trt_builder_optimization_level)
        for level in (0, 3, 5):
            self.assertEqual(
                OrtRuntimeConfig(trt_builder_optimization_level=level).trt_builder_optimization_level,
                level,
            )
        for invalid in (-1, 6, True, 2.5, "3"):
            with self.assertRaisesRegex(ValueError, "trt_builder_optimization_level"):
                OrtRuntimeConfig(trt_builder_optimization_level=invalid)  # type: ignore[arg-type]

    def test_builder_optimization_level_selects_its_own_engine_cache(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            model_path = root / "model.onnx"
            model_path.write_bytes(b"model")
            default = OrtRuntimeConfig(cache_root=root / "cache")
            level_three = OrtRuntimeConfig(cache_root=root / "cache", trt_builder_optimization_level=3)
            level_five = OrtRuntimeConfig(cache_root=root / "cache", trt_builder_optimization_level=5)

            default_paths = ort_runtime._resolve_tensorrt_cache_paths(model_path, default, None)
            three_paths = ort_runtime._resolve_tensorrt_cache_paths(model_path, level_three, None)
            five_paths = ort_runtime._resolve_tensorrt_cache_paths(model_path, level_five, None)

        self.assertNotEqual(default_paths.engine, five_paths.engine)
        self.assertNotEqual(three_paths.engine, five_paths.engine)
        self.assertNotEqual(default_paths.engine, three_paths.engine)
        # Timing caches hold per-tactic timings that stay valid across levels.
        self.assertEqual(default_paths.timing, five_paths.timing)

    def test_default_provider_options_omit_builder_level_and_cuda_graph(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            model_path = root / "model.onnx"
            model_path.write_bytes(b"model")
            config = OrtRuntimeConfig(cache_root=root / "cache")
            paths = ort_runtime._resolve_tensorrt_cache_paths(model_path, config, None)

            options = ort_runtime._build_tensorrt_provider_options(config, paths, None)

        self.assertNotIn("trt_builder_optimization_level", options)
        self.assertNotIn("trt_cuda_graph_enable", options)

    def test_builder_level_and_cuda_graph_reach_tensorrt_provider_options(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            model_path = root / "model.onnx"
            model_path.write_bytes(b"model")
            config = OrtRuntimeConfig(
                cache_root=root / "cache",
                trt_builder_optimization_level=5,
                trt_cuda_graph_enable=True,
            )
            paths = ort_runtime._resolve_tensorrt_cache_paths(model_path, config, None)

            options = ort_runtime._build_tensorrt_provider_options(config, paths, None)
            default_paths = ort_runtime._resolve_tensorrt_cache_paths(
                model_path, OrtRuntimeConfig(cache_root=root / "cache"), None
            )
            graph_only_paths = ort_runtime._resolve_tensorrt_cache_paths(
                model_path,
                OrtRuntimeConfig(cache_root=root / "cache", trt_cuda_graph_enable=True),
                None,
            )

        self.assertEqual(options["trt_builder_optimization_level"], "5")
        self.assertEqual(options["trt_cuda_graph_enable"], "True")
        # Graph replay does not change the built engine, only the builder level does.
        self.assertEqual(graph_only_paths.engine, default_paths.engine)

    def test_engine_cache_status_requires_matching_engine_and_profile_pairs(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            model_path = root / "model.onnx"
            model_path.write_bytes(b"model")
            config = OrtRuntimeConfig(cache_root=root / "cache")
            profile = TensorRTShapeProfile(
                {"images": (1, 3, 32, 32)},
                {"images": (1, 3, 64, 64)},
                {"images": (4, 3, 128, 128)},
            )

            missing = ort_runtime.inspect_tensorrt_engine_cache(
                model_path, config, profile
            )
            self.assertFalse(missing.complete)
            assert missing.engine_cache_path is not None
            missing.engine_cache_path.mkdir(parents=True)
            (missing.engine_cache_path / "partition.engine").write_bytes(b"engine")

            incomplete = ort_runtime.inspect_tensorrt_engine_cache(
                model_path, config, profile
            )
            self.assertFalse(incomplete.complete)
            (missing.engine_cache_path / "partition.profile").write_bytes(b"profile")

            complete = ort_runtime.inspect_tensorrt_engine_cache(
                model_path, config, profile
            )

        self.assertTrue(complete.complete)
        self.assertEqual([path.name for path in complete.engine_files], ["partition.engine"])
        self.assertEqual([path.name for path in complete.profile_files], ["partition.profile"])

    def test_bind_session_sets_tensorrt_cuda_cpu_and_cache_options(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            model_path = root / "model.onnx"
            model_path.write_bytes(b"model")
            session = FakeSession()
            fake_ort = SimpleNamespace(
                get_available_providers=lambda: [
                    "TensorrtExecutionProvider",
                    "CUDAExecutionProvider",
                    "CPUExecutionProvider",
                ]
            )
            with (
                patch.object(ort_runtime, "_import_onnxruntime", return_value=fake_ort),
                patch.object(ort_runtime, "preload_onnxruntime_gpu_dlls"),
                patch.object(ort_runtime, "_prepare_tensorrt_runtime"),
            ):
                binding = bind_ort_session(
                    session,
                    model_path,
                    OrtRuntimeConfig(cache_root=root / "cache"),
                )

        self.assertEqual(
            binding.active_providers,
            (
                "TensorrtExecutionProvider",
                "CUDAExecutionProvider",
                "CPUExecutionProvider",
            ),
        )
        trt_options = session.providers[0][1]
        self.assertEqual(trt_options["trt_fp16_enable"], "False")
        self.assertEqual(trt_options["trt_engine_cache_enable"], "True")
        self.assertEqual(Path(trt_options["trt_engine_cache_path"]), binding.engine_cache_path)
        self.assertEqual(Path(trt_options["trt_timing_cache_path"]), binding.timing_cache_path)

    def test_bind_session_falls_back_to_cuda_when_tensorrt_setup_fails(self) -> None:
        class TensorRTFailingSession(FakeSession):
            def set_providers(self, providers):
                if providers and isinstance(providers[0], tuple) and providers[0][0].startswith("Tensor"):
                    raise RuntimeError("TensorRT DLL failure")
                super().set_providers(providers)

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            model_path = root / "model.onnx"
            model_path.write_bytes(b"model")
            session = TensorRTFailingSession()
            fake_ort = SimpleNamespace(
                get_available_providers=lambda: [
                    "TensorrtExecutionProvider",
                    "CUDAExecutionProvider",
                    "CPUExecutionProvider",
                ]
            )
            with (
                patch.object(ort_runtime, "_import_onnxruntime", return_value=fake_ort),
                patch.object(ort_runtime, "preload_onnxruntime_gpu_dlls"),
                patch.object(ort_runtime, "_prepare_tensorrt_runtime"),
            ):
                binding = bind_ort_session(
                    session,
                    model_path,
                    OrtRuntimeConfig(cache_root=root / "cache"),
                )

        self.assertEqual(
            binding.active_providers,
            ("CUDAExecutionProvider", "CPUExecutionProvider"),
        )
        self.assertIsNone(binding.engine_cache_path)
        self.assertIsNone(binding.timing_cache_path)

    def test_create_session_uses_factory_without_global_registry(self) -> None:
        created = []

        def inference_session(model_path, sess_options, providers):
            session = FakeSession(providers)
            created.append((model_path, sess_options, session))
            return session

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            model_path = root / "model.onnx"
            model_path.write_bytes(b"model")
            fake_ort = SimpleNamespace(
                InferenceSession=inference_session,
                get_available_providers=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
            )
            config = OrtRuntimeConfig(preferred_provider="cuda", cache_root=root / "cache")
            with (
                patch.object(ort_runtime, "_import_onnxruntime", return_value=fake_ort),
                patch.object(ort_runtime, "preload_onnxruntime_gpu_dlls"),
            ):
                first = create_ort_session(model_path, config)
                second = create_ort_session(model_path, config)

        self.assertEqual(len(created), 2)
        self.assertIsNot(first.session, second.session)
        self.assertEqual(first.active_providers[0], "CUDAExecutionProvider")

    def test_create_session_retries_with_cuda_when_tensorrt_initialization_fails(self) -> None:
        attempts = []

        def inference_session(model_path, sess_options, providers):
            attempts.append(providers)
            if isinstance(providers[0], tuple) and providers[0][0] == "TensorrtExecutionProvider":
                raise RuntimeError("TensorRT initialization failed")
            return FakeSession(providers)

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            model_path = root / "model.onnx"
            model_path.write_bytes(b"model")
            fake_ort = SimpleNamespace(
                InferenceSession=inference_session,
                get_available_providers=lambda: [
                    "TensorrtExecutionProvider",
                    "CUDAExecutionProvider",
                    "CPUExecutionProvider",
                ],
            )
            with (
                patch.object(ort_runtime, "_import_onnxruntime", return_value=fake_ort),
                patch.object(ort_runtime, "preload_onnxruntime_gpu_dlls"),
                patch.object(ort_runtime, "_prepare_tensorrt_runtime"),
            ):
                binding = create_ort_session(
                    model_path,
                    OrtRuntimeConfig(cache_root=root / "cache"),
                )

        self.assertEqual(len(attempts), 2)
        self.assertEqual(attempts[0][0][0], "TensorrtExecutionProvider")
        self.assertEqual(attempts[1][0][0], "CUDAExecutionProvider")
        self.assertEqual(
            binding.active_providers,
            ("CUDAExecutionProvider", "CPUExecutionProvider"),
        )
        self.assertIsNone(binding.engine_cache_path)

    def test_warmup_runs_supplied_feeds_without_runtime_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = Path(temp_dir) / "model.onnx"
            model_path.write_bytes(b"model")
            session = FakeSession(["CPUExecutionProvider"])
            binding = ort_runtime.OrtSessionBinding(
                session=session,
                model_path=model_path,
                model_sha256="abc",
                active_providers=("CPUExecutionProvider",),
                engine_cache_path=None,
                timing_cache_path=None,
            )

            outputs = binding.warmup({"images": "input"}, output_names=["embedding"])

        self.assertEqual(outputs, ["output"])
        self.assertEqual(session.runs, [(["embedding"], {"images": "input"})])

    def test_preload_uses_packaged_cuda_and_cudnn_dependencies(self) -> None:
        recorded = []
        fake_ort = SimpleNamespace(preload_dlls=lambda **kwargs: recorded.append(kwargs))

        with (
            patch.object(ort_runtime, "_import_onnxruntime", return_value=fake_ort),
            patch.object(ort_runtime, "_prepare_windows_pytorch_dlls"),
            patch.object(ort_runtime, "_GPU_DLL_PRELOAD_COMPLETE", False),
        ):
            ort_runtime.preload_onnxruntime_gpu_dlls()
            ort_runtime.preload_onnxruntime_gpu_dlls()

        self.assertEqual(
            recorded,
            [{"cuda": True, "cudnn": True, "msvc": True, "directory": ""}],
        )

    def test_windows_runtime_adds_packaged_dll_directories_and_preloads_tensorrt(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            site_packages = Path(temp_dir)
            tensorrt_libs = site_packages / "tensorrt_libs"
            cudnn_bin = site_packages / "nvidia" / "cudnn" / "bin"
            tensorrt_libs.mkdir()
            cudnn_bin.mkdir(parents=True)
            for dll_name in (
                "nvinfer_10.dll",
                "nvinfer_plugin_10.dll",
                "nvonnxparser_10.dll",
                "nvinfer_builder_resource_sm75_10.dll",
            ):
                (tensorrt_libs / dll_name).touch()

            fake_distribution = SimpleNamespace(
                locate_file=lambda value: (
                    tensorrt_libs if value == "tensorrt_libs" else site_packages
                )
            )
            added_directories = []
            loaded_dlls = []
            fake_ctypes = SimpleNamespace(WinDLL=lambda path: loaded_dlls.append(path) or path)

            with (
                patch.object(ort_runtime.os, "name", "nt"),
                patch.object(ort_runtime, "preload_onnxruntime_gpu_dlls"),
                patch.object(
                    ort_runtime.metadata,
                    "distribution",
                    return_value=fake_distribution,
                ),
                patch.object(
                    ort_runtime.os,
                    "add_dll_directory",
                    side_effect=lambda path: added_directories.append(path) or path,
                    create=True,
                ),
                patch.object(ort_runtime, "_WINDOWS_DLL_DIRECTORY_HANDLES", []),
                patch.object(ort_runtime, "_WINDOWS_DLL_DIRECTORIES", set()),
                patch.object(ort_runtime, "_WINDOWS_TENSORRT_DLL_HANDLES", []),
                patch.object(ort_runtime, "_TENSORRT_RUNTIME_PREPARED", False),
                patch.dict(sys.modules, {"ctypes": fake_ctypes}),
                patch.dict(os.environ, {"PATH": "existing"}),
            ):
                ort_runtime._prepare_tensorrt_runtime()
                self.assertEqual(os.environ["PATH"], "existing")

            self.assertEqual(
                added_directories,
                [str(tensorrt_libs), str(cudnn_bin)],
            )
            self.assertEqual(
                loaded_dlls,
                [
                    str(tensorrt_libs / "nvinfer_10.dll"),
                    str(tensorrt_libs / "nvinfer_plugin_10.dll"),
                    str(tensorrt_libs / "nvonnxparser_10.dll"),
                    str(tensorrt_libs / "nvinfer_builder_resource_sm75_10.dll"),
                ],
            )

    def test_windows_pytorch_dll_preparation_keeps_loader_handle_and_does_not_mutate_path(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            package_root = Path(temp_dir) / "torch"
            torch_lib = package_root / "lib"
            torch_lib.mkdir(parents=True)
            fake_torch = SimpleNamespace(__file__=str(package_root / "__init__.py"))
            added_directories = []

            with (
                patch.object(ort_runtime.os, "name", "nt"),
                patch.object(
                    ort_runtime.os,
                    "add_dll_directory",
                    side_effect=lambda path: added_directories.append(path) or path,
                    create=True,
                ),
                patch.object(ort_runtime, "_WINDOWS_DLL_DIRECTORY_HANDLES", []),
                patch.object(ort_runtime, "_WINDOWS_DLL_DIRECTORIES", set()),
                patch.object(
                    ort_runtime,
                    "_lazy_tensor_runtime",
                    return_value=(None, fake_torch),
                ),
                patch.dict(os.environ, {"PATH": "unchanged"}),
            ):
                ort_runtime._prepare_windows_pytorch_dlls()
                self.assertEqual(os.environ["PATH"], "unchanged")

            self.assertEqual(added_directories, [str(torch_lib.resolve())])

    def test_tensorrt_library_resolution_prefers_cuda_13_and_cache_identity_records_it(self) -> None:
        cuda13 = SimpleNamespace(version="13.1")
        cuda12 = SimpleNamespace(version="12.9")

        def distribution(name: str):
            if name == "tensorrt-cu13-libs":
                return cuda13
            if name == "tensorrt-cu12-libs":
                return cuda12
            raise ort_runtime.metadata.PackageNotFoundError(name)

        with patch.object(ort_runtime.metadata, "distribution", side_effect=distribution):
            resolved = ort_runtime._find_tensorrt_library_distribution()
            identity = ort_runtime._tensorrt_runtime_identity()

        self.assertEqual(resolved, ("tensorrt-cu13-libs", cuda13))
        self.assertEqual(identity["tensorrt_distribution"], "tensorrt-cu13-libs")
        self.assertEqual(identity["tensorrt"], "13.1")


if __name__ == "__main__":
    unittest.main()
