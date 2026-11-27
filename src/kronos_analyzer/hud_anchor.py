"""Per-frame brightness of the in-battle pause button: the card-hold dim signal.

Holding a skill card draws a dark overlay over the whole screen, HUD included.
Battlefield lighting and effects never reach the HUD, so the pause button's
brightness is a clean two-level signal (~195 normal, ~74 held on hlRVktpP7mc),
where whole-frame luma is not.

The button moves between videos (letterboxing, streamer overlays, 4:3 and 16:9
captures), so it is found by template matching the native sprite inside a
configured top-right region, then read at that box on every decoded frame.
Matching uses normalized correlation, which a dim (a uniform darkening) does
not change, so the box survives holds. Too many failed checks in a row (a menu,
another scene, a moved HUD) drop the box and the search runs again, at most
once per ``search_interval_ms``.

Config: ``data/hud_pause_anchor.json``; template: ``data/hud_pause_native.png``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from importlib.resources import files
import json
from typing import Any

# Rec.601, the weights ``burst_sampling.frame_luma`` uses.
_LUMA_RGB = (0.299, 0.587, 0.114)


@dataclass(frozen=True, slots=True)
class HudAnchorConfig:
    template: str
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    height_min: float
    height_max: float
    coarse_steps: int
    refine_steps: int
    min_match_score: float
    min_verify_score: float
    reacquire_after_misses: int
    search_interval_ms: int


@lru_cache(maxsize=1)
def load_hud_anchor_config() -> HudAnchorConfig:
    payload = json.loads(files("kronos_analyzer").joinpath("data/hud_pause_anchor.json").read_text(encoding="utf-8"))
    region, height = payload["search_region_normalized"], payload["template_height_fraction"]
    return HudAnchorConfig(
        template=str(payload["template"]),
        x_min=float(region["x_min"]), x_max=float(region["x_max"]),
        y_min=float(region["y_min"]), y_max=float(region["y_max"]),
        height_min=float(height["min"]), height_max=float(height["max"]),
        coarse_steps=int(height["coarse_steps"]), refine_steps=int(height["refine_steps"]),
        min_match_score=float(payload["min_match_score"]),
        min_verify_score=float(payload["min_verify_score"]),
        reacquire_after_misses=int(payload["reacquire_after_misses"]),
        search_interval_ms=int(payload["search_interval_ms"]),
    )


@lru_cache(maxsize=4)
def _native_template(name: str) -> tuple[Any, Any, Any]:
    """(luma, opaque mask, white-plate mask) of the native RGBA sprite."""
    import cv2
    import numpy as np

    data = files("kronos_analyzer").joinpath(f"data/{name}").read_bytes()
    rgba = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if rgba is None or rgba.ndim != 3 or rgba.shape[2] != 4:
        raise ValueError(f"HUD anchor template {name} must be an RGBA image")
    luma = _bgr_luma(rgba[..., :3])
    alpha = rgba[..., 3]
    return luma, alpha > 200, (alpha > 200) & (luma > 200)


def _bgr_luma(bgr: Any) -> Any:
    import numpy as np

    pixels = bgr.astype(np.float32)
    return _LUMA_RGB[2] * pixels[..., 0] + _LUMA_RGB[1] * pixels[..., 1] + _LUMA_RGB[0] * pixels[..., 2]


def frame_size(frame: Any) -> tuple[int, int] | None:
    """(height, width) of a decoded frame's pixels, or None without pixels."""
    image = getattr(frame, "image_array", None)
    if image is not None:
        return int(image.shape[0]), int(image.shape[1])
    tensor = getattr(frame, "rgb_tensor", None)
    if tensor is not None and tensor.ndim == 3:
        return int(tensor.shape[0]), int(tensor.shape[1])
    return None


def frame_luma_region(frame: Any, x0: int, y0: int, x1: int, y1: int) -> Any | None:
    """Rec.601 luma of one region, from a BGR ``image_array`` or an RGB ``rgb_tensor``.

    Only the region leaves the device on the TorchCodec path.
    """
    import numpy as np

    image = getattr(frame, "image_array", None)
    if image is not None:
        return _bgr_luma(np.asarray(image)[y0:y1, x0:x1, :3])
    tensor = getattr(frame, "rgb_tensor", None)
    if tensor is None:
        return None
    return tensor_luma_region(tensor, x0, y0, x1, y1).cpu().numpy()


def tensor_luma_region(tensor: Any, x0: int, y0: int, x1: int, y1: int) -> Any:
    """Device-resident Rec.601 luma of one region of an HWC RGB tensor."""
    patch = tensor[y0:y1, x0:x1, :3].float()
    return (patch * luma_weights(patch.device)).sum(dim=-1)


def tensor_luma_regions(tensors: Any, x0: int, y0: int, x1: int, y1: int) -> Any:
    """``tensor_luma_region`` of the same region of several same-sized frames, stacked.

    Each value equals the single-frame read bit for bit: the channel sum
    reduces three values per pixel either way.
    """
    import torch

    patches = torch.stack([tensor[y0:y1, x0:x1, :3] for tensor in tensors]).float()
    return (patches * luma_weights(patches.device)).sum(dim=-1)


_LUMA_WEIGHTS: dict[Any, Any] = {}


def luma_weights(device: Any) -> Any:
    """Float32 Rec.601 weights on ``device``, built once: a fresh tensor is a blocking host copy."""
    weights = _LUMA_WEIGHTS.get(device)
    if weights is None:
        import torch

        weights = _LUMA_WEIGHTS[device] = torch.tensor(_LUMA_RGB, dtype=torch.float32, device=device)
    return weights


def _resized(template: tuple[Any, Any, Any], height: int) -> tuple[Any, Any, Any] | None:
    import cv2

    luma, opaque, plate = template
    width = round(luma.shape[1] * height / luma.shape[0])
    if min(width, height) < 8:
        return None
    size = (width, height)
    return (cv2.resize(luma, size, interpolation=cv2.INTER_AREA),
            cv2.resize(opaque.astype("uint8"), size, interpolation=cv2.INTER_NEAREST) > 0,
            cv2.resize(plate.astype("uint8"), size, interpolation=cv2.INTER_NEAREST) > 0)


def locate_anchor(region: Any, frame_height: int, config: HudAnchorConfig,
                  template: tuple[Any, Any, Any] | None = None) -> tuple[float, tuple[int, int, int, int]] | None:
    """Best (score, (x, y, width, height)) of the template in a luma region, region-local.

    Coarse template heights across the configured range on a half-resolution
    copy of the region, then finer heights at full resolution in a small
    window around the coarse hit. Score is masked TM_CCOEFF_NORMED
    (transparent corners ignored).
    """
    import cv2
    import numpy as np

    template = template or _native_template(config.template)
    full = np.ascontiguousarray(region, dtype=np.float32)
    half = cv2.resize(full, (max(1, full.shape[1] // 2), max(1, full.shape[0] // 2)), interpolation=cv2.INTER_AREA)

    def match(search: Any, height: int) -> tuple[float, tuple[int, int, int, int]] | None:
        scaled = _resized(template, height)
        if scaled is None or scaled[0].shape[0] > search.shape[0] or scaled[0].shape[1] > search.shape[1]:
            return None
        luma, opaque, _ = scaled
        result = cv2.matchTemplate(search, luma, cv2.TM_CCOEFF_NORMED, mask=opaque.astype(np.float32))
        result = np.nan_to_num(result, nan=-1.0, posinf=-1.0, neginf=-1.0)
        _, score, _, (x, y) = cv2.minMaxLoc(result)
        return float(score), (int(x), int(y), int(luma.shape[1]), int(luma.shape[0]))

    low, high = config.height_min * frame_height, config.height_max * frame_height
    coarse = {}
    for height in np.linspace(low, high, config.coarse_steps):
        found = match(half, round(height / 2))
        if found is not None:
            coarse[round(height)] = found
    if not coarse:
        return None
    best_height, (_, (x, y, _, _)) = max(coarse.items(), key=lambda item: item[1][0])
    step = (high - low) / max(1, config.coarse_steps - 1)
    candidates = []
    for height in sorted({round(h) for h in np.linspace(best_height - step, best_height + step, config.refine_steps)}):
        width = round(template[0].shape[1] * height / template[0].shape[0])
        # Window: the coarse position (x2) with room for the size change and rounding.
        pad = 6 + abs(height - best_height)
        wx0, wy0 = max(0, 2 * x - pad), max(0, 2 * y - pad)
        window = full[wy0:min(full.shape[0], 2 * y + height + pad), wx0:min(full.shape[1], 2 * x + width + pad)]
        found = match(window, height)
        if found is not None:
            score, (fx, fy, fw, fh) = found
            candidates.append((score, (wx0 + fx, wy0 + fy, fw, fh)))
    return max(candidates, key=lambda item: item[0]) if candidates else None


def _masked_correlation(patch: Any, luma: Any, mask: Any) -> float:
    import numpy as np

    a, b = patch[mask].astype(np.float64), luma[mask].astype(np.float64)
    a, b = a - a.mean(), b - b.mean()
    denominator = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / denominator) if denominator > 0 else 0.0


@dataclass
class HudAnchorTracker:
    """Reads the pause button's plate brightness on every decoded frame.

    ``read`` returns None until the button is found, while it fails its
    correlation check, and for frames without pixels.
    """

    config: HudAnchorConfig = field(default_factory=load_hud_anchor_config)
    _shape: tuple[int, int] | None = field(default=None, init=False)
    _box: tuple[int, int, int, int] | None = field(default=None, init=False)
    _scaled: tuple[Any, Any, Any] | None = field(default=None, init=False)
    _misses: int = field(default=0, init=False)
    _last_search_ms: int | None = field(default=None, init=False)
    match_score: float | None = field(default=None, init=False)

    @property
    def box(self) -> tuple[int, int, int, int] | None:
        """Frame-pixel (x, y, width, height) of the button, when found."""
        return self._box

    def reset(self) -> None:
        self._box = self._scaled = self.match_score = None
        self._misses = 0
        self._last_search_ms = None

    def read(
        self,
        frame: Any,
        *,
        patch: Any = None,
        patch_box: tuple[int, int, int, int] | None = None,
    ) -> float | None:
        """Read one frame; ``patch`` is a host luma patch already cut at ``patch_box``.

        A batch reader cuts every frame's patch at the box known when the batch
        started. It is used only while that is still the current box; after a
        drop or re-search the frame is read itself, so results match per-frame reads.
        """
        shape = frame_size(frame)
        if shape is None:
            return None
        if shape != self._shape:
            self.reset()
            self._shape = shape
        if self._box is None and not self._search(frame, int(frame.video_time_ms)):
            return None
        x, y, width, height = self._box
        if patch is None or patch_box != self._box:
            patch = frame_luma_region(frame, x, y, x + width, y + height)
        luma, opaque, plate = self._scaled
        if patch is None or patch.shape != luma.shape or _masked_correlation(patch, luma, opaque) < self.config.min_verify_score:
            self._misses += 1
            if self._misses >= self.config.reacquire_after_misses:
                self._box = self._scaled = None
            return None
        self._misses = 0
        return float(patch[plate].mean())

    def _search(self, frame: Any, now_ms: int) -> bool:
        if self._last_search_ms is not None and now_ms - self._last_search_ms < self.config.search_interval_ms:
            return False
        self._last_search_ms = now_ms
        height, width = self._shape
        x0, x1 = round(self.config.x_min * width), round(self.config.x_max * width)
        y0, y1 = round(self.config.y_min * height), round(self.config.y_max * height)
        region = frame_luma_region(frame, x0, y0, x1, y1)
        if region is None:
            return False
        found = locate_anchor(region, height, self.config)
        if found is None or found[0] < self.config.min_match_score:
            return False
        self.match_score, (x, y, box_width, box_height) = found[0], found[1]
        self._box = (x0 + x, y0 + y, box_width, box_height)
        self._scaled = _resized(_native_template(self.config.template), box_height)
        self._misses = 0
        return True


__all__ = [
    "HudAnchorConfig",
    "HudAnchorTracker",
    "frame_luma_region",
    "frame_size",
    "load_hud_anchor_config",
    "locate_anchor",
    "luma_weights",
    "tensor_luma_region",
    "tensor_luma_regions",
]
