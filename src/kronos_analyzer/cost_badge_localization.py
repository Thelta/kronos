"""Local visual localization for the battle COST badge.

This is deliberately a presence-confirming fallback, not a tracker which
blindly reuses an old box.  OCR establishes a stable HUD anchor; when OCR
misses COST, a current-frame SIFT match inside a small window around that
anchor must pass geometric validation before it can be used.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from importlib.resources import files
import math
from statistics import median
from typing import Any


@dataclass(frozen=True)
class CostBadgeBox:
    left: float
    top: float
    right: float
    bottom: float

    @property
    def width(self) -> float:
        return self.right - self.left

    @property
    def height(self) -> float:
        return self.bottom - self.top

    @property
    def center(self) -> tuple[float, float]:
        return ((self.left + self.right) / 2.0, (self.top + self.bottom) / 2.0)


@dataclass(frozen=True)
class CostBadgeLocalizationConfig:
    """Calibrated local-match and geometry policy for the fixed raid HUD."""

    asset_filename: str = "battle_cost_bg_native.png"
    # This is a deliberately padded surrogate for the OCR COST rectangle, not
    # merely the visible text ink.  It maps the 118x124 native asset to the
    # current model ROI geometry without feeding numeric OCR into the flow.
    asset_label_rect: tuple[float, float, float, float] = (23.0, 10.0, 110.0, 48.0)
    min_anchor_samples: int = 3
    anchor_history_size: int = 9
    search_padding_x_badge_widths: float = 0.85
    search_padding_y_badge_heights: float = 0.75
    nfeatures: int = 500
    contrast_threshold: float = 0.01
    edge_threshold: float = 15.0
    ratio_threshold: float = 0.75
    min_good_matches: int = 6
    min_ransac_inliers: int = 5
    # Frame 1128 is a known real positive with 6/16 SIFT inliers.  The count,
    # geometry and local search gates remain mandatory, so 0.35 retains it
    # without accepting a low-support affine fit.
    min_inlier_ratio: float = 0.35
    max_rotation_degrees: float = 10.0
    min_scale_ratio: float = 0.75
    max_scale_ratio: float = 1.25
    max_center_distance_badge_widths: float = 0.75
    min_aspect_ratio: float = 0.7
    max_aspect_ratio: float = 1.4
    ransac_reprojection_threshold: float = 3.0

    def __post_init__(self) -> None:
        left, top, right, bottom = self.asset_label_rect
        if not (right > left and bottom > top):
            raise ValueError("asset_label_rect must have positive dimensions")
        if self.min_anchor_samples <= 0 or self.anchor_history_size < self.min_anchor_samples:
            raise ValueError("anchor sample counts are incompatible")
        if not 0.0 < self.ratio_threshold < 1.0:
            raise ValueError("ratio_threshold must be between zero and one")
        if self.min_good_matches < 2 or self.min_ransac_inliers < 2:
            raise ValueError("match and inlier gates must permit an affine fit")
        if not 0.0 < self.min_inlier_ratio <= 1.0:
            raise ValueError("min_inlier_ratio must be between zero and one")
        if not 0.0 < self.min_scale_ratio <= self.max_scale_ratio:
            raise ValueError("scale bounds are invalid")


@dataclass(frozen=True)
class CostBadgeVisualAnchor:
    frame_size: tuple[int, int]
    center_norm: tuple[float, float]
    badge_size_norm: tuple[float, float]
    sample_count: int

    def badge_box(self) -> CostBadgeBox:
        width, height = self.frame_size
        center_x, center_y = self.center_norm[0] * width, self.center_norm[1] * height
        badge_width, badge_height = (
            self.badge_size_norm[0] * width,
            self.badge_size_norm[1] * height,
        )
        return CostBadgeBox(
            center_x - badge_width / 2.0,
            center_y - badge_height / 2.0,
            center_x + badge_width / 2.0,
            center_y + badge_height / 2.0,
        )

    def label_box(
        self,
        config: CostBadgeLocalizationConfig | None = None,
    ) -> CostBadgeBox:
        """Recover stable COST-label geometry from the median badge anchor."""

        config = config or CostBadgeLocalizationConfig()
        badge = self.badge_box()
        scale = badge.width / 118.0
        label_left, label_top, label_right, label_bottom = config.asset_label_rect
        return CostBadgeBox(
            badge.left + label_left * scale,
            badge.top + label_top * scale,
            badge.left + label_right * scale,
            badge.top + label_bottom * scale,
        )


@dataclass
class CostBadgeVisualAnchorTracker:
    """Median OCR-derived anchor state, isolated from the skill ROI tracker."""

    config: CostBadgeLocalizationConfig = field(default_factory=CostBadgeLocalizationConfig)
    _frame_size: tuple[int, int] | None = field(default=None, init=False, repr=False)
    _samples: list[tuple[float, float, float, float]] = field(default_factory=list, init=False, repr=False)

    def reset(self) -> None:
        self._frame_size = None
        self._samples.clear()

    def update_from_label(self, label_box: Any, frame_shape: tuple[int, int]) -> CostBadgeVisualAnchor:
        frame_height, frame_width = frame_shape
        frame_size = (int(frame_width), int(frame_height))
        if self._frame_size != frame_size:
            self.reset()
            self._frame_size = frame_size
        badge = _badge_box_from_label(label_box, self.config)
        self._samples.append(
            (
                badge.center[0] / frame_width,
                badge.center[1] / frame_height,
                badge.width / frame_width,
                badge.height / frame_height,
            )
        )
        del self._samples[:-self.config.anchor_history_size]
        return self.anchor

    @property
    def anchor(self) -> CostBadgeVisualAnchor | None:
        if self._frame_size is None or len(self._samples) < self.config.min_anchor_samples:
            return None
        return CostBadgeVisualAnchor(
            frame_size=self._frame_size,
            center_norm=(median(value[0] for value in self._samples), median(value[1] for value in self._samples)),
            badge_size_norm=(median(value[2] for value in self._samples), median(value[3] for value in self._samples)),
            sample_count=len(self._samples),
        )

    @property
    def sample_count(self) -> int:
        return len(self._samples)


@dataclass(frozen=True)
class CostBadgeLocalization:
    accepted: bool
    issue: str | None
    label_box: CostBadgeBox | None
    badge_box: CostBadgeBox | None
    search_region_xyxy: tuple[int, int, int, int] | None
    template_keypoint_count: int
    local_keypoint_count: int
    good_match_count: int
    inlier_count: int
    inlier_ratio: float | None
    scale: float | None
    rotation_degrees: float | None

    def diagnostics(self) -> dict[str, Any]:
        payload = asdict(self)
        for key in ("label_box", "badge_box"):
            value = payload[key]
            if value is not None:
                payload[key] = [value["left"], value["top"], value["right"], value["bottom"]]
        return payload


class CostBadgeLocalizer:
    """Cache one no-digit badge template and confirm it against a local window."""

    def __init__(self, config: CostBadgeLocalizationConfig | None = None) -> None:
        self.config = config or CostBadgeLocalizationConfig()
        self._template_keypoints: Any = None
        self._template_descriptors: Any = None
        self._template_shape: tuple[int, int] | None = None

    def localize(self, image_array: Any, anchor: CostBadgeVisualAnchor | None) -> CostBadgeLocalization:
        if anchor is None:
            return _rejected("anchor_unavailable")
        frame_height, frame_width = image_array.shape[:2]
        if anchor.frame_size != (frame_width, frame_height):
            return _rejected("anchor_frame_size_mismatch")
        self._ensure_template()
        assert self._template_keypoints is not None
        assert self._template_descriptors is not None
        assert self._template_shape is not None
        search = _search_region(anchor.badge_box(), frame_width, frame_height, self.config)
        left, top, right, bottom = search
        local = image_array[top:bottom, left:right]
        cv2, np = _cv2_numpy()
        gray = cv2.cvtColor(local, cv2.COLOR_BGR2GRAY)
        detector = _sift(self.config, cv2)
        local_keypoints, local_descriptors = detector.detectAndCompute(gray, None)
        common = {
            "search_region_xyxy": search,
            "template_keypoint_count": len(self._template_keypoints),
            "local_keypoint_count": len(local_keypoints),
        }
        if local_descriptors is None or len(local_descriptors) < 2:
            return _rejected("local_descriptors_missing", **common)
        matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=80))
        pairs = matcher.knnMatch(self._template_descriptors, local_descriptors, k=2)
        good = [pair[0] for pair in pairs if len(pair) == 2 and pair[0].distance < self.config.ratio_threshold * pair[1].distance]
        common["good_match_count"] = len(good)
        if len(good) < self.config.min_good_matches:
            return _rejected("too_few_ratio_matches", **common)
        source = np.float32([self._template_keypoints[item.queryIdx].pt for item in good]).reshape(-1, 1, 2)
        destination = np.float32([
            (local_keypoints[item.trainIdx].pt[0] + left, local_keypoints[item.trainIdx].pt[1] + top)
            for item in good
        ]).reshape(-1, 1, 2)
        matrix, mask = cv2.estimateAffinePartial2D(
            source, destination, method=cv2.RANSAC,
            ransacReprojThreshold=self.config.ransac_reprojection_threshold,
            maxIters=2000, confidence=0.99, refineIters=10,
        )
        if matrix is None or mask is None:
            return _rejected("affine_estimation_failed", **common)
        inlier_count = int(mask.reshape(-1).sum())
        inlier_ratio = inlier_count / len(good)
        common.update(inlier_count=inlier_count, inlier_ratio=inlier_ratio)
        if inlier_count < self.config.min_ransac_inliers:
            return _rejected("too_few_ransac_inliers", **common)
        if inlier_ratio < self.config.min_inlier_ratio:
            return _rejected("low_ransac_inlier_ratio", **common)
        badge_box = _project_box(matrix, self._template_shape, cv2, np)
        label_box = _project_rect(matrix, self.config.asset_label_rect, cv2, np)
        scale = math.hypot(float(matrix[0, 0]), float(matrix[1, 0]))
        rotation_degrees = math.degrees(math.atan2(float(matrix[1, 0]), float(matrix[0, 0])))
        common.update(badge_box=badge_box, label_box=label_box, scale=scale, rotation_degrees=rotation_degrees)
        issue = _validate_geometry(badge_box, search, anchor.badge_box(), rotation_degrees, self.config)
        if issue is not None:
            return _rejected(issue, **common)
        return CostBadgeLocalization(True, None, label_box, badge_box, search, len(self._template_keypoints), len(local_keypoints), len(good), inlier_count, inlier_ratio, scale, rotation_degrees)

    def _ensure_template(self) -> None:
        if self._template_descriptors is not None:
            return
        cv2, np = _cv2_numpy()
        payload = files("kronos_analyzer").joinpath("data", self.config.asset_filename).read_bytes()
        image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if image is None or image.ndim != 3 or image.shape[2] != 4:
            raise ValueError("battle-cost localizer asset must be an RGBA image")
        gray = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY)
        keypoints, descriptors = _sift(self.config, cv2).detectAndCompute(gray, image[:, :, 3])
        if descriptors is None or len(keypoints) < self.config.min_good_matches:
            raise ValueError("battle-cost localizer asset has insufficient SIFT descriptors")
        self._template_keypoints = keypoints
        self._template_descriptors = descriptors
        self._template_shape = (image.shape[1], image.shape[0])


def _badge_box_from_label(label_box: Any, config: CostBadgeLocalizationConfig) -> CostBadgeBox:
    label_left, label_top, label_right, _ = (float(label_box.left), float(label_box.top), float(label_box.right), float(label_box.bottom))
    template_left, template_top, template_right, _ = config.asset_label_rect
    scale = max(1e-6, (label_right - label_left) / (template_right - template_left))
    template_width, template_height = 118.0, 124.0
    return CostBadgeBox(
        label_left - template_left * scale,
        label_top - template_top * scale,
        label_left + (template_width - template_left) * scale,
        label_top + (template_height - template_top) * scale,
    )


def _search_region(badge: CostBadgeBox, frame_width: int, frame_height: int, config: CostBadgeLocalizationConfig) -> tuple[int, int, int, int]:
    left = max(0, int(math.floor(badge.left - badge.width * config.search_padding_x_badge_widths)))
    top = max(0, int(math.floor(badge.top - badge.height * config.search_padding_y_badge_heights)))
    right = min(frame_width, int(math.ceil(badge.right + badge.width * config.search_padding_x_badge_widths)))
    bottom = min(frame_height, int(math.ceil(badge.bottom + badge.height * config.search_padding_y_badge_heights)))
    return left, top, right, bottom


def _project_rect(matrix: Any, rect: tuple[float, float, float, float], cv2: Any, np: Any) -> CostBadgeBox:
    left, top, right, bottom = rect
    points = np.float32([(left, top), (right, top), (right, bottom), (left, bottom)]).reshape(-1, 1, 2)
    transformed = cv2.transform(points, matrix).reshape(-1, 2)
    return CostBadgeBox(float(transformed[:, 0].min()), float(transformed[:, 1].min()), float(transformed[:, 0].max()), float(transformed[:, 1].max()))


def _project_box(matrix: Any, template_shape: tuple[int, int], cv2: Any, np: Any) -> CostBadgeBox:
    return _project_rect(matrix, (0.0, 0.0, float(template_shape[0]), float(template_shape[1])), cv2, np)


def _validate_geometry(candidate: CostBadgeBox, search: tuple[int, int, int, int], expected: CostBadgeBox, rotation_degrees: float, config: CostBadgeLocalizationConfig) -> str | None:
    width, height = candidate.width, candidate.height
    if width <= 1.0 or height <= 1.0 or not math.isfinite(width * height):
        return "degenerate_projected_bounds"
    aspect = width / height
    if not config.min_aspect_ratio <= aspect <= config.max_aspect_ratio:
        return "implausible_projected_aspect"
    if abs(rotation_degrees) > config.max_rotation_degrees:
        return "implausible_rotation"
    scale_x, scale_y = width / expected.width, height / expected.height
    if not (config.min_scale_ratio <= scale_x <= config.max_scale_ratio and config.min_scale_ratio <= scale_y <= config.max_scale_ratio):
        return "implausible_scale"
    center_x, center_y = candidate.center
    left, top, right, bottom = search
    if not (left <= center_x <= right and top <= center_y <= bottom):
        return "projected_center_outside_search"
    expected_x, expected_y = expected.center
    if math.hypot(center_x - expected_x, center_y - expected_y) > config.max_center_distance_badge_widths * expected.width:
        return "projected_center_too_far_from_anchor"
    return None


def _rejected(issue: str, **values: Any) -> CostBadgeLocalization:
    return CostBadgeLocalization(
        accepted=False, issue=issue, label_box=values.get("label_box"), badge_box=values.get("badge_box"),
        search_region_xyxy=values.get("search_region_xyxy"), template_keypoint_count=values.get("template_keypoint_count", 0),
        local_keypoint_count=values.get("local_keypoint_count", 0), good_match_count=values.get("good_match_count", 0),
        inlier_count=values.get("inlier_count", 0), inlier_ratio=values.get("inlier_ratio"), scale=values.get("scale"), rotation_degrees=values.get("rotation_degrees"),
    )


def _cv2_numpy() -> tuple[Any, Any]:
    import cv2
    import numpy as np

    return cv2, np


def _sift(config: CostBadgeLocalizationConfig, cv2: Any) -> Any:
    return cv2.SIFT_create(nfeatures=config.nfeatures, contrastThreshold=config.contrast_threshold, edgeThreshold=config.edge_threshold)


__all__ = [
    "CostBadgeBox", "CostBadgeLocalization", "CostBadgeLocalizationConfig", "CostBadgeLocalizer",
    "CostBadgeVisualAnchor", "CostBadgeVisualAnchorTracker",
]
