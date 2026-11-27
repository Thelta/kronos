from __future__ import annotations

import math
from typing import Any


def compose_star_state_logits(digit_logits: Any, color_logits: Any, unknown_logits: Any | None = None) -> Any:
    """Combine independent color (2-way) and digit (5-way) logits into the
    10-way star-state layout consumed downstream: index = color * 5 + digit.
    With unknown logits, index 10 is the unreadable star-switch state."""
    import torch

    batch_size = digit_logits.shape[0]
    states = (color_logits.unsqueeze(2) + digit_logits.unsqueeze(1)).reshape(batch_size, 10)
    if unknown_logits is None:
        return states
    return torch.cat([states, unknown_logits.reshape(batch_size, 1)], dim=1)


class ArcMarginProduct:
    def __init__(self, *, in_features: int, out_features: int, scale: float, margin: float) -> None:
        import torch
        from torch import nn

        class _Module(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.weight = nn.Parameter(torch.empty(out_features, in_features))
                nn.init.xavier_uniform_(self.weight)
                self.scale = scale
                self.margin = margin
                self.cos_m = math.cos(margin)
                self.sin_m = math.sin(margin)
                self.th = math.cos(math.pi - margin)
                self.mm = math.sin(math.pi - margin) * margin

            def forward(self, embeddings: Any, labels: Any | None) -> Any:
                import torch
                import torch.nn.functional as F

                # ArcFace is numerically sensitive under autocast. Keep it in fp32 and
                # clamp cosine slightly inside [-1, 1] to avoid sqrt/acos edge NaNs.
                with torch.autocast(device_type=embeddings.device.type, enabled=False):
                    normalized_embeddings = F.normalize(embeddings.float(), dim=1)
                    normalized_weight = F.normalize(self.weight.float(), dim=1)
                    cosine = F.linear(normalized_embeddings, normalized_weight).clamp(-0.999999, 0.999999)
                    if labels is None:
                        return cosine * self.scale

                    sine = torch.sqrt((1.0 - cosine.pow(2)).clamp(0.0, 1.0))
                    phi = cosine * self.cos_m - sine * self.sin_m
                    phi = torch.where(cosine > self.th, phi, cosine - self.mm)
                    one_hot = F.one_hot(labels, num_classes=cosine.shape[1]).float()
                    logits = (one_hot * phi) + ((1.0 - one_hot) * cosine)
                    return logits * self.scale

        self.module = _Module()


def build_model(config: Any, num_classes: int) -> Any:
    import timm
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def validate_roi(name: str, roi: list[float]) -> tuple[float, float, float, float]:
        if len(roi) != 4:
            raise ValueError(f"{name} must contain four normalized coordinates [x0, y0, x1, y1].")
        x0, y0, x1, y1 = (float(value) for value in roi)
        if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
            raise ValueError(f"{name} must satisfy 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1.")
        return x0, y0, x1, y1

    class PixelRoiEncoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
            )

        def forward(self, images: Any) -> Any:
            return self.features(images)

    class BlurPool(nn.Module):
        """Fixed binomial low-pass then stride 2 (Zhang 2019): downsampling
        without aliasing, so a sub-pixel input shift moves features smoothly."""

        def __init__(self, channels: int) -> None:
            super().__init__()
            taps = torch.tensor([1.0, 2.0, 1.0])
            kernel = (taps[:, None] * taps[None, :]) / 16.0
            self.register_buffer("kernel", kernel.expand(channels, 1, 3, 3).clone())
            self.channels = channels

        def forward(self, x: Any) -> Any:
            return F.conv2d(F.pad(x, (1, 1, 1, 1), mode="reflect"), self.kernel, stride=2, groups=self.channels)

    class AntiAliasedRoiEncoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()

            def block(cin: int, cout: int) -> list[Any]:
                return [nn.Conv2d(cin, cout, kernel_size=3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]

            self.features = nn.Sequential(
                *block(3, 32), BlurPool(32),
                *block(32, 64), BlurPool(64),
                *block(64, 128), BlurPool(128),
                *block(128, 128),
            )

        def forward(self, images: Any) -> Any:
            return self.features(images)

    star_encoders = {"pixel": PixelRoiEncoder, "antialiased": AntiAliasedRoiEncoder}
    if config.model.star_classifier not in star_encoders:
        raise ValueError(f"model.star_classifier must be one of {sorted(star_encoders)}")

    class MobileNetArcFaceModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone = timm.create_model(
                config.model.model_name,
                pretrained=config.model.pretrained,
                num_classes=0,
                global_pool="avg",
            )
            feature_dim = int(getattr(self.backbone, "head_hidden_size", self.backbone.num_features))
            hidden = int(config.model.roi_hidden_dim)
            empty_hidden = hidden // 2 if hidden >= 2 else 1
            self.embedding_layer = nn.Linear(feature_dim, config.model.embedding_dim, bias=False)
            self.embedding_bn = nn.BatchNorm1d(config.model.embedding_dim)
            self.empty_head = nn.Sequential(
                nn.Linear(feature_dim, empty_hidden),
                nn.ReLU(inplace=True),
                nn.Linear(empty_hidden, 1),
            )
            self.assist_roi = validate_roi("model.assist_roi", config.model.assist_roi)
            self.roi_input_size = int(config.model.roi_input_size)
            self.star_box_expand_x = float(config.model.star_box_expand_x)
            self.star_box_expand_y = float(config.model.star_box_expand_y)
            self.star_box_train_prob = float(config.model.star_box_train_prob)
            self.star_box_jitter = float(config.model.star_box_jitter)
            self.star_crop_size = int(config.model.star_crop_size)
            self.star_locator_input_size = int(config.model.star_locator_input_size)
            self.star_locator_encoder = PixelRoiEncoder()
            self.star_locator_head = nn.Linear(128, 4)
            self.star_classifier_encoder = star_encoders[config.model.star_classifier]()
            self.star_unknown_head = (
                nn.Sequential(nn.Linear(128, empty_hidden), nn.ReLU(inplace=True), nn.Linear(empty_hidden, 1))
                if config.model.star_unknown_state
                else None
            )
            self.star_consistency = float(config.losses.star_consistency_weight) > 0.0
            # Set by the trainer when only star modules train: the frozen
            # identity, empty and assist branches are then not evaluated.
            self.star_only = False
            self.star_consistency_shift = float(config.losses.star_consistency_shift)
            self.star_digit_head = nn.Sequential(
                nn.Linear(128, hidden),
                nn.ReLU(inplace=True),
                nn.Dropout(p=0.1),
                nn.Linear(hidden, 5),
            )
            self.star_color_head = nn.Sequential(
                nn.Linear(128, empty_hidden),
                nn.ReLU(inplace=True),
                nn.Linear(empty_hidden, 2),
            )
            self.assist_encoder = PixelRoiEncoder()
            self.assist_head = nn.Sequential(
                nn.Linear(128, hidden // 2 if hidden >= 2 else 1),
                nn.ReLU(inplace=True),
                nn.Linear(hidden // 2 if hidden >= 2 else 1, 1),
            )
            self.arcface = ArcMarginProduct(
                in_features=config.model.embedding_dim,
                out_features=num_classes,
                scale=config.arcface.scale,
                margin=config.arcface.margin,
            ).module

        def crop_roi(self, images: Any, card_boxes: Any | None, roi: tuple[float, float, float, float]) -> Any:
            height, width = int(images.shape[-2]), int(images.shape[-1])
            x0, y0, x1, y1 = roi
            if card_boxes is None:
                default_boxes = images.new_tensor([0.0, 0.0, float(width), float(height)]).unsqueeze(0)
                card_boxes = default_boxes.repeat(images.shape[0], 1)

            roi_crops = []
            for image, box in zip(images, card_boxes):
                card_left = min(width - 1, max(0, int(math.floor(float(box[0].item())))))
                card_top = min(height - 1, max(0, int(math.floor(float(box[1].item())))))
                card_right = max(card_left + 1, min(width, int(math.ceil(float(box[2].item())))))
                card_bottom = max(card_top + 1, min(height, int(math.ceil(float(box[3].item())))))
                card_width = max(1, card_right - card_left)
                card_height = max(1, card_bottom - card_top)

                left = min(width - 1, max(0, int(math.floor(card_left + x0 * card_width))))
                top = min(height - 1, max(0, int(math.floor(card_top + y0 * card_height))))
                right = max(left + 1, min(width, int(math.ceil(card_left + x1 * card_width))))
                bottom = max(top + 1, min(height, int(math.ceil(card_top + y1 * card_height))))

                roi_image = image[:, top:bottom, left:right].unsqueeze(0)
                roi_crops.append(
                    F.interpolate(
                        roi_image,
                        size=(self.roi_input_size, self.roi_input_size),
                        mode="bilinear",
                        align_corners=False,
                    )
                )

            return torch.cat(roi_crops, dim=0)

        def locate_star(self, images: Any) -> Any:
            """Regress the star badge box as normalized (cx, cy, w, h) in [0, 1]."""
            locator_images = F.interpolate(
                images,
                size=(self.star_locator_input_size, self.star_locator_input_size),
                mode="bilinear",
                align_corners=False,
            )
            features = F.adaptive_avg_pool2d(self.star_locator_encoder(locator_images), output_size=1).flatten(1)
            return torch.sigmoid(self.star_locator_head(features))

        def crop_star(self, images: Any, boxes_cxcywh: Any) -> Any:
            """Sample a star_crop_size crop of each box (plus margin) from the
            full-resolution input via grid_sample. Coordinates are detached so
            classifier gradients never steer the localizer."""
            boxes = boxes_cxcywh.detach()
            cx, cy, w, h = boxes.unbind(dim=1)
            w = (w * (1.0 + 2.0 * self.star_box_expand_x)).clamp_min(2.0 / images.shape[-1])
            h = (h * (1.0 + 2.0 * self.star_box_expand_y)).clamp_min(2.0 / images.shape[-2])
            crop = self.star_crop_size
            steps = torch.linspace(-0.5, 0.5, crop, device=images.device, dtype=images.dtype)
            grid_x = (cx * 2.0 - 1.0).view(-1, 1, 1) + steps.view(1, 1, -1) * (w * 2.0).view(-1, 1, 1)
            grid_y = (cy * 2.0 - 1.0).view(-1, 1, 1) + steps.view(1, -1, 1) * (h * 2.0).view(-1, 1, 1)
            grid = torch.stack(
                [grid_x.expand(-1, crop, -1), grid_y.expand(-1, -1, crop)],
                dim=-1,
            )
            return F.grid_sample(images, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

        def classify_star(self, star_crops: Any) -> tuple[Any, Any, Any | None]:
            features = F.adaptive_avg_pool2d(self.star_classifier_encoder(star_crops), output_size=1).flatten(1)
            unknown = self.star_unknown_head(features).squeeze(1) if self.star_unknown_head is not None else None
            return self.star_digit_head(features), self.star_color_head(features), unknown

        def star_forward(self, images: Any) -> tuple[Any, Any]:
            """Inference star path: locate, zoom, classify. Returns the composed
            10-way state logits and the predicted normalized box."""
            box = self.locate_star(images)
            return compose_star_state_logits(*self.classify_star(self.crop_star(images, box))), box

        def forward(
            self,
            images: Any,
            labels: Any | None = None,
            card_boxes: Any | None = None,
            star_boxes: Any | None = None,
            return_debug: bool = False,
        ) -> dict[str, Any]:
            if self.star_only:
                # Frozen branches cannot change, so their outputs are constant
                # placeholders and their losses carry no gradient.
                batch_size = images.shape[0]
                normalized_embedding = images.new_zeros((batch_size, self.embedding_layer.out_features))
                identity_logits = images.new_zeros((batch_size, self.arcface.weight.shape[0]))
                empty_logits = images.new_zeros(batch_size)
            else:
                feature_map = self.backbone.forward_features(images)
                if isinstance(feature_map, (list, tuple)):
                    feature_map = feature_map[-1]
                if feature_map.ndim != 4:
                    raise ValueError(
                        f"Expected backbone.forward_features() to return a 4D feature map, got shape {tuple(feature_map.shape)}."
                    )
                pooled_features = self.backbone.forward_head(feature_map, pre_logits=True)
                if isinstance(pooled_features, (list, tuple)):
                    pooled_features = pooled_features[-1]
                if pooled_features.ndim > 2:
                    pooled_features = torch.flatten(pooled_features, 1)

                embedding = self.embedding_bn(self.embedding_layer(pooled_features))
                normalized_embedding = F.normalize(embedding, dim=1)
                identity_logits = self.arcface(normalized_embedding, labels)
                empty_logits = self.empty_head(pooled_features).squeeze(1)
            # Star branch: locate the badge, zoom into it at input resolution, and
            # classify the crop. The localizer is supervised against the annotated
            # star_box (see compute_losses); during training the crop is teacher-
            # forced from the (jittered) ground-truth box most of the time so the
            # classifier trains on well-framed crops from the start.
            star_box_pred = self.locate_star(images)
            crop_boxes = star_box_pred
            if self.training and star_boxes is not None:
                width = float(images.shape[-1])
                height = float(images.shape[-2])
                x0, y0, x1, y1 = star_boxes.unbind(dim=1)
                gt_boxes = torch.stack(
                    [
                        (x0 + x1) * (0.5 / width),
                        (y0 + y1) * (0.5 / height),
                        (x1 - x0) / width,
                        (y1 - y0) / height,
                    ],
                    dim=1,
                )
                valid = torch.isfinite(gt_boxes).all(dim=1)
                use_gt = valid & (torch.rand_like(gt_boxes[:, 0]) < self.star_box_train_prob)
                noise = (torch.rand_like(gt_boxes) - 0.5) * (2.0 * self.star_box_jitter)
                jittered = torch.stack(
                    [
                        gt_boxes[:, 0] + noise[:, 0] * gt_boxes[:, 2],
                        gt_boxes[:, 1] + noise[:, 1] * gt_boxes[:, 3],
                        gt_boxes[:, 2] * (1.0 + noise[:, 2]),
                        gt_boxes[:, 3] * (1.0 + noise[:, 3]),
                    ],
                    dim=1,
                )
                crop_boxes = torch.where(use_gt[:, None], jittered, crop_boxes)
            star_crops = self.crop_star(images, crop_boxes)
            star_digit_logits, star_color_logits, star_unknown_logits = self.classify_star(star_crops)
            consistency_outputs = {}
            if self.training and self.star_consistency:
                # A second view of the same badge, shifted within the box, gives
                # the consistency loss something to hold stable.
                offset = (torch.rand_like(crop_boxes[:, :2]) - 0.5) * (2.0 * self.star_consistency_shift)
                alt_boxes = torch.cat([crop_boxes[:, :2] + offset * crop_boxes[:, 2:], crop_boxes[:, 2:]], dim=1)
                alt_digit_logits, alt_color_logits, alt_unknown_logits = self.classify_star(self.crop_star(images, alt_boxes))
                consistency_outputs = {
                    "star_digit_logits_alt": alt_digit_logits,
                    "star_color_logits_alt": alt_color_logits,
                    "star_state_logits_alt": compose_star_state_logits(alt_digit_logits, alt_color_logits, alt_unknown_logits),
                }

            if self.star_only:
                assist_logits = images.new_zeros(images.shape[0])
            else:
                assist_images = self.crop_roi(images, card_boxes, self.assist_roi)
                assist_feature_map = self.assist_encoder(assist_images)
                assist_features = F.adaptive_avg_pool2d(assist_feature_map, output_size=1).flatten(1)
                assist_logits = self.assist_head(assist_features).squeeze(1)
            outputs = {
                "embedding": normalized_embedding,
                "identity_logits": identity_logits,
                "empty_logits": empty_logits,
                "star_state_logits": compose_star_state_logits(star_digit_logits, star_color_logits, star_unknown_logits),
                "star_digit_logits": star_digit_logits,
                "star_color_logits": star_color_logits,
                "star_box_pred": star_box_pred,
                "assist_logits": assist_logits,
                **consistency_outputs,
            }
            if return_debug:
                outputs["star_crops"] = star_crops
                outputs["star_crop_boxes"] = crop_boxes
            return outputs

    return MobileNetArcFaceModel()
