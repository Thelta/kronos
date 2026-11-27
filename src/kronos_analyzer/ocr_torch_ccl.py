"""Experimental tensor-only 8-connected components and PCA detector geometry.

All image-sized state stays on the input device. Only accepted component records
(corners, foreground probability mean, pixel count) leave the device.
"""
from __future__ import annotations


def component_records(
    probability,
    threshold: float,
    box_threshold: float,
    min_size: float,
    max_candidates: int,
    dilation_kernel=None,
):
    """Return device records [x0,y0,...,x3,y3,score,pixel_count].

    Scores average probabilities over component pixels, including any pixels
    introduced by optional dilation. PCA extents are intentionally approximate
    alternatives to RapidOCR's contour minimum-area boxes and polygon scores.
    Convergence checks synchronize scalar control flow on CUDA, never a map.
    """
    import torch
    import torch.nn.functional as functional

    mask = probability > threshold
    if dilation_kernel is not None:
        # OpenCV's even-kernel default anchor is floor(kernel_size / 2).
        kh, kw = dilation_kernel.shape
        padded = functional.pad(
            mask[None, None].float(),
            (kw // 2, (kw - 1) // 2, kh // 2, (kh - 1) // 2),
        )
        mask = functional.max_pool2d(padded, (kh, kw), stride=1)[0, 0].bool()
    height, width = mask.shape
    ids = torch.full((height, width), -1, device=mask.device, dtype=torch.int64)
    coords = mask.nonzero()
    count = coords.shape[0]
    if count == 0:
        return probability.new_empty((0, 10))
    ids[mask] = torch.arange(count, device=mask.device)
    edges = []
    for dy, dx in ((0, 1), (1, -1), (1, 0), (1, 1)):
        y0, y1 = 0, height - dy
        x0, x1 = max(0, -dx), min(width, width - dx)
        a = ids[y0:y1, x0:x1].reshape(-1)
        b = ids[y0 + dy:y1 + dy, x0 + dx:x1 + dx].reshape(-1)
        valid = (a >= 0) & (b >= 0)
        edges.append(torch.stack((a[valid], b[valid])))
    edges = torch.cat(edges, dim=1)
    parents = torch.arange(count, device=mask.device)
    # Hook larger roots to smaller roots then compress to a fixed point. There
    # is deliberately no iteration cap: winding/long components must converge.
    while True:
        roots_a, roots_b = parents[edges[0]], parents[edges[1]]
        updated = parents.clone()
        updated.scatter_reduce_(
            0, torch.maximum(roots_a, roots_b), torch.minimum(roots_a, roots_b),
            reduce="amin", include_self=True,
        )
        while True:
            compressed = updated[updated]
            if torch.equal(compressed, updated):
                break
            updated = compressed
        if torch.equal(updated, parents):
            break
        parents = updated
    roots, inverse = torch.unique(parents, sorted=True, return_inverse=True)
    components = roots.shape[0]
    xy = coords[:, [1, 0]].to(torch.float32)
    ones = torch.ones(count, device=mask.device)
    counts = torch.zeros(components, device=mask.device).scatter_add_(0, inverse, ones)
    sums = torch.zeros((components, 2), device=mask.device)
    sums.scatter_add_(0, inverse[:, None].expand(-1, 2), xy)
    centers = sums / counts[:, None]
    centered = xy - centers[inverse]
    moments = torch.stack(
        (centered[:, 0] ** 2, centered[:, 0] * centered[:, 1], centered[:, 1] ** 2),
        dim=1,
    )
    sums = torch.zeros((components, 3), device=mask.device)
    sums.scatter_add_(0, inverse[:, None].expand(-1, 3), moments)
    covariance_x, covariance_xy, covariance_y = (sums / counts[:, None]).unbind(dim=1)
    angle = .5 * torch.atan2(2 * covariance_xy, covariance_x - covariance_y)
    axis = torch.stack((angle.cos(), angle.sin()), dim=1)
    perpendicular = torch.stack((-angle.sin(), angle.cos()), dim=1)
    u = (xy * axis[inverse]).sum(dim=1)
    v = (xy * perpendicular[inverse]).sum(dim=1)
    lows, highs = [], []
    for projection in (u, v):
        low = torch.full((components,), float("inf"), device=mask.device)
        high = torch.full((components,), -float("inf"), device=mask.device)
        lows.append(low.scatter_reduce_(
            0, inverse, projection, reduce="amin", include_self=True,
        ))
        highs.append(high.scatter_reduce_(
            0, inverse, projection, reduce="amax", include_self=True,
        ))
    scores = torch.zeros(components, device=mask.device)
    scores.scatter_add_(0, inverse, probability[mask].float())
    scores = scores / counts
    short_side = torch.minimum(highs[0] - lows[0], highs[1] - lows[1])
    accepted = (scores >= box_threshold) & (short_side >= min_size)
    # Reverse raster component order follows OpenCV's typical contour ordering.
    selected = accepted.nonzero().flatten().flip(0)[:max_candidates]
    axis, perpendicular = axis[selected], perpendicular[selected]
    extents = (
        (lows[0], lows[1]), (highs[0], lows[1]),
        (highs[0], highs[1]), (lows[0], highs[1]),
    )
    corners = torch.stack(tuple(
        axis * us[selected, None] + perpendicular * vs[selected, None]
        for us, vs in extents
    ), dim=1)
    return torch.cat(
        (corners.flatten(1), scores[selected, None], counts[selected, None]), dim=1,
    )
