"""OCR-guided local native AUTO registration used only for gauge acquisition."""
from __future__ import annotations
from dataclasses import replace
import math
from .config import CostGaugeTrackingConfig
from .cost_gauge_localization import calibrate_auto_ocr, resolve_cost_gauge

def match_auto_local(frame, native, box, layout, *, dense=False, config=None):
    import cv2
    import numpy as np

    cfg = config or CostGaugeTrackingConfig()
    l, t, r, b = box
    oh = b-t
    # Height remains useful when OCR merges the keyboard shortcut with AUTO.
    # Search margins and scale uncertainty are experimental, in OCR-height units.
    pad = oh * cfg.search_padding_heights
    H, W = frame.shape[:2]
    region = (max(0, math.floor(l-pad)), max(0, math.floor(t-pad)),
              min(W, math.ceil(r+pad)), min(H, math.ceil(b+pad)))
    x1, y1, x2, y2 = region
    search = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    # Native interior patch spans 60/128 of the widget height.
    estimated_scale = oh / (layout.auto_artwork_height * layout.auto_artwork_scale * (cfg.template_interior[3]-cfg.template_interior[1])/128)
    lo, hi = estimated_scale * cfg.scale_lower_ratio, estimated_scale * cfg.scale_upper_ratio
    seen, candidates = set(), []

    def evaluate(s):
        w = round(layout.auto_artwork_width * layout.auto_artwork_scale * s)
        h = round(layout.auto_artwork_height * layout.auto_artwork_scale * s)
        if (w, h) in seen or min(w, h) < 4:
            return
        seen.add((w, h))
        tex = cv2.resize(native[:, :, :3], (w, h))
        a, c, e, f = (round(v*n/d) for v, n, d in
                       ((cfg.template_interior[0],w,256),(cfg.template_interior[1],h,128),(cfg.template_interior[2],w,256),(cfg.template_interior[3],h,128)))
        inner = cv2.cvtColor(tex[c:f, a:e], cv2.COLOR_BGR2GRAY)
        if min(inner.shape) < 2 or inner.shape[0] > search.shape[0] or inner.shape[1] > search.shape[1]:
            return
        _, score, _, loc = cv2.minMaxLoc(cv2.matchTemplate(search, inner, cv2.TM_CCOEFF_NORMED))
        x, y = x1+loc[0]-a, y1+loc[1]-c
        candidates.append((score, s, (x,y,x+w,y+h), (x+a,y+c,x+e,y+f)))

    if dense:
        for s in np.linspace(lo, hi, max(2, math.ceil((hi-lo)/cfg.fine_scale_step)+1)):
            evaluate(s)
    else:
        coarse = np.linspace(lo, hi, cfg.coarse_scale_count)
        for s in coarse:
            evaluate(s)
        # Refine two peaks to avoid committing to a poor coarse scale sample.
        step = coarse[1]-coarse[0]
        for _, s, _, _ in sorted(candidates, reverse=True)[:2]:
            for refined in np.linspace(max(lo,s-step), min(hi,s+step), cfg.refinement_scale_count):
                evaluate(refined)
        if candidates:
            _, s, _, _ = max(candidates)
            # Final +/- three widget pixels: gauge offsets amplify scale error.
            radius = cfg.fine_radius_pixels / (layout.auto_artwork_width * layout.auto_artwork_scale)
            fine_lo, fine_hi = max(lo,s-radius), min(hi,s+radius)
            for refined in np.linspace(fine_lo, fine_hi, math.ceil((fine_hi-fine_lo)/cfg.fine_scale_step)+1):
                evaluate(refined)
    if not candidates:
        return {"accepted": False, "issue": "no_template_fit", "search": region}
    score, scale, widget, interior = max(candidates)
    calibration = calibrate_auto_ocr(interior, widget, layout)
    proposal = resolve_cost_gauge(interior, (W,H), replace(layout, **calibration))
    if score < cfg.min_template_score:
        proposal.update(accepted=False, issue="weak_auto_template_match")
    return {"accepted": proposal["accepted"], "match_score": score, "search": region,
            "scale_range": [lo,hi], "scales_tested": len(seen),
            "auto_widget_xyxy": widget, "proposal": proposal}

