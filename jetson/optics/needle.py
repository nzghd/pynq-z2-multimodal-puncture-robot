"""沿用 2026-10-23 dual_vision_runtime.py 中的端点候选检测，只接收固定 CSI 原图。"""
import cv2
import numpy as np

DEFAULT_NEEDLE = dict(
    roi=None, base=None, polarity="dark", contrast=18,
    min_length=45, min_aspect=5.0, max_width=35,
    anchor_tolerance=25, border_margin=5,
)


def needle_result(state, reason, shaft=None, tip=None, **extra):
    return dict(state=state, reason=reason, shaft=shaft, tip=tip, **extra)


def detect_needle(frame, settings, exclude=None):
    """Constrained 2D contour/PCA baseline; never outputs a confirmed physical tip.

    ROI and a point ON the visible proximal shaft are mandatory. They resolve
    endpoint direction, not anatomical registration. All thresholds are pixels
    of the actual CSI image. Contrast polarity must be selected from that image.
    A tapered, visible endpoint is only TIP_CANDIDATE; occlusion can mimic it.
    """
    cfg = dict(DEFAULT_NEEDLE, **settings)
    whole_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if float(whole_gray.mean()) < 8 and float(np.percentile(whole_gray,95)) < 18:
        return needle_result("IMAGE_TOO_DARK", "Check lighting / lens / exposure")
    if cfg["roi"] is None or cfg["base"] is None:
        return needle_result("SETUP_REQUIRED", "Set ROI and click proximal shaft")
    h, w = frame.shape[:2]
    vals = np.asarray(list(cfg["roi"]) + list(cfg["base"]), dtype=float)
    if len(vals) != 6 or not np.all(np.isfinite(vals)) or np.any(vals < 0) or np.any(vals > 1):
        return needle_result("SETUP_REQUIRED", "ROI/base must be normalized [0,1]")
    x0, y0, x1, y1 = np.rint(vals[:4] * [w-1, h-1, w-1, h-1]).astype(int)
    base = vals[4:] * [w-1, h-1] - [x0, y0]
    if x1-x0 < 24 or y1-y0 < 24 or not (0 <= base[0] < x1-x0 and 0 <= base[1] < y1-y0):
        return needle_result("SETUP_REQUIRED", "Invalid ROI or base outside ROI")
    gray = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    # Local contrast rejects slowly changing illumination; no learned model.
    k = int(max(15, 2*cfg["max_width"]+1)) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    if cfg["polarity"] not in ("dark", "bright"):
        return needle_result("SETUP_REQUIRED", "polarity must be dark or bright")
    op = cv2.MORPH_BLACKHAT if cfg["polarity"] == "dark" else cv2.MORPH_TOPHAT
    response = cv2.morphologyEx(gray, op, kernel)
    mask = (response >= cfg["contrast"]).astype(np.uint8)
    if exclude is not None:
        # 只从二值候选中移除经标定投影的标记，不改动原始图像。
        if exclude.shape != (h,w):
            raise ValueError("标记遮罩与相机画幅不匹配")
        mask[exclude[y0:y1,x0:x1] != 0] = 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    options = []
    for label_id in range(1, count):
        if stats[label_id, cv2.CC_STAT_AREA] < 40:
            continue
        yy, xx = np.where(labels == label_id)
        pts = np.column_stack((xx, yy)).astype(np.float64)
        center = pts.mean(axis=0)
        eigenvalues, vectors = np.linalg.eigh(np.cov(pts.T))
        direction = vectors[:, -1]
        normal = np.array([-direction[1], direction[0]])
        s = (pts-center) @ direction
        t = (pts-center) @ normal
        lo, hi = float(s.min()), float(s.max())
        length = hi-lo
        width = float(np.percentile(t, 98)-np.percentile(t, 2)+1)
        if length < cfg["min_length"] or length/max(width, 1) < cfg["min_aspect"] or width > cfg["max_width"]:
            continue
        # An explicit base click must be close to this component, not just its line.
        distance = float(np.sqrt(((pts-base)**2).sum(axis=1).min()))
        if distance > cfg["anchor_tolerance"]:
            continue
        a, b = center+lo*direction, center+hi*direction
        if np.linalg.norm(a-base) > np.linalg.norm(b-base):
            direction = -direction
            s = -s
            lo, hi = -hi, -lo
            a, b = b, a
        base_s = float((base-center) @ direction)
        # Clicking the middle cannot identify which end is the tip.
        direction_known = base_s < lo+0.40*length
        offset = np.array([x0, y0])
        shaft = (tuple((a+offset).tolist()), tuple((b+offset).tolist()))
        margin = cfg["border_margin"]
        distal = pts[s > hi-max(width*2, 8)]
        clipped = np.any((distal[:, 0] < margin) | (distal[:, 0] >= gray.shape[1]-margin) |
                         (distal[:, 1] < margin) | (distal[:, 1] >= gray.shape[0]-margin))
        # Require taper evidence. A plain line's last pixel is not a needle tip.
        mid = t[(s > lo+0.35*length) & (s < lo+0.65*length)]
        end = t[s > hi-max(3.0, 0.025*length)]
        mid_width = float(np.ptp(mid)+1) if len(mid) else 0
        end_width = float(np.ptp(end)+1) if len(end) else mid_width
        taper = mid_width >= 4 and end_width < mid_width*0.70
        # Large lateral departures indicate an intersecting object/curved edge.
        residual = float(np.sqrt(max(eigenvalues[0], 0)))
        options.append(dict(shaft=shaft, tip=tuple((b+offset).tolist()),
                            direction_known=direction_known, clipped=bool(clipped),
                            taper=bool(taper), length_px=length, width_px=width,
                            endpoint_width_px=end_width, residual_px=residual))
    if not options:
        return needle_result("NO_SHAFT", "No eligible shaft near base anchor")
    if len(options) != 1:
        return needle_result("AMBIGUOUS", "Multiple shafts near base; narrow ROI")
    selected = options[0]
    shaft, tip = selected.pop("shaft"), selected.pop("tip")
    if not selected["direction_known"]:
        return needle_result("SHAFT_ONLY", "Click closer to proximal end", shaft=shaft, **selected)
    if selected["clipped"]:
        return needle_result("SHAFT_ONLY", "Distal end touches ROI/image border", shaft=shaft, **selected)
    if exclude is not None:
        # 如果端点邻域碰到被剔除的标记，裁切边缘可能伪造锥尖，保守拒绝。
        tx,ty = np.rint(tip).astype(int)
        m = max(10,int(np.ceil(2 * selected["width_px"])))
        if exclude[max(0,ty-m):ty+m+1,max(0,tx-m):tx+m+1].any():
            return needle_result("SHAFT_ONLY","Endpoint overlaps fiducial region",shaft=shaft,**selected)
    if not selected["taper"]:
        return needle_result("SHAFT_ONLY", "Endpoint lacks visible taper", shaft=shaft, **selected)
    return needle_result("TIP_CANDIDATE", "2D candidate; inspect actual visible tip", shaft, tip, **selected)

