
# ============================================================
# Jetson NIR Vein Guidance - Realtime/Fast v2
#
# v2 重点：
# 1) 左侧加入真实 NIR/CLAHE + 绿色静脉 + P=(u,v)
# 2) 右侧保留 AI-GUIDE 风格十字准星
# 3) PROCESS_SIZE 降到 256（turbo）
# 4) 决策只评估少量最长骨架段、少量最佳点
# 5) 可选 CuPy/CUDA 加速 Frangi/Hessian；不可用时自动回退 CPU
#
# 注意：
# - CUDA 只加速部分分割。选段/连通域/骨架仍主要在 CPU。
# - P=(u,v) 仍映射回原始 1280x720 图像坐标。
# - 不控制电机/针。
# ============================================================

import time
from collections import deque

import cv2
import numpy as np

try:
    from IPython.display import display, Image
    IN_NOTEBOOK = True
except Exception:
    IN_NOTEBOOK = False


# ============================================================
# 0. CPU / CUDA 检测
# ============================================================

cv2.setUseOptimized(True)
try:
    cv2.setNumThreads(4)
except Exception:
    pass

# "auto" / "cpu" / "cupy"
ACCEL_BACKEND = "auto"

CUPY_AVAILABLE = False
cp = None
cnd = None

try:
    import cupy as _cp
    import cupyx.scipy.ndimage as _cnd

    if int(_cp.cuda.runtime.getDeviceCount()) > 0:
        cp = _cp
        cnd = _cnd
        CUPY_AVAILABLE = True
except Exception:
    CUPY_AVAILABLE = False

try:
    OPENCV_CUDA_DEVICES = (
        int(cv2.cuda.getCudaEnabledDeviceCount())
        if hasattr(cv2, "cuda")
        else 0
    )
except Exception:
    OPENCV_CUDA_DEVICES = 0


def get_accel_backend():
    if ACCEL_BACKEND == "cpu":
        return "cpu"

    if ACCEL_BACKEND == "cupy":
        if not CUPY_AVAILABLE:
            raise RuntimeError(
                "ACCEL_BACKEND='cupy'，但当前 Python 环境没有可用的 CuPy/CUDA。"
            )
        return "cupy"

    # auto
    return "cupy" if CUPY_AVAILABLE else "cpu"


def acceleration_report():
    print("OpenCV:", cv2.__version__)
    print("OpenCV optimized:", cv2.useOptimized())

    try:
        print("OpenCV CPU threads:", cv2.getNumThreads())
    except Exception:
        pass

    print("cv2.cuda device count:", OPENCV_CUDA_DEVICES)
    print("CuPy CUDA available:", CUPY_AVAILABLE)
    print("Fast v2 Frangi backend:", get_accel_backend())

    if get_accel_backend() == "cpu":
        print("=> Frangi/Hessian 使用 CPU。")
        print("   若 cv2.cuda=0，也说明当前 OpenCV 本身没有 CUDA 后端。")
    else:
        print("=> Frangi/Hessian 将尝试使用 CuPy CUDA。")
        print("   Black-hat、骨架、connected components、选点仍主要在 CPU。")


acceleration_report()


# ============================================================
# 1. Realtime profile
# ============================================================

FAST_PROFILE = "turbo"     # "turbo" / "balanced"

if FAST_PROFILE == "turbo":
    PROCESS_SIZE = 256

    BLACKHAT_KERNELS = [7, 13]
    FRANGI_SIGMAS = [1.6]

    BLACKHAT_WEIGHT = 0.74
    FRANGI_WEIGHT = 0.26

    VESSEL_PERCENTILE = 88.5
    MIN_MASK_AREA = 6

    MIN_SEGMENT_LENGTH = 10
    MIN_GLOBAL_STRAIGHTNESS = 0.45
    MIN_LOCAL_STRAIGHTNESS = 0.62

    LOCAL_RADIUS = 12

elif FAST_PROFILE == "balanced":
    PROCESS_SIZE = 320

    BLACKHAT_KERNELS = [7, 15]
    FRANGI_SIGMAS = [1.5, 2.3]

    BLACKHAT_WEIGHT = 0.68
    FRANGI_WEIGHT = 0.32

    VESSEL_PERCENTILE = 88.0
    MIN_MASK_AREA = 8

    MIN_SEGMENT_LENGTH = 14
    MIN_GLOBAL_STRAIGHTNESS = 0.52
    MIN_LOCAL_STRAIGHTNESS = 0.68

    LOCAL_RADIUS = 15

else:
    raise ValueError("FAST_PROFILE must be 'turbo' or 'balanced'")


# 决策性能关键参数
MAX_SEGMENTS_EVAL = 8
TOP_POINTS_PER_SEGMENT = 3


# ============================================================
# 2. Camera / ROI
# ============================================================

SENSOR_ID = 0
WIDTH = 1280
HEIGHT = 720
FPS = 30
FLIP_METHOD = 0

MANUAL_CAMERA = True
EXPOSURE_NS = 8_000_000
ANALOG_GAIN = 1.0
ISP_DIGITAL_GAIN = 1.0

ROI_MODE = "center_square"
ROI_SCALE = 1.0

CLAHE_CLIP = 2.0
CLAHE_GRID = 8

ARM_ERODE_PX = 6
CLOSE_KSIZE = 3


# ============================================================
# 3. Candidate / guidance
# ============================================================

# PROCESS_SIZE 分辨率下的像素门限
MIN_ROI_EDGE = 9
MIN_ARM_EDGE = 4
MIN_BAD_NODE_CLEARANCE = 4

STABLE_FRAMES = 2
STABLE_RADIUS_PX_FULL = 26.0

# 先用图像中心作为设备中心；接机构前必须重新标定
GUIDE_CENTER_U = WIDTH // 2
GUIDE_CENTER_V = HEIGHT // 2

# 仅是界面工程阈值，不是临床安全阈值
GUIDE_READY_RADIUS_PX = 25.0
GUIDE_NEAR_RADIUS_PX = 80.0


# ============================================================
# 4. UI
# ============================================================

# 左侧是真实视觉，右侧是准星引导
UI_WIDTH = 1100
UI_HEIGHT = 600
REAL_PANEL_W = 535
GUIDE_PANEL_W = UI_WIDTH - REAL_PANEL_W

# "clahe" 看血管最清楚；"raw" 看原相机颜色
REAL_VIEW_MODE = "clahe"

GREEN_ALPHA = 0.66
JPEG_QUALITY = 65

print()
print("FAST_PROFILE =", FAST_PROFILE)
print("PROCESS_SIZE =", PROCESS_SIZE)
print("MAX_SEGMENTS_EVAL =", MAX_SEGMENTS_EVAL)
print("对外坐标 =", WIDTH, "x", HEIGHT, "原始相机像素")


# ============================================================
# 5. Camera
# ============================================================

def gstreamer_pipeline():
    src = f"nvarguscamerasrc sensor-id={SENSOR_ID}"

    if MANUAL_CAMERA:
        src += (
            f' exposuretimerange="{int(EXPOSURE_NS)} {int(EXPOSURE_NS)}"'
            f' gainrange="{float(ANALOG_GAIN)} {float(ANALOG_GAIN)}"'
            f' ispdigitalgainrange="{float(ISP_DIGITAL_GAIN)} {float(ISP_DIGITAL_GAIN)}"'
        )

    return (
        f"{src} ! "
        f"video/x-raw(memory:NVMM), "
        f"width=(int){WIDTH}, height=(int){HEIGHT}, "
        f"framerate=(fraction){FPS}/1 ! "
        f"nvvidconv flip-method={FLIP_METHOD} ! "
        f"video/x-raw, width=(int){WIDTH}, height=(int){HEIGHT}, format=(string)BGRx ! "
        f"videoconvert ! "
        f"video/x-raw, format=(string)BGR ! "
        f"appsink drop=1 max-buffers=1 sync=false"
    )


def open_camera():
    pipe = gstreamer_pipeline()

    print("GStreamer:")
    print(pipe)

    cap = cv2.VideoCapture(
        pipe,
        cv2.CAP_GSTREAMER
    )

    print("cap.isOpened() =", cap.isOpened())

    return cap


def get_roi(frame):
    h, w = frame.shape[:2]

    if ROI_MODE == "full":
        return frame.copy(), (0, 0, w, h)

    side = int(min(h, w) * ROI_SCALE)
    side = max(64, min(side, min(h, w)))

    cx, cy = w // 2, h // 2

    x1 = cx - side // 2
    y1 = cy - side // 2
    x2 = x1 + side
    y2 = y1 + side

    return frame[y1:y2, x1:x2].copy(), (x1, y1, x2, y2)


# ============================================================
# 6. Segmentation helpers
# ============================================================

def normalize01(x):
    x = x.astype(np.float32)

    mn = float(np.min(x))
    mx = float(np.max(x))

    if (
        not np.isfinite(mn)
        or not np.isfinite(mx)
        or mx - mn < 1e-8
    ):
        return np.zeros_like(x, np.float32)

    return np.clip(
        (x - mn) / (mx - mn),
        0.0,
        1.0
    )


def get_arm_mask_fast(gray):
    smooth = cv2.GaussianBlur(
        gray,
        (9, 9),
        0
    )

    _, binary = cv2.threshold(
        smooth,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    h, w = gray.shape

    center_patch = binary[
        max(0, h//2-5):min(h, h//2+5),
        max(0, w//2-5):min(w, w//2+5)
    ]

    if center_patch.size and center_patch.mean() < 127:
        binary = cv2.bitwise_not(binary)

    k = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (9, 9)
    )

    binary = cv2.morphologyEx(
        binary,
        cv2.MORPH_CLOSE,
        k
    )

    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        (binary > 0).astype(np.uint8),
        8
    )

    if n <= 1:
        mask = np.ones_like(gray, np.uint8) * 255
    else:
        cy, cx = h // 2, w // 2
        lab = int(labels[cy, cx])

        if lab <= 0:
            lab = 1 + int(
                np.argmax(
                    stats[1:, cv2.CC_STAT_AREA]
                )
            )

        mask = np.zeros_like(gray, np.uint8)
        mask[labels == lab] = 255

    if ARM_ERODE_PX > 0:
        s = 2 * ARM_ERODE_PX + 1

        ek = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (s, s)
        )

        mask = cv2.erode(
            mask,
            ek
        )

    return mask


def blackhat_fast(gray):
    responses = []

    for ksize in BLACKHAT_KERNELS:
        k = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (int(ksize), int(ksize))
        )

        bh = cv2.morphologyEx(
            gray,
            cv2.MORPH_BLACKHAT,
            k
        )

        responses.append(
            normalize01(bh)
        )

    return np.maximum.reduce(
        responses
    )


# ---------------- CPU Frangi ----------------

def frangi_one_scale_cpu(img01, sigma):
    img = 1.0 - img01.astype(np.float32)

    blur = cv2.GaussianBlur(
        img,
        (0, 0),
        sigmaX=float(sigma),
        sigmaY=float(sigma)
    )

    dxx = cv2.Sobel(
        blur,
        cv2.CV_32F,
        2, 0,
        ksize=3
    ) * (sigma ** 2)

    dyy = cv2.Sobel(
        blur,
        cv2.CV_32F,
        0, 2,
        ksize=3
    ) * (sigma ** 2)

    dxy = cv2.Sobel(
        blur,
        cv2.CV_32F,
        1, 1,
        ksize=3
    ) * (sigma ** 2)

    tmp = np.sqrt(
        np.maximum(
            (dxx - dyy) ** 2
            + 4.0 * dxy ** 2,
            0.0
        )
    )

    l1 = 0.5 * (dxx + dyy - tmp)
    l2 = 0.5 * (dxx + dyy + tmp)

    swap = np.abs(l1) > np.abs(l2)

    lam1 = np.where(swap, l2, l1)
    lam2 = np.where(swap, l1, l2)

    eps = 1e-8

    rb = (
        np.abs(lam1)
        /
        (np.abs(lam2) + eps)
    )

    s = np.sqrt(
        lam1 * lam1
        + lam2 * lam2
    )

    beta = 0.5
    beta2 = 2.0 * beta * beta

    c = max(
        float(np.percentile(s, 95)),
        1e-6
    ) * 0.5

    c2 = 2.0 * c * c

    vessel = (
        np.exp(-(rb ** 2) / beta2)
        *
        (1.0 - np.exp(-(s ** 2) / c2))
    )

    vessel[lam2 > 0] = 0.0

    return normalize01(vessel)


# ---------------- CuPy CUDA Frangi ----------------

_CUPY_FAILED_ONCE = False

def frangi_one_scale_cupy(img01, sigma):
    """
    Experimental CUDA path.
    Uses cupyx.scipy.ndimage Gaussian derivatives.
    Output shape/range matches CPU path approximately, not bit-identically.
    """
    global _CUPY_FAILED_ONCE

    try:
        img = cp.asarray(
            1.0 - img01,
            dtype=cp.float32
        )

        # Gaussian derivative Hessian
        dxx = cnd.gaussian_filter(
            img,
            sigma=float(sigma),
            order=(0, 2),
            mode="nearest"
        ) * (sigma ** 2)

        dyy = cnd.gaussian_filter(
            img,
            sigma=float(sigma),
            order=(2, 0),
            mode="nearest"
        ) * (sigma ** 2)

        dxy = cnd.gaussian_filter(
            img,
            sigma=float(sigma),
            order=(1, 1),
            mode="nearest"
        ) * (sigma ** 2)

        tmp = cp.sqrt(
            cp.maximum(
                (dxx - dyy) ** 2
                + 4.0 * dxy ** 2,
                0.0
            )
        )

        l1 = 0.5 * (dxx + dyy - tmp)
        l2 = 0.5 * (dxx + dyy + tmp)

        swap = cp.abs(l1) > cp.abs(l2)

        lam1 = cp.where(swap, l2, l1)
        lam2 = cp.where(swap, l1, l2)

        eps = cp.float32(1e-8)

        rb = (
            cp.abs(lam1)
            /
            (cp.abs(lam2) + eps)
        )

        s = cp.sqrt(
            lam1 * lam1
            + lam2 * lam2
        )

        beta = cp.float32(0.5)
        beta2 = 2.0 * beta * beta

        c = cp.maximum(
            cp.percentile(s, 95),
            cp.float32(1e-6)
        ) * cp.float32(0.5)

        c2 = 2.0 * c * c

        vessel = (
            cp.exp(-(rb ** 2) / beta2)
            *
            (
                1.0
                - cp.exp(-(s ** 2) / c2)
            )
        )

        vessel = cp.where(
            lam2 > 0,
            cp.float32(0.0),
            vessel
        )

        mn = cp.min(vessel)
        mx = cp.max(vessel)

        vessel = cp.where(
            (mx - mn) > 1e-8,
            (vessel - mn) / (mx - mn),
            cp.zeros_like(vessel)
        )

        out = cp.asnumpy(vessel).astype(
            np.float32,
            copy=False
        )

        return out

    except Exception as e:
        if not _CUPY_FAILED_ONCE:
            print(
                "CuPy Frangi 运行失败，回退 CPU：",
                repr(e)
            )
            _CUPY_FAILED_ONCE = True

        return frangi_one_scale_cpu(
            img01,
            sigma
        )


def frangi_fast(enhanced):
    img01 = (
        enhanced.astype(np.float32)
        / 255.0
    )

    backend = get_accel_backend()

    responses = []

    for sigma in FRANGI_SIGMAS:
        if backend == "cupy":
            resp = frangi_one_scale_cupy(
                img01,
                sigma
            )
        else:
            resp = frangi_one_scale_cpu(
                img01,
                sigma
            )

        responses.append(resp)

    return np.maximum.reduce(
        responses
    )


def remove_small_components(mask_u8):
    binary = (
        mask_u8 > 0
    ).astype(np.uint8)

    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary,
        8
    )

    out = np.zeros_like(mask_u8)

    for i in range(1, n):
        if int(
            stats[i, cv2.CC_STAT_AREA]
        ) >= MIN_MASK_AREA:
            out[
                labels == i
            ] = 255

    return out


def thinning_fast(mask_u8):
    binary = (
        mask_u8 > 0
    ).astype(np.uint8) * 255

    try:
        if (
            hasattr(cv2, "ximgproc")
            and hasattr(
                cv2.ximgproc,
                "thinning"
            )
        ):
            return cv2.ximgproc.thinning(
                binary
            )
    except Exception:
        pass

    # fallback
    img = binary.copy()
    skel = np.zeros_like(img)

    element = cv2.getStructuringElement(
        cv2.MORPH_CROSS,
        (3, 3)
    )

    for _ in range(PROCESS_SIZE + 4):
        eroded = cv2.erode(
            img,
            element
        )

        opened = cv2.dilate(
            eroded,
            element
        )

        temp = cv2.subtract(
            img,
            opened
        )

        skel = cv2.bitwise_or(
            skel,
            temp
        )

        img = eroded

        if cv2.countNonZero(img) == 0:
            break

    return skel


def segment_fast(roi_bgr):
    t0 = time.perf_counter()

    small = cv2.resize(
        roi_bgr,
        (PROCESS_SIZE, PROCESS_SIZE),
        interpolation=cv2.INTER_AREA
    )

    gray = cv2.cvtColor(
        small,
        cv2.COLOR_BGR2GRAY
    )

    clahe = cv2.createCLAHE(
        clipLimit=CLAHE_CLIP,
        tileGridSize=(
            CLAHE_GRID,
            CLAHE_GRID
        )
    )

    enhanced = clahe.apply(gray)

    t1 = time.perf_counter()

    arm_mask = get_arm_mask_fast(
        gray
    )

    bh = blackhat_fast(
        enhanced
    )

    fr = frangi_fast(
        enhanced
    )

    score = normalize01(
        BLACKHAT_WEIGHT * bh
        + FRANGI_WEIGHT * fr
    )

    score[
        arm_mask == 0
    ] = 0.0

    valid = score[
        arm_mask > 0
    ]

    mask = np.zeros_like(
        gray,
        np.uint8
    )

    if (
        valid.size > 0
        and float(np.max(valid)) > 1e-6
    ):
        thr = float(
            np.percentile(
                valid,
                VESSEL_PERCENTILE
            )
        )

        mask[
            (score >= thr)
            & (arm_mask > 0)
        ] = 255

    else:
        thr = 1.0

    if CLOSE_KSIZE > 1:
        k = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (CLOSE_KSIZE, CLOSE_KSIZE)
        )

        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_CLOSE,
            k
        )

    mask = remove_small_components(
        mask
    )

    # 全帧 skeleton 只计算一次
    skeleton = thinning_fast(
        mask
    )

    t2 = time.perf_counter()

    return {
        "small_bgr": small,
        "gray": gray,
        "clahe": enhanced,
        "arm_mask": arm_mask,
        "score": score,
        "mask": mask,
        "skeleton": skeleton,
        "threshold": thr,
        "pre_ms": (t1 - t0) * 1000.0,
        "seg_ms": (t2 - t1) * 1000.0,
        "backend": get_accel_backend(),
    }


# ============================================================
# 7. Fast decision v2
# ============================================================

def skeleton_degree(skeleton):
    sk = (
        skeleton > 0
    ).astype(np.uint8)

    kernel = np.ones(
        (3, 3),
        np.uint8
    )

    return (
        cv2.filter2D(
            sk,
            cv2.CV_16U,
            kernel,
            borderType=cv2.BORDER_CONSTANT
        ).astype(np.int16)
        - sk.astype(np.int16)
    )


def distance_to_points(points_mask):
    if not np.any(points_mask):
        return np.ones(
            points_mask.shape,
            np.float32
        ) * float(
            max(points_mask.shape)
        )

    inv = np.where(
        points_mask > 0,
        0,
        255
    ).astype(np.uint8)

    return cv2.distanceTransform(
        inv,
        cv2.DIST_L2,
        5
    )


def pca_straightness_xy(xs, ys):
    if len(xs) < 4:
        return 0.0

    pts = np.column_stack(
        [xs, ys]
    ).astype(np.float32)

    pts -= pts.mean(
        axis=0,
        keepdims=True
    )

    cov = np.cov(
        pts,
        rowvar=False
    )

    try:
        eig = np.sort(
            np.maximum(
                np.linalg.eigvalsh(cov),
                1e-9
            )
        )
    except np.linalg.LinAlgError:
        return 0.0

    minor = float(eig[0])
    major = float(eig[-1])

    if major <= 1e-9:
        return 0.0

    return float(
        np.clip(
            1.0
            - np.sqrt(minor / major),
            0.0,
            1.0
        )
    )


def local_straightness_fast(
    skeleton,
    x,
    y
):
    r = LOCAL_RADIUS

    h, w = skeleton.shape

    x1 = max(0, x-r)
    x2 = min(w, x+r+1)
    y1 = max(0, y-r)
    y2 = min(h, y+r+1)

    ys, xs = np.where(
        skeleton[
            y1:y2,
            x1:x2
        ] > 0
    )

    if len(xs) < 5:
        return 0.0, 0.0

    xs = (
        xs.astype(np.float32)
        + x1
    )

    ys = (
        ys.astype(np.float32)
        + y1
    )

    keep = (
        (xs-x)**2
        + (ys-y)**2
        <= r*r
    )

    xs = xs[keep]
    ys = ys[keep]

    if len(xs) < 5:
        return 0.0, 0.0

    straight = pca_straightness_xy(
        xs,
        ys
    )

    pts = np.column_stack(
        [xs, ys]
    )

    pts -= pts.mean(
        axis=0,
        keepdims=True
    )

    cov = np.cov(
        pts,
        rowvar=False
    )

    try:
        vals, vecs = np.linalg.eigh(cov)

        axis = vecs[
            :,
            np.argmax(vals)
        ]

        angle = float(
            np.degrees(
                np.arctan2(
                    axis[1],
                    axis[0]
                )
            )
        )
    except np.linalg.LinAlgError:
        angle = 0.0

    while angle >= 90:
        angle -= 180

    while angle < -90:
        angle += 180

    return straight, angle


def _normalize_vector(v):
    if len(v) == 0:
        return v.astype(np.float32)

    v = v.astype(np.float32)

    lo = float(
        np.percentile(v, 10)
    )

    hi = float(
        np.percentile(v, 90)
    )

    if hi - lo < 1e-6:
        return np.ones_like(
            v,
            np.float32
        )

    return np.clip(
        (v - lo) / (hi - lo),
        0.0,
        1.0
    )


def choose_target_fast2(
    debug,
    roi_box,
    full_shape
):
    """
    性能优化点：
    1) 先用 connectedComponentsWithStats 得到 segment 长度
    2) 只评估最长的 MAX_SEGMENTS_EVAL 段
    3) 每段只对其骨架坐标向量打分，不创建多张 full-size score map
    4) 每段最多检查 TOP_POINTS_PER_SEGMENT 个局部点
    """
    t0 = time.perf_counter()

    mask = debug["mask"]
    skel = debug["skeleton"]
    vessel_score = debug["score"]
    arm_mask = debug["arm_mask"]

    if not np.any(skel):
        return None, (
            time.perf_counter() - t0
        ) * 1000.0

    h, w = skel.shape

    deg = skeleton_degree(
        skel
    )

    endpoints = (
        (skel > 0)
        & (deg <= 1)
    ).astype(np.uint8)

    branches = (
        (skel > 0)
        & (deg >= 3)
    ).astype(np.uint8)

    branch_dil = cv2.dilate(
        branches,
        np.ones((3,3), np.uint8),
        iterations=1
    )

    seg_skel = (
        (skel > 0)
        & (branch_dil == 0)
    ).astype(np.uint8)

    nseg, labels, stats, _ = (
        cv2.connectedComponentsWithStats(
            seg_skel,
            8
        )
    )

    if nseg <= 1:
        return None, (
            time.perf_counter() - t0
        ) * 1000.0

    lengths = stats[
        1:,
        cv2.CC_STAT_AREA
    ].astype(np.int32)

    valid_labels = np.where(
        lengths >= MIN_SEGMENT_LENGTH
    )[0] + 1

    if len(valid_labels) == 0:
        return None, (
            time.perf_counter() - t0
        ) * 1000.0

    # 只保留最长若干段
    valid_labels = sorted(
        valid_labels,
        key=lambda lab: int(
            stats[
                lab,
                cv2.CC_STAT_AREA
            ]
        ),
        reverse=True
    )[:MAX_SEGMENTS_EVAL]

    bad_nodes = (
        (endpoints > 0)
        | (branches > 0)
    ).astype(np.uint8)

    bad_clear = distance_to_points(
        bad_nodes
    )

    arm_clear = cv2.distanceTransform(
        (arm_mask > 0).astype(np.uint8),
        cv2.DIST_L2,
        5
    )

    width_map = cv2.distanceTransform(
        (mask > 0).astype(np.uint8),
        cv2.DIST_L2,
        5
    )

    # ROI 边缘距离，只建一次
    yy, xx = np.indices(
        (h, w)
    )

    roi_clear = np.minimum.reduce([
        xx,
        yy,
        w-1-xx,
        h-1-yy
    ]).astype(np.float32)

    best_result = None
    best_rank = -1.0

    max_len = max(
        int(
            stats[
                lab,
                cv2.CC_STAT_AREA
            ]
        )
        for lab in valid_labels
    )

    for lab in valid_labels:
        ys, xs = np.where(
            labels == lab
        )

        length = len(xs)

        if length < MIN_SEGMENT_LENGTH:
            continue

        global_straight = pca_straightness_xy(
            xs,
            ys
        )

        if (
            global_straight
            < MIN_GLOBAL_STRAIGHTNESS
        ):
            continue

        # 只在 segment 自己的坐标向量上筛
        rc = roi_clear[ys, xs]
        ac = arm_clear[ys, xs]
        bc = bad_clear[ys, xs]
        wc = width_map[ys, xs]
        vc = vessel_score[ys, xs]

        keep = (
            (rc >= MIN_ROI_EDGE)
            & (ac >= MIN_ARM_EDGE)
        )

        # 有足够远离端点/分叉的点时再加约束
        strict = keep & (
            bc >= MIN_BAD_NODE_CLEARANCE
        )

        if np.any(strict):
            keep = strict

        if not np.any(keep):
            continue

        kxs = xs[keep]
        kys = ys[keep]

        rc = rc[keep]
        ac = ac[keep]
        bc = bc[keep]
        wc = wc[keep]
        vc = vc[keep]

        point_scores = (
            0.32 * _normalize_vector(bc)
            + 0.22 * _normalize_vector(rc)
            + 0.18 * _normalize_vector(ac)
            + 0.18 * _normalize_vector(wc)
            + 0.10 * np.clip(
                vc.astype(np.float32),
                0.0,
                1.0
            )
        )

        ncheck = min(
            TOP_POINTS_PER_SEGMENT,
            len(point_scores)
        )

        top_idx = np.argpartition(
            point_scores,
            -ncheck
        )[-ncheck:]

        top_idx = top_idx[
            np.argsort(
                point_scores[
                    top_idx
                ]
            )[::-1]
        ]

        local_best = None

        for j in top_idx:
            x = int(kxs[j])
            y = int(kys[j])

            local_straight, angle = (
                local_straightness_fast(
                    skel,
                    x,
                    y
                )
            )

            if (
                local_straight
                < MIN_LOCAL_STRAIGHTNESS
            ):
                continue

            local_best = {
                "x_small": x,
                "y_small": y,
                "point_score": float(
                    point_scores[j]
                ),
                "local_straightness": float(
                    local_straight
                ),
                "axis_angle_deg": float(angle),
                "width_px_small": float(
                    2.0 * width_map[y, x]
                ),
                "roi_edge_small": float(
                    roi_clear[y, x]
                ),
                "arm_edge_small": float(
                    arm_clear[y, x]
                ),
                "bad_node_small": float(
                    bad_clear[y, x]
                ),
            }
            break

        if local_best is None:
            continue

        length_score = float(
            length / max(max_len, 1)
        )

        rank = (
            0.48 * global_straight
            + 0.27 * length_score
            + 0.25 * local_best[
                "point_score"
            ]
        )

        if rank <= best_rank:
            continue

        x1, y1, x2, y2 = roi_box

        roi_w = x2 - x1
        roi_h = y2 - y1

        u = int(round(
            x1
            + (
                local_best["x_small"]
                + 0.5
            )
            * roi_w
            / PROCESS_SIZE
        ))

        v = int(round(
            y1
            + (
                local_best["y_small"]
                + 0.5
            )
            * roi_h
            / PROCESS_SIZE
        ))

        scale_mean = 0.5 * (
            roi_w / PROCESS_SIZE
            + roi_h / PROCESS_SIZE
        )

        best_rank = rank

        best_result = {
            **local_best,
            "u": u,
            "v": v,
            "global_straightness": float(
                global_straight
            ),
            "segment_length_small": int(
                length
            ),
            "segment_length_px_full_est": float(
                length * scale_mean
            ),
            "width_px_full_est": float(
                local_best[
                    "width_px_small"
                ]
                * scale_mean
            ),
            "rank_score": float(
                np.clip(
                    rank,
                    0.0,
                    1.0
                )
            ),
        }

    return best_result, (
        time.perf_counter() - t0
    ) * 1000.0


# ============================================================
# 8. Temporal gate
# ============================================================

class FastGate:
    def __init__(self):
        self.history = deque(
            maxlen=STABLE_FRAMES
        )

    def update(self, candidate):
        if candidate is None:
            self.history.clear()
            return None, "NO TARGET"

        p = np.array(
            [
                candidate["u"],
                candidate["v"]
            ],
            np.float32
        )

        if self.history:
            if any(
                np.linalg.norm(p-old)
                > STABLE_RADIUS_PX_FULL
                for old in self.history
            ):
                self.history.clear()

        self.history.append(p)

        if (
            len(self.history)
            < STABLE_FRAMES
        ):
            return (
                None,
                f"VERIFY {len(self.history)}/{STABLE_FRAMES}"
            )

        return dict(candidate), "CONFIRMED"


# ============================================================
# 9. UI helpers
# ============================================================

def txt(
    img,
    text,
    xy,
    color=(230,230,230),
    scale=0.52,
    thick=1
):
    cv2.putText(
        img,
        text,
        xy,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (0,0,0),
        thick+2,
        cv2.LINE_AA
    )

    cv2.putText(
        img,
        text,
        xy,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thick,
        cv2.LINE_AA
    )


def guide_state(
    candidate,
    target
):
    p = (
        target
        if target is not None
        else candidate
    )

    if p is None:
        return (
            "NO TARGET",
            (150,150,150),
            None,
            None,
            None
        )

    du = float(
        p["u"] - GUIDE_CENTER_U
    )

    dv = float(
        p["v"] - GUIDE_CENTER_V
    )

    dist = float(
        np.hypot(du, dv)
    )

    if target is None:
        return (
            "VERIFY",
            (0,165,255),
            p,
            du,
            dv
        )

    if dist <= GUIDE_READY_RADIUS_PX:
        return (
            "READY_VISUAL",
            (0,220,0),
            p,
            du,
            dv
        )

    if dist <= GUIDE_NEAR_RADIUS_PX:
        return (
            "NEAR",
            (0,220,255),
            p,
            du,
            dv
        )

    return (
        "ALIGN",
        (0,0,255),
        p,
        du,
        dv
    )


def make_real_view(
    roi_bgr,
    roi_box,
    debug,
    candidate,
    target,
    out_w,
    out_h
):
    if REAL_VIEW_MODE == "raw":
        base = debug[
            "small_bgr"
        ].copy()
    else:
        base = cv2.cvtColor(
            debug["clahe"],
            cv2.COLOR_GRAY2BGR
        )

    idx = debug["mask"] > 0

    if np.any(idx):
        base[idx] = (
            base[idx].astype(np.float32)
            * (1.0 - GREEN_ALPHA)
            +
            np.array(
                [0,255,0],
                np.float32
            )
            * GREEN_ALPHA
        ).astype(np.uint8)

    p = (
        target
        if target is not None
        else candidate
    )

    # 设备中心投影到小 ROI
    x1, y1, x2, y2 = roi_box

    roi_w = x2 - x1
    roi_h = y2 - y1

    cx_small = int(round(
        (
            GUIDE_CENTER_U - x1
        )
        * PROCESS_SIZE
        / max(roi_w, 1)
    ))

    cy_small = int(round(
        (
            GUIDE_CENTER_V - y1
        )
        * PROCESS_SIZE
        / max(roi_h, 1)
    ))

    if (
        0 <= cx_small < PROCESS_SIZE
        and 0 <= cy_small < PROCESS_SIZE
    ):
        cv2.drawMarker(
            base,
            (cx_small, cy_small),
            (255,255,255),
            cv2.MARKER_CROSS,
            22,
            1
        )

    if p is not None:
        x = int(p["x_small"])
        y = int(p["y_small"])

        col = (
            (0,0,255)
            if target is not None
            else (0,165,255)
        )

        cv2.circle(
            base,
            (x,y),
            7,
            (255,255,255),
            2,
            cv2.LINE_AA
        )

        cv2.circle(
            base,
            (x,y),
            4,
            col,
            -1,
            cv2.LINE_AA
        )

        ang = np.radians(
            float(
                p.get(
                    "axis_angle_deg",
                    0.0
                )
            )
        )

        dx = int(
            18 * np.cos(ang)
        )
        dy = int(
            18 * np.sin(ang)
        )

        cv2.line(
            base,
            (x-dx,y-dy),
            (x+dx,y+dy),
            (255,0,255),
            1,
            cv2.LINE_AA
        )

    return cv2.resize(
        base,
        (out_w, out_h),
        interpolation=cv2.INTER_NEAREST
    )


def draw_guidance_panel(
    candidate,
    target,
    out_w,
    out_h
):
    panel = np.full(
        (out_h, out_w, 3),
        16,
        np.uint8
    )

    state, color, p, du, dv = (
        guide_state(
            candidate,
            target
        )
    )

    cx = out_w // 2
    cy = out_h // 2 + 15

    cv2.line(
        panel,
        (35,cy),
        (out_w-35,cy),
        (80,80,80),
        1,
        cv2.LINE_AA
    )

    cv2.line(
        panel,
        (cx,55),
        (cx,out_h-48),
        (80,80,80),
        1,
        cv2.LINE_AA
    )

    cv2.drawMarker(
        panel,
        (cx,cy),
        (245,245,245),
        cv2.MARKER_CROSS,
        32,
        2
    )

    txt(
        panel,
        state,
        (16,28),
        color,
        0.70,
        2
    )

    txt(
        panel,
        f"C=({GUIDE_CENTER_U},{GUIDE_CENTER_V})",
        (16,52),
        (170,170,170),
        0.42
    )

    if p is not None:
        # 固定显示 +-320 / +-240 pixel 范围
        sx = (
            (out_w - 90)
            / 640.0
        )

        sy = (
            (out_h - 150)
            / 480.0
        )

        px = int(round(
            cx
            + np.clip(
                du,
                -320,
                320
            )
            * sx
        ))

        py = int(round(
            cy
            + np.clip(
                dv,
                -240,
                240
            )
            * sy
        ))

        cv2.arrowedLine(
            panel,
            (cx,cy),
            (px,py),
            color,
            2,
            cv2.LINE_AA,
            tipLength=0.09
        )

        cv2.circle(
            panel,
            (px,py),
            12,
            (255,255,255),
            2,
            cv2.LINE_AA
        )

        cv2.circle(
            panel,
            (px,py),
            7,
            color,
            -1,
            cv2.LINE_AA
        )

        dist = float(
            np.hypot(
                du,
                dv
            )
        )

        txt(
            panel,
            f"P=({p['u']},{p['v']}) px",
            (16,out_h-88),
            color,
            0.58
        )

        txt(
            panel,
            (
                f"du={du:+.0f}  "
                f"dv={dv:+.0f}  "
                f"|d|={dist:.1f}px"
            ),
            (16,out_h-62),
            (225,225,225),
            0.49
        )

        txt(
            panel,
            (
                f"straight={p['local_straightness']:.2f}  "
                f"len~{p['segment_length_px_full_est']:.0f}px"
            ),
            (16,out_h-37),
            (170,170,170),
            0.40
        )

    return panel, state


def render_ui_v2(
    roi,
    roi_box,
    debug,
    candidate,
    target,
    timings,
    loop_fps
):
    canvas = np.full(
        (UI_HEIGHT, UI_WIDTH, 3),
        10,
        np.uint8
    )

    header_h = 54
    footer_h = 46
    body_h = (
        UI_HEIGHT
        - header_h
        - footer_h
    )

    real = make_real_view(
        roi,
        roi_box,
        debug,
        candidate,
        target,
        REAL_PANEL_W,
        body_h
    )

    guide, state = (
        draw_guidance_panel(
            candidate,
            target,
            GUIDE_PANEL_W,
            body_h
        )
    )

    canvas[
        header_h:
        header_h+body_h,
        0:REAL_PANEL_W
    ] = real

    canvas[
        header_h:
        header_h+body_h,
        REAL_PANEL_W:
        UI_WIDTH
    ] = guide

    txt(
        canvas,
        "REAL NIR / CLAHE + SEGMENTATION",
        (12,34),
        (0,255,0),
        0.54
    )

    txt(
        canvas,
        "TARGET GUIDANCE",
        (
            REAL_PANEL_W+12,
            34
        ),
        (0,255,0),
        0.54
    )

    backend = debug[
        "backend"
    ]

    timing_text = (
        f"pre={timings['pre_ms']:.0f}ms  "
        f"seg={timings['seg_ms']:.0f}ms  "
        f"decision={timings['decision_ms']:.0f}ms  "
        f"FPS={loop_fps:.2f}  "
        f"Frangi={backend.upper()}"
    )

    txt(
        canvas,
        timing_text,
        (12,UI_HEIGHT-17),
        (0,255,0),
        0.42
    )

    txt(
        canvas,
        "2D pixels only | depth unknown | no motor/puncture command",
        (UI_WIDTH-440,UI_HEIGHT-17),
        (0,190,255),
        0.39
    )

    return canvas


# ============================================================
# 10. Live loop
# ============================================================

def preview_fast_v2(
    max_seconds=30
):
    cap = open_camera()

    if not cap.isOpened():
        raise RuntimeError(
            "CSI 摄像头打开失败；先停止其他 Notebook 摄像头单元格"
        )

    gate = FastGate()

    handle = None

    started = time.monotonic()

    frames = 0
    last_result = None

    try:
        for _ in range(8):
            ok, _ = cap.read()

            if not ok:
                raise RuntimeError(
                    "摄像头预热失败"
                )

        while (
            max_seconds is None
            or time.monotonic()
            - started
            < max_seconds
        ):
            ok, frame = cap.read()

            if not ok:
                raise RuntimeError(
                    "相机读取失败"
                )

            roi, box = get_roi(
                frame
            )

            debug = segment_fast(
                roi
            )

            candidate, decision_ms = (
                choose_target_fast2(
                    debug,
                    box,
                    frame.shape
                )
            )

            target, gate_state = (
                gate.update(
                    candidate
                )
            )

            frames += 1

            elapsed = max(
                time.monotonic()
                - started,
                1e-6
            )

            loop_fps = (
                frames / elapsed
            )

            timings = {
                "pre_ms": debug[
                    "pre_ms"
                ],
                "seg_ms": debug[
                    "seg_ms"
                ],
                "decision_ms": decision_ms,
            }

            ui = render_ui_v2(
                roi,
                box,
                debug,
                candidate,
                target,
                timings,
                loop_fps
            )

            last_result = {
                "frame": frame,
                "roi": roi,
                "box": box,
                "debug": debug,
                "candidate": candidate,
                "target": target,
                "gate_state": gate_state,
                "timings": timings,
                "loop_fps": loop_fps,
            }

            ok_jpg, jpg = cv2.imencode(
                ".jpg",
                ui,
                [
                    cv2.IMWRITE_JPEG_QUALITY,
                    JPEG_QUALITY
                ]
            )

            if not ok_jpg:
                raise RuntimeError(
                    "JPEG编码失败"
                )

            if IN_NOTEBOOK:
                obj = Image(
                    data=jpg.tobytes()
                )

                if handle is None:
                    handle = display(
                        obj,
                        display_id=True
                    )
                else:
                    handle.update(
                        obj
                    )

            else:
                cv2.imshow(
                    "Fast v2 Guidance",
                    ui
                )

                if (
                    cv2.waitKey(1)
                    & 0xFF
                ) == ord("q"):
                    break

    except KeyboardInterrupt:
        print("预览已中断。")

    finally:
        cap.release()

        if not IN_NOTEBOOK:
            cv2.destroyAllWindows()

        print("相机已释放。")

    return last_result


# ============================================================
# 11. Benchmark
# ============================================================

def benchmark_fast_v2(
    frames_to_test=12
):
    cap = open_camera()

    if not cap.isOpened():
        raise RuntimeError(
            "摄像头打开失败"
        )

    rows = []

    try:
        for _ in range(8):
            cap.read()

        for _ in range(
            int(frames_to_test)
        ):
            ok, frame = cap.read()

            if not ok:
                break

            roi, box = get_roi(frame)

            t0 = time.perf_counter()

            debug = segment_fast(
                roi
            )

            _, decision_ms = (
                choose_target_fast2(
                    debug,
                    box,
                    frame.shape
                )
            )

            total_ms = (
                time.perf_counter()
                - t0
            ) * 1000.0

            rows.append([
                debug["pre_ms"],
                debug["seg_ms"],
                decision_ms,
                total_ms
            ])

    finally:
        cap.release()

    arr = np.asarray(
        rows,
        np.float32
    )

    if len(arr) == 0:
        print(
            "没有取得有效帧"
        )
        return None

    med = np.median(
        arr,
        axis=0
    )

    print(
        "backend =",
        get_accel_backend()
    )

    print(
        "median ms | "
        f"pre={med[0]:.1f} "
        f"seg={med[1]:.1f} "
        f"decision={med[2]:.1f} "
        f"total={med[3]:.1f}"
    )

    print(
        "estimated algorithm FPS =",
        f"{1000.0/max(med[3],1e-6):.2f}"
    )

    return arr




# ============================================================
# 12. Fast v3 — Target Tracking / Locking
#
# Search -> Acquire -> Track -> Hold -> Lost -> Reacquire
#
# 解决 v2 的核心问题：
#   不再每一帧从全图重新采用“最高分点”作为最终目标，
#   而是在首次锁定后优先追踪上一目标附近、方向/宽度相似的候选。
# ============================================================

# 每帧最多返回多少个候选，供 Tracker 匹配。
V3_MAX_CANDIDATES = 8

# 首次锁定：连续若干帧的最佳候选必须位置接近。
V3_ACQUIRE_FRAMES = 3
V3_ACQUIRE_RADIUS_PX = 45.0

# 跟踪门控：超过这些差异，不认为是同一目标。
V3_TRACK_MAX_DISTANCE_PX = 85.0
V3_TRACK_MAX_ANGLE_DEG = 38.0
V3_TRACK_MIN_WIDTH_RATIO = 0.35

# 正常跟踪更新时，单帧坐标不允许瞬间跳太远。
# 超过该距离时先 HOLD，而不是立刻跳到新点。
V3_DIRECT_UPDATE_MAX_STEP_PX = 38.0

# 连续丢失这么多帧后才解除锁定，重新全局搜索。
V3_LOST_TOLERANCE_FRAMES = 5

# 跟踪匹配的权重。
V3_W_DISTANCE = 0.58
V3_W_ANGLE = 0.17
V3_W_WIDTH = 0.10
V3_W_INTRINSIC = 0.15

# 跟踪内部 anchor 使用 EMA，仅用于匹配，不直接作为输出坐标。
V3_ANCHOR_ALPHA = 0.30

# UI 是否显示当前帧其他候选小点。
V3_DRAW_ALTERNATIVES = True

print()
print("Fast v3 tracking parameters:")
print(" acquire frames =", V3_ACQUIRE_FRAMES)
print(" track max distance =", V3_TRACK_MAX_DISTANCE_PX, "px")
print(" direct update max step =", V3_DIRECT_UPDATE_MAX_STEP_PX, "px")
print(" lost tolerance =", V3_LOST_TOLERANCE_FRAMES, "frames")


# ============================================================
# 13. Candidate generation v3
# ============================================================

def axis_angle_diff_deg(a, b):
    """
    血管轴线没有箭头，角度是 180° 周期。
    返回 0~90° 的最小轴线夹角。
    """
    da = float(a) % 180.0
    db = float(b) % 180.0
    d = abs(da - db)
    return float(min(d, 180.0 - d))


def collect_candidates_fast3(debug, roi_box, full_shape):
    """
    与 v2 的几何逻辑基本一致，但返回多个候选给 Tracker，
    而不是直接只返回一帧内的全局第一名。

    返回：
        candidates: 按 intrinsic rank 从高到低排序
        decision_ms
    """
    t0 = time.perf_counter()

    mask = debug["mask"]
    skel = debug["skeleton"]
    vessel_score = debug["score"]
    arm_mask = debug["arm_mask"]

    if not np.any(skel):
        return [], (time.perf_counter() - t0) * 1000.0

    h, w = skel.shape

    deg = skeleton_degree(skel)

    endpoints = (
        (skel > 0)
        & (deg <= 1)
    ).astype(np.uint8)

    branches = (
        (skel > 0)
        & (deg >= 3)
    ).astype(np.uint8)

    # 分叉附近切开，使 connected components 更接近独立血管段。
    branch_dil = cv2.dilate(
        branches,
        np.ones((3, 3), np.uint8),
        iterations=1
    )

    seg_skel = (
        (skel > 0)
        & (branch_dil == 0)
    ).astype(np.uint8)

    nseg, labels, stats, _ = cv2.connectedComponentsWithStats(
        seg_skel,
        8
    )

    if nseg <= 1:
        return [], (time.perf_counter() - t0) * 1000.0

    lengths = stats[1:, cv2.CC_STAT_AREA].astype(np.int32)

    valid_labels = np.where(
        lengths >= MIN_SEGMENT_LENGTH
    )[0] + 1

    if len(valid_labels) == 0:
        return [], (time.perf_counter() - t0) * 1000.0

    # 只评估最长的少量 segment，保证实时性。
    valid_labels = sorted(
        valid_labels,
        key=lambda lab: int(stats[lab, cv2.CC_STAT_AREA]),
        reverse=True
    )[:MAX_SEGMENTS_EVAL]

    bad_nodes = (
        (endpoints > 0)
        | (branches > 0)
    ).astype(np.uint8)

    bad_clear = distance_to_points(bad_nodes)

    arm_clear = cv2.distanceTransform(
        (arm_mask > 0).astype(np.uint8),
        cv2.DIST_L2,
        5
    )

    width_map = cv2.distanceTransform(
        (mask > 0).astype(np.uint8),
        cv2.DIST_L2,
        5
    )

    yy, xx = np.indices((h, w))
    roi_clear = np.minimum.reduce([
        xx,
        yy,
        w - 1 - xx,
        h - 1 - yy
    ]).astype(np.float32)

    max_len = max(
        int(stats[lab, cv2.CC_STAT_AREA])
        for lab in valid_labels
    )

    x1, y1, x2, y2 = roi_box
    roi_w = x2 - x1
    roi_h = y2 - y1
    scale_mean = 0.5 * (
        roi_w / PROCESS_SIZE
        + roi_h / PROCESS_SIZE
    )

    candidates = []

    for lab in valid_labels:
        ys, xs = np.where(labels == lab)
        length = len(xs)

        if length < MIN_SEGMENT_LENGTH:
            continue

        global_straight = pca_straightness_xy(xs, ys)

        if global_straight < MIN_GLOBAL_STRAIGHTNESS:
            continue

        rc = roi_clear[ys, xs]
        ac = arm_clear[ys, xs]
        bc = bad_clear[ys, xs]
        wc = width_map[ys, xs]
        vc = vessel_score[ys, xs]

        keep = (
            (rc >= MIN_ROI_EDGE)
            & (ac >= MIN_ARM_EDGE)
        )

        # 如果有远离端点/分叉的点，则优先只保留它们。
        strict = keep & (bc >= MIN_BAD_NODE_CLEARANCE)

        if np.any(strict):
            keep = strict

        if not np.any(keep):
            continue

        kxs = xs[keep]
        kys = ys[keep]
        rc2 = rc[keep]
        ac2 = ac[keep]
        bc2 = bc[keep]
        wc2 = wc[keep]
        vc2 = vc[keep]

        point_scores = (
            0.32 * _normalize_vector(bc2)
            + 0.22 * _normalize_vector(rc2)
            + 0.18 * _normalize_vector(ac2)
            + 0.18 * _normalize_vector(wc2)
            + 0.10 * np.clip(vc2.astype(np.float32), 0.0, 1.0)
        )

        ncheck = min(TOP_POINTS_PER_SEGMENT, len(point_scores))

        if ncheck <= 0:
            continue

        top_idx = np.argpartition(
            point_scores,
            -ncheck
        )[-ncheck:]

        top_idx = top_idx[
            np.argsort(point_scores[top_idx])[::-1]
        ]

        local_best = None

        for j in top_idx:
            x = int(kxs[j])
            y = int(kys[j])

            local_straight, angle = local_straightness_fast(
                skel,
                x,
                y
            )

            if local_straight < MIN_LOCAL_STRAIGHTNESS:
                continue

            local_best = {
                "x_small": x,
                "y_small": y,
                "point_score": float(point_scores[j]),
                "local_straightness": float(local_straight),
                "axis_angle_deg": float(angle),
                "width_px_small": float(2.0 * width_map[y, x]),
                "roi_edge_small": float(roi_clear[y, x]),
                "arm_edge_small": float(arm_clear[y, x]),
                "bad_node_small": float(bad_clear[y, x]),
                "segment_label": int(lab),
            }
            break

        if local_best is None:
            continue

        length_score = float(length / max(max_len, 1))

        intrinsic_rank = (
            0.48 * global_straight
            + 0.27 * length_score
            + 0.25 * local_best["point_score"]
        )

        u = int(round(
            x1
            + (local_best["x_small"] + 0.5)
            * roi_w
            / PROCESS_SIZE
        ))

        v = int(round(
            y1
            + (local_best["y_small"] + 0.5)
            * roi_h
            / PROCESS_SIZE
        ))

        candidates.append({
            **local_best,
            "u": u,
            "v": v,
            "global_straightness": float(global_straight),
            "segment_length_small": int(length),
            "segment_length_px_full_est": float(length * scale_mean),
            "width_px_full_est": float(
                local_best["width_px_small"] * scale_mean
            ),
            "rank_score": float(
                np.clip(intrinsic_rank, 0.0, 1.0)
            ),
        })

    candidates.sort(
        key=lambda z: z["rank_score"],
        reverse=True
    )

    return candidates[:V3_MAX_CANDIDATES], (
        time.perf_counter() - t0
    ) * 1000.0


# ============================================================
# 14. Search / Lock / Track / Lost state machine
# ============================================================

class TargetTrackerV3:
    """
    不把“当前帧最高分候选”直接作为最终目标。

    SEARCHING:
        找当前最优候选。

    ACQUIRING:
        要求若干连续帧的最佳候选出现在近似同一位置。

    TRACKING:
        锁定后，根据与上一目标的位置、角度、宽度相似性匹配。

    HOLD:
        当前帧没有可靠匹配时，短时间保留上一个目标，不切到别的血管。

    LOST / REACQUIRE:
        连续丢失超过容忍帧数，解除锁定并重新开始搜索。
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.state = "SEARCHING"

        self.pending = None
        self.acquire_count = 0

        self.locked_target = None

        # anchor 只用于匹配；不直接作为最终输出坐标。
        self.anchor_u = None
        self.anchor_v = None

        self.lock_frames = 0
        self.lost_frames = 0

        self.last_match_score = 0.0
        self.last_distance_px = None
        self.last_angle_diff_deg = None
        self.last_width_ratio = None

    @staticmethod
    def _distance(a, b):
        return float(
            np.hypot(
                float(a["u"]) - float(b["u"]),
                float(a["v"]) - float(b["v"])
            )
        )

    def _acquire_update(self, candidates):
        if not candidates:
            self.pending = None
            self.acquire_count = 0
            self.state = "SEARCHING"
            return None

        best = candidates[0]

        if self.pending is None:
            self.pending = dict(best)
            self.acquire_count = 1
            self.state = "ACQUIRING"
            return None

        d = self._distance(best, self.pending)

        if d <= V3_ACQUIRE_RADIUS_PX:
            self.pending = dict(best)
            self.acquire_count += 1
        else:
            # 新候选离旧候选太远，重新计数。
            self.pending = dict(best)
            self.acquire_count = 1

        self.state = "ACQUIRING"

        if self.acquire_count < V3_ACQUIRE_FRAMES:
            return None

        # 正式锁定。
        self.locked_target = dict(self.pending)
        self.anchor_u = float(self.locked_target["u"])
        self.anchor_v = float(self.locked_target["v"])

        self.lock_frames = 1
        self.lost_frames = 0

        self.last_match_score = 1.0
        self.last_distance_px = 0.0
        self.last_angle_diff_deg = 0.0
        self.last_width_ratio = 1.0

        self.state = "TRACKING"

        return dict(self.locked_target)

    def _track_similarity(self, cand):
        if self.locked_target is None:
            return None

        # 对匹配使用 EMA anchor。
        du = float(cand["u"]) - float(self.anchor_u)
        dv = float(cand["v"]) - float(self.anchor_v)

        dist = float(np.hypot(du, dv))

        angle_diff = axis_angle_diff_deg(
            cand.get("axis_angle_deg", 0.0),
            self.locked_target.get("axis_angle_deg", 0.0)
        )

        w0 = max(
            float(self.locked_target.get("width_px_full_est", 1.0)),
            1e-6
        )

        w1 = max(
            float(cand.get("width_px_full_est", 1.0)),
            1e-6
        )

        width_ratio = min(w0, w1) / max(w0, w1)

        # 硬门控：差太远则不认为是同一目标。
        if dist > V3_TRACK_MAX_DISTANCE_PX:
            return None

        if angle_diff > V3_TRACK_MAX_ANGLE_DEG:
            return None

        if width_ratio < V3_TRACK_MIN_WIDTH_RATIO:
            return None

        distance_sim = float(
            np.exp(
                -(
                    dist
                    / max(V3_TRACK_MAX_DISTANCE_PX * 0.55, 1e-6)
                ) ** 2
            )
        )

        angle_sim = float(
            np.exp(
                -(
                    angle_diff
                    / max(V3_TRACK_MAX_ANGLE_DEG * 0.55, 1e-6)
                ) ** 2
            )
        )

        intrinsic = float(
            np.clip(
                cand.get("rank_score", 0.0),
                0.0,
                1.0
            )
        )

        match_score = (
            V3_W_DISTANCE * distance_sim
            + V3_W_ANGLE * angle_sim
            + V3_W_WIDTH * width_ratio
            + V3_W_INTRINSIC * intrinsic
        )

        return {
            "candidate": cand,
            "match_score": float(match_score),
            "distance_px": dist,
            "angle_diff_deg": angle_diff,
            "width_ratio": float(width_ratio),
        }

    def _tracking_update(self, candidates):
        matches = []

        for cand in candidates:
            m = self._track_similarity(cand)

            if m is not None:
                matches.append(m)

        if not matches:
            self.lost_frames += 1

            if self.lost_frames <= V3_LOST_TOLERANCE_FRAMES:
                self.state = "HOLD"
                # 保持上次锁定点，不立刻跳去别的血管。
                return dict(self.locked_target)

            # 真正丢失，解除锁定。
            old = self.locked_target

            self.state = "LOST"

            self.pending = None
            self.acquire_count = 0

            self.locked_target = None

            self.anchor_u = None
            self.anchor_v = None

            self.lock_frames = 0
            self.lost_frames = 0

            # 当前帧若已有候选，则立即进入重新捕获，不直接跳过去。
            if candidates:
                self.pending = dict(candidates[0])
                self.acquire_count = 1
                self.state = "REACQUIRE"

            return None

        best_match = max(
            matches,
            key=lambda m: m["match_score"]
        )

        cand = best_match["candidate"]
        dist = best_match["distance_px"]

        # 即使匹配通过，如果单帧更新幅度过大也不直接跳。
        if dist > V3_DIRECT_UPDATE_MAX_STEP_PX:
            self.lost_frames += 1
            self.state = "HOLD"

            self.last_match_score = float(best_match["match_score"])
            self.last_distance_px = float(dist)
            self.last_angle_diff_deg = float(best_match["angle_diff_deg"])
            self.last_width_ratio = float(best_match["width_ratio"])

            if self.lost_frames <= V3_LOST_TOLERANCE_FRAMES:
                return dict(self.locked_target)

            # 超过容忍帧数后重新搜索，而不是跳目标。
            self.pending = None
            self.acquire_count = 0
            self.locked_target = None
            self.anchor_u = None
            self.anchor_v = None
            self.lock_frames = 0
            self.lost_frames = 0
            self.state = "LOST"
            return None

        # 正常更新。
        self.lost_frames = 0
        self.lock_frames += 1
        self.state = "TRACKING"

        self.last_match_score = float(best_match["match_score"])
        self.last_distance_px = float(dist)
        self.last_angle_diff_deg = float(best_match["angle_diff_deg"])
        self.last_width_ratio = float(best_match["width_ratio"])

        # anchor EMA 用于下一帧匹配。
        self.anchor_u = (
            (1.0 - V3_ANCHOR_ALPHA) * float(self.anchor_u)
            + V3_ANCHOR_ALPHA * float(cand["u"])
        )

        self.anchor_v = (
            (1.0 - V3_ANCHOR_ALPHA) * float(self.anchor_v)
            + V3_ANCHOR_ALPHA * float(cand["v"])
        )

        # 输出仍然采用“当前帧实际候选坐标”，避免 EMA 坐标漂出血管。
        self.locked_target = dict(cand)

        return dict(self.locked_target)

    def update(self, candidates):
        if self.locked_target is None:
            return self._acquire_update(candidates)

        return self._tracking_update(candidates)

    def telemetry(self):
        return {
            "tracker_state": self.state,
            "lock_frames": int(self.lock_frames),
            "lost_frames": int(self.lost_frames),
            "acquire_count": int(self.acquire_count),
            "match_score": float(self.last_match_score),
            "match_distance_px": self.last_distance_px,
            "angle_diff_deg": self.last_angle_diff_deg,
            "width_ratio": self.last_width_ratio,
        }


# ============================================================
# 15. V3 UI
# ============================================================

def tracker_color(state, alignment_state=None):
    if state in ("SEARCHING", "LOST", "REACQUIRE"):
        return (150, 150, 150)

    if state == "ACQUIRING":
        return (0, 165, 255)

    if state == "HOLD":
        return (255, 80, 190)

    # TRACKING 状态再根据 alignment 状态上色。
    if alignment_state == "READY_VISUAL":
        return (0, 220, 0)

    if alignment_state == "NEAR":
        return (0, 220, 255)

    if alignment_state == "ALIGN":
        return (0, 0, 255)

    return (0, 220, 0)


def alignment_state_for_target(target):
    if target is None:
        return "NO TARGET", None, None, None

    du = float(target["u"] - GUIDE_CENTER_U)
    dv = float(target["v"] - GUIDE_CENTER_V)
    dist = float(np.hypot(du, dv))

    if dist <= GUIDE_READY_RADIUS_PX:
        state = "READY_VISUAL"
    elif dist <= GUIDE_NEAR_RADIUS_PX:
        state = "NEAR"
    else:
        state = "ALIGN"

    return state, du, dv, dist


def make_real_view_v3(
    debug,
    roi_box,
    candidates,
    target,
    tracker_meta,
    out_w,
    out_h
):
    if REAL_VIEW_MODE == "raw":
        base = debug["small_bgr"].copy()
    else:
        base = cv2.cvtColor(
            debug["clahe"],
            cv2.COLOR_GRAY2BGR
        )

    idx = debug["mask"] > 0

    if np.any(idx):
        base[idx] = (
            base[idx].astype(np.float32)
            * (1.0 - GREEN_ALPHA)
            + np.array([0, 255, 0], np.float32)
            * GREEN_ALPHA
        ).astype(np.uint8)

    # 其他候选：小蓝点，仅用于观察。
    if V3_DRAW_ALTERNATIVES:
        for cand in candidates[1:]:
            x = int(cand["x_small"])
            y = int(cand["y_small"])

            cv2.circle(
                base,
                (x, y),
                2,
                (255, 140, 0),
                -1,
                cv2.LINE_AA
            )

    # 设备中心。
    x1, y1, x2, y2 = roi_box
    roi_w = x2 - x1
    roi_h = y2 - y1

    cx_small = int(round(
        (GUIDE_CENTER_U - x1)
        * PROCESS_SIZE
        / max(roi_w, 1)
    ))

    cy_small = int(round(
        (GUIDE_CENTER_V - y1)
        * PROCESS_SIZE
        / max(roi_h, 1)
    ))

    if (
        0 <= cx_small < PROCESS_SIZE
        and 0 <= cy_small < PROCESS_SIZE
    ):
        cv2.drawMarker(
            base,
            (cx_small, cy_small),
            (255, 255, 255),
            cv2.MARKER_CROSS,
            24,
            1
        )

    # 当前锁定目标。
    if target is not None:
        x = int(target["x_small"])
        y = int(target["y_small"])

        align_state, _, _, _ = alignment_state_for_target(target)
        col = tracker_color(
            tracker_meta["tracker_state"],
            align_state
        )

        cv2.circle(
            base,
            (x, y),
            8,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )

        cv2.circle(
            base,
            (x, y),
            5,
            col,
            -1,
            cv2.LINE_AA
        )

        angle = np.radians(
            float(target.get("axis_angle_deg", 0.0))
        )

        dx = int(18 * np.cos(angle))
        dy = int(18 * np.sin(angle))

        cv2.line(
            base,
            (x - dx, y - dy),
            (x + dx, y + dy),
            (255, 0, 255),
            1,
            cv2.LINE_AA
        )

    return cv2.resize(
        base,
        (out_w, out_h),
        interpolation=cv2.INTER_NEAREST
    )


def draw_guidance_panel_v3(
    target,
    tracker_meta,
    out_w,
    out_h
):
    panel = np.full(
        (out_h, out_w, 3),
        16,
        np.uint8
    )

    tracker_state = tracker_meta["tracker_state"]

    align_state, du, dv, dist = alignment_state_for_target(target)

    color = tracker_color(
        tracker_state,
        align_state
    )

    cx = out_w // 2
    cy = out_h // 2 + 18

    cv2.line(
        panel,
        (35, cy),
        (out_w - 35, cy),
        (80, 80, 80),
        1,
        cv2.LINE_AA
    )

    cv2.line(
        panel,
        (cx, 55),
        (cx, out_h - 48),
        (80, 80, 80),
        1,
        cv2.LINE_AA
    )

    cv2.drawMarker(
        panel,
        (cx, cy),
        (245, 245, 245),
        cv2.MARKER_CROSS,
        32,
        2
    )

    top_label = tracker_state

    if tracker_state == "TRACKING":
        top_label = f"TRACKING / {align_state}"

    elif tracker_state == "HOLD":
        top_label = (
            f"HOLD {tracker_meta['lost_frames']}"
            f"/{V3_LOST_TOLERANCE_FRAMES}"
        )

    elif tracker_state in ("ACQUIRING", "REACQUIRE"):
        top_label = (
            f"{tracker_state} "
            f"{tracker_meta['acquire_count']}"
            f"/{V3_ACQUIRE_FRAMES}"
        )

    txt(
        panel,
        top_label,
        (16, 28),
        color,
        0.66,
        2
    )

    txt(
        panel,
        f"C=({GUIDE_CENTER_U},{GUIDE_CENTER_V})",
        (16, 52),
        (170, 170, 170),
        0.42
    )

    if target is not None:
        sx = (out_w - 90) / 640.0
        sy = (out_h - 150) / 480.0

        px = int(round(
            cx
            + np.clip(du, -320, 320) * sx
        ))

        py = int(round(
            cy
            + np.clip(dv, -240, 240) * sy
        ))

        cv2.arrowedLine(
            panel,
            (cx, cy),
            (px, py),
            color,
            2,
            cv2.LINE_AA,
            tipLength=0.09
        )

        cv2.circle(
            panel,
            (px, py),
            12,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )

        cv2.circle(
            panel,
            (px, py),
            7,
            color,
            -1,
            cv2.LINE_AA
        )

        txt(
            panel,
            f"P=({target['u']},{target['v']}) px",
            (16, out_h - 116),
            color,
            0.58
        )

        txt(
            panel,
            (
                f"du={du:+.0f}  dv={dv:+.0f}  "
                f"|d|={dist:.1f}px"
            ),
            (16, out_h - 91),
            (225, 225, 225),
            0.47
        )

        txt(
            panel,
            (
                f"straight={target['local_straightness']:.2f}  "
                f"len~{target['segment_length_px_full_est']:.0f}px  "
                f"width~{target['width_px_full_est']:.1f}px"
            ),
            (16, out_h - 67),
            (170, 170, 170),
            0.40
        )

        txt(
            panel,
            (
                f"lock={tracker_meta['lock_frames']} frames  "
                f"match={tracker_meta['match_score']:.2f}"
            ),
            (16, out_h - 43),
            (160, 210, 255),
            0.40
        )

        if tracker_meta["match_distance_px"] is not None:
            txt(
                panel,
                (
                    f"match d={tracker_meta['match_distance_px']:.1f}px  "
                    f"angle diff={tracker_meta['angle_diff_deg']:.1f} deg  "
                    f"width ratio={tracker_meta['width_ratio']:.2f}"
                ),
                (16, out_h - 20),
                (150, 180, 210),
                0.34
            )

    else:
        txt(
            panel,
            "waiting for a stable vascular target...",
            (70, cy + 70),
            (150, 150, 150),
            0.48
        )

    return panel


def render_ui_v3(
    debug,
    roi_box,
    candidates,
    target,
    tracker_meta,
    timings,
    loop_fps
):
    canvas = np.full(
        (UI_HEIGHT, UI_WIDTH, 3),
        10,
        np.uint8
    )

    header_h = 54
    footer_h = 46
    body_h = UI_HEIGHT - header_h - footer_h

    real = make_real_view_v3(
        debug,
        roi_box,
        candidates,
        target,
        tracker_meta,
        REAL_PANEL_W,
        body_h
    )

    guide = draw_guidance_panel_v3(
        target,
        tracker_meta,
        GUIDE_PANEL_W,
        body_h
    )

    canvas[
        header_h:header_h + body_h,
        0:REAL_PANEL_W
    ] = real

    canvas[
        header_h:header_h + body_h,
        REAL_PANEL_W:UI_WIDTH
    ] = guide

    txt(
        canvas,
        "REAL NIR / CLAHE + TRACKED TARGET",
        (12, 34),
        (0, 255, 0),
        0.51
    )

    txt(
        canvas,
        "TARGET TRACKING / GUIDANCE",
        (REAL_PANEL_W + 12, 34),
        (0, 255, 0),
        0.51
    )

    txt(
        canvas,
        (
            f"pre={timings['pre_ms']:.0f}ms  "
            f"seg={timings['seg_ms']:.0f}ms  "
            f"decision={timings['decision_ms']:.0f}ms  "
            f"track={timings['track_ms']:.1f}ms  "
            f"FPS={loop_fps:.2f}  "
            f"Frangi={debug['backend'].upper()}"
        ),
        (12, UI_HEIGHT - 17),
        (0, 255, 0),
        0.38
    )

    txt(
        canvas,
        "2D image pixels only | depth unknown | no motor/puncture command",
        (UI_WIDTH - 440, UI_HEIGHT - 17),
        (0, 190, 255),
        0.36
    )

    return canvas


# ============================================================
# 16. Live v3
# ============================================================

def preview_fast_v3(max_seconds=30):
    cap = open_camera()

    if not cap.isOpened():
        raise RuntimeError(
            "CSI 摄像头打开失败；先停止其他 Notebook 摄像头单元格"
        )

    tracker = TargetTrackerV3()

    handle = None
    started = time.monotonic()
    frames = 0

    last_result = None

    try:
        for _ in range(8):
            ok, _ = cap.read()

            if not ok:
                raise RuntimeError("摄像头预热失败")

        while (
            max_seconds is None
            or time.monotonic() - started < max_seconds
        ):
            ok, frame = cap.read()

            if not ok:
                raise RuntimeError("相机读取失败")

            roi, box = get_roi(frame)

            debug = segment_fast(roi)

            candidates, decision_ms = collect_candidates_fast3(
                debug,
                box,
                frame.shape
            )

            t_track = time.perf_counter()

            target = tracker.update(candidates)

            track_ms = (
                time.perf_counter() - t_track
            ) * 1000.0

            meta = tracker.telemetry()

            frames += 1

            elapsed = max(
                time.monotonic() - started,
                1e-6
            )

            loop_fps = frames / elapsed

            timings = {
                "pre_ms": debug["pre_ms"],
                "seg_ms": debug["seg_ms"],
                "decision_ms": decision_ms,
                "track_ms": track_ms,
            }

            ui = render_ui_v3(
                debug,
                box,
                candidates,
                target,
                meta,
                timings,
                loop_fps
            )

            last_result = {
                "frame": frame,
                "roi": roi,
                "box": box,
                "debug": debug,
                "candidates": candidates,
                "target": target,
                "tracker": meta,
                "timings": timings,
                "loop_fps": loop_fps,
            }

            ok_jpg, jpg = cv2.imencode(
                ".jpg",
                ui,
                [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
            )

            if not ok_jpg:
                raise RuntimeError("JPEG 编码失败")

            if IN_NOTEBOOK:
                obj = Image(data=jpg.tobytes())

                if handle is None:
                    handle = display(
                        obj,
                        display_id=True
                    )
                else:
                    handle.update(obj)

            else:
                cv2.imshow(
                    "Fast v3 Target Tracking",
                    ui
                )

                if (
                    cv2.waitKey(1) & 0xFF
                ) == ord("q"):
                    break

    except KeyboardInterrupt:
        print("预览已中断。")

    finally:
        cap.release()

        if not IN_NOTEBOOK:
            cv2.destroyAllWindows()

        print("相机已释放。")

    return last_result


# ============================================================
# 17. Benchmark v3
# ============================================================

def benchmark_fast_v3(frames_to_test=15):
    """
    测量：
        pre / seg / decision / tracking / total

    Tracker 会真实运行，因此该测试也能观察状态是否能进入 TRACKING。
    """
    cap = open_camera()

    if not cap.isOpened():
        raise RuntimeError("摄像头打开失败")

    tracker = TargetTrackerV3()
    rows = []
    states = []

    try:
        for _ in range(8):
            cap.read()

        for _ in range(int(frames_to_test)):
            ok, frame = cap.read()

            if not ok:
                break

            roi, box = get_roi(frame)

            t0 = time.perf_counter()

            debug = segment_fast(roi)

            candidates, decision_ms = collect_candidates_fast3(
                debug,
                box,
                frame.shape
            )

            t1 = time.perf_counter()
            _ = tracker.update(candidates)
            track_ms = (
                time.perf_counter() - t1
            ) * 1000.0

            total_ms = (
                time.perf_counter() - t0
            ) * 1000.0

            rows.append([
                debug["pre_ms"],
                debug["seg_ms"],
                decision_ms,
                track_ms,
                total_ms,
                len(candidates),
            ])

            states.append(tracker.state)

    finally:
        cap.release()

    arr = np.asarray(rows, np.float32)

    if len(arr) == 0:
        print("没有取得有效帧")
        return None

    med = np.median(arr, axis=0)

    print("backend =", get_accel_backend())

    print(
        "median ms | "
        f"pre={med[0]:.1f} "
        f"seg={med[1]:.1f} "
        f"decision={med[2]:.1f} "
        f"track={med[3]:.2f} "
        f"total={med[4]:.1f}"
    )

    print(
        "estimated algorithm FPS =",
        f"{1000.0 / max(med[4], 1e-6):.2f}"
    )

    print(
        "median candidate count =",
        f"{med[5]:.1f}"
    )

    print(
        "states =",
        states
    )

    return arr


print()
print("Fast v3 Target Tracking loaded.")
print("先运行 benchmark_fast_v3(15)，再运行 preview_fast_v3(30)。")
