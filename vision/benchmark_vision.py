"""Offline CPU benchmark on the board's saved frame; does not access devices."""
import cProfile
import io
import json
import pstats
import time
from pathlib import Path
import cv2
import numpy as np
import pynq_vision as app

root = Path(__file__).resolve().parent
frame = cv2.imread(str(root / 'vision_raw.jpg'))
if frame is None:
    raise RuntimeError('Need a captured raw frame')
core = app.core
original_remove = app.ORIGINAL_REMOVE
settings = {key: getattr(core, key) for key in [
    'PROCESS_SIZE', 'BLACKHAT_KERNELS', 'FRANGI_SIGMAS', 'MIN_MASK_AREA',
    'MIN_SEGMENT_LENGTH', 'LOCAL_RADIUS', 'ARM_ERODE_PX', 'CLOSE_KSIZE',
    'MIN_ROI_EDGE', 'MIN_ARM_EDGE', 'MIN_BAD_NODE_CLEARANCE',
    'MAX_SEGMENTS_EVAL', 'TOP_POINTS_PER_SEGMENT']}


def remove_lut(mask):
    count, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
    keep = (stats[:, cv2.CC_STAT_AREA] >= core.MIN_MASK_AREA).astype(np.uint8) * 255
    keep[0] = 0
    return keep[labels]


def configure(size, use_lut):
    for key, value in settings.items():
        setattr(core, key, value)
    core.remove_small_components = remove_lut if use_lut else original_remove
    ratio = size / 256.0
    core.PROCESS_SIZE = size
    core.BLACKHAT_KERNELS = [max(3, round(x * ratio) | 1) for x in settings['BLACKHAT_KERNELS']]
    core.FRANGI_SIGMAS = [max(0.8, x * ratio) for x in settings['FRANGI_SIGMAS']]
    for key in ['MIN_SEGMENT_LENGTH', 'LOCAL_RADIUS', 'ARM_ERODE_PX',
                'MIN_ROI_EDGE', 'MIN_ARM_EDGE', 'MIN_BAD_NODE_CLEARANCE']:
        setattr(core, key, max(2, round(settings[key] * ratio)))
    core.MIN_MASK_AREA = max(3, round(settings['MIN_MASK_AREA'] * ratio * ratio))
    if size < 256:
        core.MAX_SEGMENTS_EVAL = 4
        core.TOP_POINTS_PER_SEGMENT = 2


rows = []
for size, use_lut in [(256, False), (256, True), (160, True), (128, True)]:
    processor = app.Processor(profile='detail')
    configure(size, use_lut)
    times = []
    profile = cProfile.Profile()
    for i in range(3):
        start = time.perf_counter()
        if i == 1 and not use_lut:
            profile.enable()
        ui, info = processor.process(frame)
        profile.disable()
        times.append((time.perf_counter() - start) * 1000)
    row = dict(size=size, lut=use_lut, total_median_ms=float(np.median(times)),
               last_timing=info['timings_ms'], mask_pixels=info['mask_pixels'])
    print(json.dumps(row), flush=True)
    rows.append(row)
    if not use_lut:
        stream = io.StringIO()
        pstats.Stats(profile, stream=stream).sort_stats('cumulative').print_stats(22)
        (root / 'vision_cpu_profile.txt').write_text(stream.getvalue())
    # Confirm exact equivalence of component filtering on this segmentation mask.
    debug = core.segment_fast(core.get_roi(frame)[0])
    assert np.array_equal(original_remove(debug['mask']), remove_lut(debug['mask']))
(root / 'vision_benchmark.json').write_text(json.dumps(rows, indent=2))
print('BENCHMARK_COMPLETE', flush=True)
