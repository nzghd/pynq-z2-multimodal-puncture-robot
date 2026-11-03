"""Fast-v3 CPU vision, USB camera -> Waveshare HDMI. No actuator interfaces.

Default runs --check: capture, process, save preview; HDMI requires --display.
Uses the existing base overlay and never downloads an FPGA design.
"""
import argparse
import importlib.util
import json
import os
import signal
import sys
import sysconfig
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import fast_v3_core as core

ROOT = Path(__file__).resolve().parent
LOCK_PATH = '/tmp/pynq_hdmi_test_20261018.lock'
ORIGINAL_REMOVE = core.remove_small_components
BASE_SETTINGS = {key: getattr(core, key) for key in (
    'PROCESS_SIZE', 'BLACKHAT_KERNELS', 'FRANGI_SIGMAS', 'MIN_MASK_AREA',
    'MIN_SEGMENT_LENGTH', 'LOCAL_RADIUS', 'ARM_ERODE_PX', 'MIN_ROI_EDGE',
    'MIN_ARM_EDGE', 'MIN_BAD_NODE_CLEARANCE', 'MAX_SEGMENTS_EVAL', 'TOP_POINTS_PER_SEGMENT')}


def remove_small_components_lut(mask):
    """Same area rule as Fast-v3, one indexed lookup instead of N full-image scans."""
    _, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
    keep = (stats[:, cv2.CC_STAT_AREA] >= core.MIN_MASK_AREA).astype(np.uint8) * 255
    keep[0] = 0
    return keep[labels]


def configure_profile(profile):
    size = {'detail': 256, 'fast': 160, 'turbo': 128}[profile]
    for key, value in BASE_SETTINGS.items():
        setattr(core, key, value)
    ratio = size / 256.0
    core.PROCESS_SIZE = size
    core.BLACKHAT_KERNELS = [max(3, round(x * ratio) | 1) for x in BASE_SETTINGS['BLACKHAT_KERNELS']]
    core.FRANGI_SIGMAS = [max(0.8, x * ratio) for x in BASE_SETTINGS['FRANGI_SIGMAS']]
    for key in ('MIN_SEGMENT_LENGTH', 'LOCAL_RADIUS', 'ARM_ERODE_PX',
                'MIN_ROI_EDGE', 'MIN_ARM_EDGE', 'MIN_BAD_NODE_CLEARANCE'):
        setattr(core, key, max(2, round(BASE_SETTINGS[key] * ratio)))
    core.MIN_MASK_AREA = max(3, round(BASE_SETTINGS['MIN_MASK_AREA'] * ratio * ratio))
    if size < 256:
        core.MAX_SEGMENTS_EVAL = 4
        core.TOP_POINTS_PER_SEGMENT = 2
    core.remove_small_components = remove_small_components_lut


def open_lock(path):
    # Do not use O_CREAT on another user's existing /tmp file (protected_regular).
    try:
        return open(path, 'x+')
    except FileExistsError:
        return open(path, 'r')


def log(event, **fields):
    print(json.dumps(dict(event=event, **fields), ensure_ascii=False), flush=True)


def save_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


class Camera:
    """Continuously drain V4L2, process only the latest completed frame."""
    def __init__(self, device, width=640, height=480, fps=5):
        self.device, self.width, self.height, self.fps = device, width, height, fps
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.latest = None
        self.error = None
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        cap = None
        try:
            cap = cv2.VideoCapture(self.device, cv2.CAP_V4L2)
            if not cap.isOpened():
                raise RuntimeError('Cannot open USB camera: ' + self.device)
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_FPS, self.fps)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            log('CAMERA_OPEN', device=self.device, width=cap.get(cv2.CAP_PROP_FRAME_WIDTH),
                height=cap.get(cv2.CAP_PROP_FRAME_HEIGHT), fps=cap.get(cv2.CAP_PROP_FPS))
            sequence = 0
            last_decode = 0.0
            while not self.stop.is_set():
                if not cap.grab():
                    raise RuntimeError('USB camera stopped delivering frames')
                now = time.monotonic()
                # If the camera ignores the requested FPS, drain without decoding every JPEG.
                if now - last_decode < 0.9 / self.fps:
                    continue
                ok, frame = cap.retrieve()
                if not ok or frame is None or not frame.size:
                    raise RuntimeError('USB camera stopped returning images')
                last_decode = now
                sequence += 1
                with self.lock:
                    self.latest = sequence, time.monotonic(), frame
        except Exception as exc:
            self.error = str(exc)
        finally:
            if cap is not None:
                cap.release()

    def get(self):
        if self.error:
            raise RuntimeError(self.error)
        with self.lock:
            return self.latest

    def close(self):
        self.stop.set()
        self.thread.join(timeout=2)


class Processor:
    def __init__(self, profile='turbo'):
        configure_profile(profile)
        self.profile = profile
        core.ACCEL_BACKEND = 'cpu'
        core.IN_NOTEBOOK = False
        cv2.setNumThreads(2)
        core.UI_WIDTH, core.UI_HEIGHT = 1024, 600
        core.REAL_PANEL_W, core.GUIDE_PANEL_W = 512, 512
        self.tracker = core.TargetTrackerV3()
        self.previous_shape = None

    def process(self, frame, fps=0.0):
        height, width = frame.shape[:2]
        if self.previous_shape != frame.shape:
            self.tracker.reset()
            self.previous_shape = frame.shape
        core.WIDTH, core.HEIGHT = width, height
        core.GUIDE_CENTER_U, core.GUIDE_CENTER_V = width // 2, height // 2
        roi, box = core.get_roi(frame)
        debug = core.segment_fast(roi)
        candidates, decision_ms = core.collect_candidates_fast3(debug, box, frame.shape)
        track_start = time.perf_counter()
        target = self.tracker.update(candidates)
        timings = dict(pre_ms=debug['pre_ms'], seg_ms=debug['seg_ms'],
                       decision_ms=decision_ms, track_ms=(time.perf_counter()-track_start)*1000)
        ui = core.render_ui_v3(debug, box, candidates, target,
                               self.tracker.telemetry(), timings, fps)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mean, deviation = float(gray.mean()), float(gray.std())
        ui[550:] = 10
        label(ui, 'PYNQ | Fast v3 CPU %d | USB %dx%d | %.2f FPS | seg %.0f ms' %
              (core.PROCESS_SIZE, width, height, fps, debug['seg_ms']), (12, 573), 0.52)
        label(ui, '2D preview only | image center NOT calibrated | no motor commands',
              (12, 594), 0.46, (0, 200, 255))
        if mean < 12 or deviation < 3:
            cv2.rectangle(ui, (0, 506), (1023, 548), (20, 20, 95), -1)
            label(ui, 'LOW IMAGE CONTRAST - check infrared illumination / lens',
                  (12, 533), 0.57, (240, 240, 255))
        info = dict(frame_width=width, frame_height=height, roi_box=list(box),
                    gray_mean=mean, gray_std=deviation, backend=debug['backend'],
                    tracker=self.tracker.state, candidate_count=len(candidates),
                    target_uv=None if target is None else [int(target['u']), int(target['v'])],
                    timings_ms={key: float(value) for key, value in timings.items()},
                    mask_pixels=int(np.count_nonzero(debug['mask'])),
                    profile=self.profile, process_size=core.PROCESS_SIZE)
        info['tracking_score'] = float(self.tracker.telemetry()['match_score'])
        return ui, info


def label(frame, message, position, scale=0.6, color=(220, 220, 220)):
    cv2.putText(frame, message, position, cv2.FONT_HERSHEY_SIMPLEX, scale,
                color, 1, cv2.LINE_AA)


def error_frame(message):
    frame = np.zeros((600, 1024, 3), np.uint8)
    label(frame, 'CAMERA / DISPLAY STOPPED', (40, 220), 1.0, (80, 80, 255))
    label(frame, str(message)[:95], (40, 280), 0.55)
    label(frame, 'No live target. Check the Jupyter log.', (40, 330), 0.7)
    return frame


class Hdmi:
    def __init__(self, overlay=None, backend_dir=None):
        import fcntl
        self.output = None
        self.lock = open_lock(LOCK_PATH)
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            import pynq
            import pynq.lib.video
            import pynq.lib.video.dvi as dvi
            from pynq.lib.video import VideoMode
            backend = Path(backend_dir or ROOT / 'native_waveshare') / ('_video_waveshare' + sysconfig.get_config_var('EXT_SUFFIX'))
            if not backend.is_file():
                raise RuntimeError('Missing private Waveshare video backend')
            spec = importlib.util.spec_from_file_location('_video_waveshare', backend)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            pynq.lib._video = module
            sys.modules['pynq.lib._video'] = module
            dvi._outputmodes[(1024, 600)] = 5
            if overlay is None:
                raise RuntimeError('Integration display requires the shared verified robot_base overlay')
            from pynq_robot.overlay import assert_overlay_current
            assert_overlay_current(overlay)
            self.overlay = overlay
            self.output = overlay.video.hdmi_out
            self.output.configure(VideoMode(1024, 600, 24, 60))
            mode = self.output.frontend.mode
            if (mode.width, mode.height) != (1024, 600):
                raise RuntimeError('HDMI dimensions do not match frame buffers')
            self.output.start()
            log('HDMI_STARTED', width=1024, height=600, pixel_clock_mhz=49)
        except BaseException:
            self.close()
            raise

    def write(self, image):
        if image.shape != (600, 1024, 3) or image.dtype != np.uint8:
            raise ValueError('Expected 1024x600 uint8 BGR image')
        frame = self.output.newframe()
        try:
            frame[:] = image
        except BaseException:
            frame.freebuffer()
            raise
        self.output.writeframe(frame)

    def close(self):
        try:
            if self.output is not None:
                from pynq_robot.overlay import overlay_is_current
                if overlay_is_current(self.overlay):
                    self.output.close()
                self.output = None
        finally:
            self.lock.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--display', action='store_true')
    mode.add_argument('--check', action='store_true')
    parser.add_argument('--device', default='/dev/video0')
    parser.add_argument('--width', type=int, default=640)
    parser.add_argument('--height', type=int, default=480)
    parser.add_argument('--fps', type=int, default=5)
    parser.add_argument('--profile', choices=['detail', 'fast', 'turbo'], default='turbo')
    parser.add_argument('--seconds', type=int, default=300)
    parser.add_argument('--frames', type=int, default=12, help='Frames for --check')
    args = parser.parse_args()
    if os.geteuid() != 0:
        parser.error('Run with sudo, or use the original root Jupyter kernel (camera/HDMI access)')
    if not 1 <= args.seconds <= 3600 or not 1 <= args.frames <= 1000:
        parser.error('seconds: 1..3600; frames: 1..1000')
    if not 64 <= args.width <= 1920 or not 64 <= args.height <= 1080 or not 1 <= args.fps <= 60:
        parser.error('Invalid camera size or frame rate')
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    # Shared across check/display instances; prevents duplicate camera consumers.
    import fcntl
    with open_lock('/tmp/pynq_fast_v3_camera.lock') as camera_lock:
        fcntl.flock(camera_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args, stop)


def run(args, stop):
    processor = Processor(args.profile)
    camera = Camera(args.device, args.width, args.height, args.fps)
    hdmi = None
    started = time.monotonic()
    count, sequence, last_save = 0, -1, 0.0
    frame_times = deque(maxlen=15)
    recent_fps = 0.0
    info = dict(state='starting', device=args.device, frames=0)
    save_json(ROOT / 'vision_status.json', info)
    camera.thread.start()
    try:
        while not stop.is_set() and time.monotonic() - started < args.seconds:
            item = camera.get()
            if item is None:
                if time.monotonic() - started > 20:
                    raise RuntimeError('No camera frame within 20 seconds')
                time.sleep(0.02)
                continue
            current, captured, frame = item
            if time.monotonic() - captured > 5:
                raise RuntimeError('Camera frame stale for more than 5 seconds')
            if current == sequence:
                time.sleep(0.005)
                continue
            sequence = current
            ui, info = processor.process(frame, recent_fps)
            if time.monotonic() - captured > 5:
                raise RuntimeError('Processed image is more than 5 seconds old')
            count += 1
            if args.display:
                if hdmi is None:
                    hdmi = Hdmi()
                hdmi.write(ui)
            now = time.monotonic()
            frame_times.append(now)
            if len(frame_times) > 1:
                recent_fps = (len(frame_times)-1) / (frame_times[-1]-frame_times[0])
            info.update(state='running', frames=count, device=args.device, fps=recent_fps,
                        average_fps_including_startup=count/(now-started),
                        source='live_usb_camera', updated_unix=time.time(), hdmi=args.display,
                        elapsed_seconds=now-started)
            if now-last_save > 5 or (not args.display and count >= args.frames):
                save_json(ROOT / 'vision_status.json', info)
                cv2.imwrite(str(ROOT / 'vision_preview.jpg'), ui, [cv2.IMWRITE_JPEG_QUALITY, 75])
                cv2.imwrite(str(ROOT / 'vision_raw.jpg'), frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                log('VISION_FRAME', **info)
                last_save = now
            if not args.display and count >= args.frames:
                break
        if not stop.is_set() and (count == 0 or (not args.display and count < args.frames)):
            raise RuntimeError('Insufficient camera frames before timeout')
        info['state'] = 'stopped' if args.display or stop.is_set() else 'check_passed'
        if info['state'] == 'stopped':
            info['target_uv'] = None
    except Exception as exc:
        info.update(state='error', error=str(exc), target_uv=None, tracker='INVALID')
        blank = error_frame(exc)
        cv2.imwrite(str(ROOT / 'vision_preview.jpg'), blank)
        if hdmi is not None:
            try:
                hdmi.write(blank)
            except Exception:
                pass
        raise
    finally:
        camera.close()
        try:
            if hdmi is not None:
                hdmi.close()
        finally:
            info.update(updated_unix=time.time(), frames=count)
            save_json(ROOT / 'vision_status.json', info)
            log('VISION_FINISHED', **info)


if __name__ == '__main__':
    main()
