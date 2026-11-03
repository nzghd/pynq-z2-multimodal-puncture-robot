"""Explicitly synthetic plant. Its scales must never be used as calibration."""
import copy
from .control import Rejected, VisionSample, RangeSample

DEMO_CONFIG = {
    'purpose': 'phantom_demonstration', 'camera_mount': 'fixed_to_fixture',
    'calibration': {'measured': True, 'record': 'SYNTHETIC SIMULATION ONLY'},
    'lateral': {'steps_per_mm': 20.0, 'direction_sign': 1, 'travel_mm': [-5.0, 5.0]},
    'needle': {'steps_per_mm': 20.0, 'direction_sign': 1, 'travel_mm': [0.0, 2.0]},
    'servo': {'min_raw': 2000, 'max_raw': 2100, 'target_raw': 2050,
              'max_step_raw': 16, 'duration_ms': 1000, 'tolerance_raw': 2},
    'vision': {'reference_uv_at_lateral_zero': [320.0, 240.0],
               'lateral_projection_px_per_mm': [10.0, 0.0],
               'calibrated_servo_raw': 2050, 'frame_size': [640, 480],
               'max_age_s': 1.5, 'min_tracking_score': 0.75, 'stable_frames': 3,
               'align_tolerance_px': 2.0, 'orthogonal_tolerance_px': 2.0,
               'target_shift_limit_px': 3.0, 'settle_s': 0.2},
    'distance': {'min_mm': 190.0, 'max_mm': 210.0, 'max_age_s': 1.0, 'max_drift_mm': 3.0},
    'motion': {'hz': 25.0, 'chunk_pulses': 5, 'alignment_timeout_s': 60.0,
               'phantom_stroke_mm': 1.0}
}


class FakeClock:
    def __init__(self): self.t = 100.0
    def __call__(self): return self.t
    def advance(self, seconds): self.t += seconds


class SimDriver:
    def __init__(self):
        self.enabled, self.healthy, self.cancelled = False, True, False
        self.p = 2050
        self.moves = []
        self.servo_commands = []
        self.counts = {'lateral': 0, 'needle': 0}
        self.on_pulse = lambda: None
    def interlocks_ok(self): return self.healthy
    def read_servo(self): return self.p
    def stop(self): self.enabled = False; self.cancelled = True
    def arm(self):
        if not self.healthy: raise Rejected('simulated open interlock')
        self.enabled = True; self.cancelled = False
    def heartbeat(self):
        if self.enabled and self.cancelled: raise Rejected('simulated stop')
    def move(self, axis, pulses, hz, guard):
        for _ in range(abs(pulses)):
            guard()
            if not self.enabled or self.cancelled: raise Rejected('simulated stop')
            self.counts[axis] += 1 if pulses > 0 else -1
            self.on_pulse()
        self.moves.append((axis, pulses))
    def servo_to(self, raw, duration_ms, guard):
        guard()
        if not self.enabled: raise Rejected('simulated disarm')
        self.servo_commands.append(raw)
        self.p = raw
        return raw
    def close(self): self.stop()


def config(): return copy.deepcopy(DEMO_CONFIG)


def samples(now, sequence, uv=(340.0, 240.0), tracker='TRACKING', raw=9):
    return (VisionSample(sequence, now, uv, tracker, 0.95, (640, 480)),
            RangeSample(now, 200.0, raw))
