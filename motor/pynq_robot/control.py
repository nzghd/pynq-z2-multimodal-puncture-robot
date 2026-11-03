"""Single-owner state machine; all physical scales must come from calibration.

Coordinates: fixed camera, lateral needle projection at the calibrated angle.
Insertion stroke is an operator-measured phantom travel, never image/ToF depth.
"""
import copy
import math
import time
import uuid
from dataclasses import dataclass


class Rejected(RuntimeError):
    pass


def number(value, label, low=None, high=None):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise Rejected(label + ': missing or non-finite calibration')
    if low is not None and value < low or high is not None and value > high:
        raise Rejected(label + ': outside allowed range')
    return value


def integer(value, label, low, high):
    number(value, label, low, high)
    if type(value) is not int:
        raise Rejected(label + ': integer required')
    return value


def validate_config(c):
    if c.get('purpose') != 'phantom_demonstration':
        raise Rejected('This implementation supports phantom demonstrations only')
    if c.get('camera_mount') != 'fixed_to_fixture':
        raise Rejected('Calibration model requires a camera fixed to the fixture')
    if c.get('calibration', {}).get('measured') is not True:
        raise Rejected('Measured mechanical/optical calibration is required')
    for axis in ('lateral', 'needle'):
        a = c[axis]
        number(a['steps_per_mm'], axis + '.steps_per_mm', 0.0001)
        integer(a['direction_sign'], axis + '.direction_sign', -1, 1)
        if a['direction_sign'] == 0:
            raise Rejected('Direction sign cannot be zero')
        lo, hi = a['travel_mm']
        number(lo, axis + '.min'); number(hi, axis + '.max')
        if not lo <= 0 < hi:
            raise Rejected('The declared reference pose must be inside the travel')
    if c['needle']['travel_mm'][0] != 0:
        raise Rejected('Needle origin must be the physically retracted reference')
    s = c['servo']
    integer(s['min_raw'], 'servo.min', 0, 4095)
    integer(s['max_raw'], 'servo.max', s['min_raw'] + 1, 4095)
    integer(s['target_raw'], 'servo.target', s['min_raw'], s['max_raw'])
    integer(s['max_step_raw'], 'servo.step', 1, 128)
    integer(s['duration_ms'], 'servo.duration', 1000, 10000)
    integer(s['tolerance_raw'], 'servo.tolerance', 0, 64)
    v = c['vision']
    for key in ('reference_uv_at_lateral_zero', 'lateral_projection_px_per_mm'):
        if len(v[key]) != 2:
            raise Rejected(key + ': two values required')
        for val in v[key]:
            number(val, key)
    if sum(x*x for x in v['lateral_projection_px_per_mm']) < 1e-8:
        raise Rejected('Lateral image displacement cannot be zero')
    if v['calibrated_servo_raw'] != s['target_raw']:
        raise Rejected('Camera/needle calibration is for a different servo angle')
    if len(v['frame_size']) != 2:
        raise Rejected('frame_size must be [width, height]')
    for x in v['frame_size']:
        integer(x, 'frame dimension', 1, 8192)
    for k in ('max_age_s', 'align_tolerance_px', 'orthogonal_tolerance_px',
              'target_shift_limit_px', 'settle_s'):
        number(v[k], k, 0.001, 60)
    number(v['min_tracking_score'], 'tracking score', 0, 1)
    integer(v['stable_frames'], 'stable_frames', 2, 100)
    d = c['distance']
    number(d['min_mm'], 'distance.min', 1)
    number(d['max_mm'], 'distance.max', d['min_mm'] + 0.001)
    number(d['max_age_s'], 'distance age', 0.01, 10)
    number(d['max_drift_mm'], 'distance drift', 0.01)
    m = c['motion']
    number(m['hz'], 'step frequency', 1, 50)
    integer(m['chunk_pulses'], 'chunk_pulses', 1, 20)
    number(m['alignment_timeout_s'], 'alignment timeout', 1, 600)
    number(m['phantom_stroke_mm'], 'phantom stroke', 0.001, c['needle']['travel_mm'][1])
    # Reject a requested stroke smaller than half one physical command pulse.
    if round(m['phantom_stroke_mm'] * c['needle']['steps_per_mm']) < 1:
        raise Rejected('Phantom stroke is below the calibrated step resolution')


@dataclass(frozen=True)
class VisionSample:
    sequence: int
    captured: float  # monotonic, time of camera retrieval, before processing
    uv: object
    tracker: str
    score: float  # heuristic tracker match score, NOT a vessel probability
    frame_size: tuple
    contrast_ok: bool = True


@dataclass(frozen=True)
class RangeSample:
    sampled: float
    mm: float
    raw_status: int

    @property
    def valid(self):
        # ST ULD: RESULT__RANGE_STATUS raw 9 maps to API RangeStatus 0.
        return self.raw_status == 9 and math.isfinite(self.mm) and self.mm > 0


class Controller:
    def __init__(self, driver, config, clock=time.monotonic, log=None):
        self.driver, self.c, self.clock = driver, copy.deepcopy(config), clock
        self.log = log or (lambda event, **data: None)
        self.state = 'IDLE'
        self.reason = 'Declare the physically checked retracted reference pose'
        self.origin_valid = False
        self.counts = {'lateral': 0, 'needle': 0}  # command counts, not encoders
        self.vision = self.distance = None
        self.refresh = lambda: None  # runtime provides newest camera + range
        self.token = None
        self.last_sequence = -1
        self.accept_after = -math.inf
        self.stable = 0
        self.anchor = None
        self.start_time = None
        self.range_anchor = None
        self._stop_requested = False
        self.plan = None

    def _event(self, event, **data):
        self.log(event, monotonic=self.clock(), state=self.state, **data)

    def status(self):
        return {'state': self.state, 'reason': self.reason,
                'origin_valid': self.origin_valid, 'command_pulses': dict(self.counts),
                'confirmation_token': self.token, 'plan': self.plan}

    def observe(self, vision=None, distance=None):
        if vision is not None:
            self.vision = vision
        if distance is not None:
            self.distance = distance

    def request_stop(self):
        # Safe to call from UI thread. It must not wait behind the motion lock.
        self._stop_requested = True
        self.driver.stop()

    def fault(self, reason):
        self.driver.stop()
        self.state, self.reason = 'FAULT', str(reason)
        self.token = None
        self.origin_valid = False
        self._event('fault', reason=str(reason), counts=dict(self.counts))

    def declare_origin(self):
        if self.state not in ('IDLE', 'FAULT', 'COMPLETE'):
            raise Rejected('Reference declaration is unavailable during an active cycle')
        validate_config(self.c)
        self.driver.stop()
        if not self.driver.interlocks_ok():
            raise Rejected('Emergency-stop/limit circuit is not healthy')
        p = self.driver.read_servo()
        if not self.c['servo']['min_raw'] <= p <= self.c['servo']['max_raw']:
            raise Rejected('Servo is outside the measured mechanical window')
        self.counts = {'lateral': 0, 'needle': 0}
        self.origin_valid = True
        self._stop_requested = False
        self.token = None
        self.state, self.reason = 'READY', 'Reference declared; this is NOT automatic homing'
        self._event('reference_declared', servo_raw=p)

    def _distance(self):
        d = self.distance
        if d is None or not d.valid:
            raise Rejected('Range result missing or invalid (only raw status 9 accepted)')
        number(d.sampled, 'range timestamp')
        if not 0 <= self.clock()-d.sampled <= self.c['distance']['max_age_s']:
            raise Rejected('Range result stale or from a different clock')
        if not self.c['distance']['min_mm'] <= d.mm <= self.c['distance']['max_mm']:
            raise Rejected('Surface distance outside calibrated plane band')
        if self.range_anchor is not None and abs(d.mm-self.range_anchor) > self.c['distance']['max_drift_mm']:
            raise Rejected('Surface moved relative to the confirmed pose')
        return d

    def _vision(self):
        v = self.vision
        if v is None or v.tracker != 'TRACKING' or v.uv is None or not v.contrast_ok:
            raise Rejected('No current matched target; HOLD is not a valid target')
        number(v.captured, 'capture timestamp')
        if not 0 <= self.clock()-v.captured <= self.c['vision']['max_age_s']:
            raise Rejected('Camera observation stale or from a different clock')
        number(v.score, 'tracking score', self.c['vision']['min_tracking_score'], 1)
        if tuple(v.frame_size) != tuple(self.c['vision']['frame_size']):
            raise Rejected('Camera resolution differs from calibration')
        if len(v.uv) != 2:
            raise Rejected('Invalid target coordinate')
        for val, limit in zip(v.uv, v.frame_size):
            number(val, 'target coordinate', 0, limit-1)
        return v

    def guard(self, require_vision=True):
        self.refresh()
        if self._stop_requested:
            raise Rejected('Operator STOP')
        if not self.origin_valid or not self.driver.interlocks_ok():
            raise Rejected('Reference invalid or hardware interlock open')
        self._distance()
        if require_vision:
            v = self._vision()
            if self.state in ('WAIT_CONFIRM', 'ADVANCING', 'AT_DEPTH') and self.anchor is not None:
                if math.dist(v.uv, self.anchor) > self.c['vision']['target_shift_limit_px']:
                    raise Rejected('Target moved after alignment/confirmation')
        self.driver.heartbeat()

    def _project(self):
        v = self._vision()
        ref = self.c['vision']['reference_uv_at_lateral_zero']
        k = self.c['vision']['lateral_projection_px_per_mm']
        e = [v.uv[i]-ref[i] for i in range(2)]
        norm = k[0]*k[0]+k[1]*k[1]
        desired_mm = (e[0]*k[0]+e[1]*k[1])/norm
        residual = math.hypot(e[0]-desired_mm*k[0], e[1]-desired_mm*k[1])
        if residual > self.c['vision']['orthogonal_tolerance_px']:
            raise Rejected('Target outside lateral reachable line; manually reposition phantom')
        desired_count = round(desired_mm * self.c['lateral']['steps_per_mm'])
        projected = [ref[i] + k[i]*self.counts['lateral']/self.c['lateral']['steps_per_mm'] for i in range(2)]
        pixel_error = math.dist(projected, v.uv)
        return desired_count, residual, pixel_error

    def start_alignment(self):
        if self.state not in ('READY', 'COMPLETE') or not self.origin_valid:
            raise Rejected('Declare the checked reference pose first')
        if self.counts['needle'] != 0:
            raise Rejected('Retract the needle before lateral/angle motion')
        self.refresh()
        self.range_anchor = None
        self.guard(require_vision=False)
        self.driver.arm()
        self.state, self.reason = 'SETTING_ANGLE', 'Set calibrated angle, then observe a fresh frame'
        self.token = None
        self.stable = 0
        self.anchor = None
        self.start_time = self.clock()
        self.last_sequence = -1
        self._event('cycle_started')

    def _move(self, axis, requested_count, require_vision=True):
        if axis == 'lateral' and self.counts['needle'] != 0:
            raise Rejected('Lateral motion prohibited while needle is advanced')
        a = self.c[axis]
        lo, hi = a['travel_mm']
        # Check full requested target BEFORE clamping its next chunk.
        target_mm = requested_count / a['steps_per_mm']
        if not lo <= target_mm <= hi:
            raise Rejected(axis + ': requested target exceeds measured travel')
        delta = requested_count-self.counts[axis]
        chunk = max(-self.c['motion']['chunk_pulses'], min(self.c['motion']['chunk_pulses'], delta))
        if chunk == 0:
            return
        self.guard(require_vision)
        start = self.counts[axis]
        def checked():
            self.guard(require_vision)
        # Hardware performs per-pulse checks. If interrupted, counts are uncertain;
        # the caller locks FAULT and invalidates the whole reference.
        self.driver.move(axis, chunk*a['direction_sign'], self.c['motion']['hz'], checked)
        self.counts[axis] += chunk
        self._event('motion_chunk', axis=axis, start=start, requested=requested_count,
                    issued=chunk, command_count=self.counts[axis], frame=self.vision.sequence if self.vision else None)
        self.accept_after = self.clock() + self.c['vision']['settle_s']
        self.stable = 0

    def confirm(self, token):
        if self.state != 'WAIT_CONFIRM' or token is None or token != self.token:
            raise Rejected('Confirmation expired; align and review the current plan')
        try:
            self.guard()
            _, _, err = self._project()
            if err > self.c['vision']['align_tolerance_px']:
                raise Rejected('Alignment changed before confirmation')
        except Exception as exc:
            self.fault(exc)
            raise
        self.token = None  # one-shot, never retry an insertion on double click
        self.state, self.reason = 'ADVANCING', 'Executing confirmed phantom stroke'
        self._event('phantom_stroke_confirmed', plan=self.plan)

    def retract(self):
        if self.state != 'AT_DEPTH':
            raise Rejected('Controlled return is available at the completed phantom stroke')
        self.guard(require_vision=False)
        self.state, self.reason = 'RETRACTING', 'Return along the insertion axis only'
        self._event('return_requested')

    def tick(self):
        if self._stop_requested and self.state != 'FAULT':
            self.fault('Operator STOP; physically inspect pose before redeclaring origin')
        if self.state in ('IDLE', 'READY', 'COMPLETE', 'FAULT'):
            return
        try:
            if self.state == 'SETTING_ANGLE':
                self.guard(require_vision=False)
                s = self.c['servo']
                p = self.driver.read_servo()
                if not s['min_raw'] <= p <= s['max_raw']:
                    raise Rejected('Servo feedback outside measured mechanical window')
                if abs(p-s['target_raw']) > s['tolerance_raw']:
                    target = p + max(-s['max_step_raw'], min(s['max_step_raw'], s['target_raw']-p))
                    actual = self.driver.servo_to(target, s['duration_ms'], lambda: self.guard(False))
                    if abs(actual-target) > s['tolerance_raw']:
                        raise Rejected('Servo did not reach requested angle; no automatic retry')
                    self._event('servo_step', start=p, target=target, actual=actual)
                    self.accept_after = self.clock()+self.c['vision']['settle_s']
                    return
                self.state = 'ALIGNING'
                self.reason = 'Waiting for a fresh reachable target'
                self.accept_after = self.clock()+self.c['vision']['settle_s']
            elif self.state == 'ALIGNING':
                self.guard(require_vision=False)
                if self.clock()-self.start_time > self.c['motion']['alignment_timeout_s']:
                    raise Rejected('Alignment timed out')
                try:
                    v = self._vision()
                except Rejected as exc:
                    self.reason = str(exc)
                    self.stable = 0
                    return  # no target => no lateral movement
                if v.sequence <= self.last_sequence or v.captured < self.accept_after:
                    return
                self.last_sequence = v.sequence
                desired, residual, err = self._project()
                if self.anchor is None or math.dist(v.uv, self.anchor) > self.c['vision']['target_shift_limit_px']:
                    self.stable = 0
                self.anchor = tuple(v.uv)
                if err > self.c['vision']['align_tolerance_px']:
                    if desired == self.counts['lateral']:
                        raise Rejected('Pixel tolerance is smaller than calibrated step resolution')
                    self._move('lateral', desired)
                    return
                self.stable += 1
                self.reason = 'Stable target frames %d/%d' % (self.stable, self.c['vision']['stable_frames'])
                if self.stable >= self.c['vision']['stable_frames']:
                    self.state, self.reason = 'WAIT_CONFIRM', 'Review phantom travel, then confirm once'
                    self.range_anchor = self._distance().mm
                    self.token = uuid.uuid4().hex
                    pulses = round(self.c['motion']['phantom_stroke_mm']*self.c['needle']['steps_per_mm'])
                    self.plan = {'target_uv': list(self.anchor), 'needle_pulses': pulses,
                                 'phantom_travel_mm': pulses/self.c['needle']['steps_per_mm'],
                                 'servo_raw': self.c['servo']['target_raw'],
                                 'surface_distance_mm': self.range_anchor,
                                 'depth_source': 'operator_measured_phantom_travel'}
                    self._event('awaiting_confirmation', plan=self.plan)
            elif self.state == 'WAIT_CONFIRM':
                self.guard()
                if self._project()[2] > self.c['vision']['align_tolerance_px']:
                    raise Rejected('Alignment moved; confirmation cancelled')
            elif self.state == 'ADVANCING':
                self.guard()
                goal = self.plan['needle_pulses']
                self._move('needle', goal)
                if self.counts['needle'] == goal:
                    self.state, self.reason = 'AT_DEPTH', 'Phantom stroke complete; request controlled return'
            elif self.state == 'AT_DEPTH':
                self.guard()
            elif self.state == 'RETRACTING':
                self.guard(require_vision=False)
                self._move('needle', 0, require_vision=False)
                if self.counts['needle'] == 0:
                    self.driver.stop()
                    self.state, self.reason = 'COMPLETE', 'Returned by command count; inspect actual mechanism'
                    self._event('cycle_complete', counts=dict(self.counts))
        except Exception as exc:
            self.fault(exc)
