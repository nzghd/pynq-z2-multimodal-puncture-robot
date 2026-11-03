"""Three-axis bench controller. No motion occurs on import or construction.

X/Y positions are counts of commanded pulse edges relative to this session's
operator-established start, not measured mechanical positions. No EEPROM,
factory-reset, velocity-mode, or torque-control commands are used.
"""
import math
import threading
import time


class PanelFault(RuntimeError):
    pass


class MotionCancelled(Exception):
    pass


class PulseBank:
    def __init__(self, mmio):
        self.mmio = mmio
        self.value = 0
        self.lock = threading.RLock()
        self.mmio.write(0, 0)
        self.mmio.write(4, 0)

    def bit(self, index, value):
        with self.lock:
            mask = 1 << index
            self.value = (self.value & ~mask) | (mask if value else 0)
            self.mmio.write(0, self.value)


class MotorPanelController:
    AXES = ('servo', 'x', 'y')

    def __init__(self, servo, bank, servo_zero=2050, pulse_step=300,
                 hz=25, step_window=1000, sleep=time.sleep,
                 monotonic=time.monotonic, servo_segment=64,
                 servo_margin=8, feedback_tolerance=8, servo_duration_ms=2000):
        self.servo = servo
        self.bank = bank
        self.servo_zero = int(servo_zero)
        self.units_per_degree = 1024.0 / 90.0
        self.angle_limit = 20.0
        self.angle_step = 5.0
        self.cw_sign = None
        self.pulse_step = int(pulse_step)
        self.hz = float(hz)
        self.step_window = int(step_window)
        if not 1 <= self.pulse_step <= 1000 or not 1 <= self.hz <= 50:
            raise ValueError('点动参数超限')
        self.servo_segment = int(servo_segment)
        self.servo_margin = int(servo_margin)
        self.feedback_tolerance = int(feedback_tolerance)
        self.servo_duration_ms = int(servo_duration_ms)
        self.servo_warning_raw = 24  # UI warning band, not an accuracy specification
        self.last_servo_warning = ''
        self.sleep = sleep
        self.now = monotonic
        self.lock = threading.RLock()
        self.stop_events = {a: threading.Event() for a in self.AXES}
        self.threads = {}
        self.busy = {a: False for a in self.AXES}
        self.faults = {a: '' for a in self.AXES}
        self.steps = {'x': 0, 'y': 0}
        self.step_known = {'x': True, 'y': True}
        self.dir_invert = {'x': False, 'y': False}
        self.servo_actual = None
        self.servo_target = None
        self.hw_limits = None
        self.window = None
        self.connected = False
        self.closed = False
        self.resetting = False
        self.reset_abort = threading.Event()
        self.reset_thread = None
        self.callback = lambda kind, data: None

    def emit(self, kind, **data):
        self.callback(kind, data)

    def snapshot(self):
        with self.lock:
            angle = None
            if self.servo_actual is not None and self.cw_sign:
                angle = (self.servo_actual-self.servo_zero) / self.units_per_degree * self.cw_sign
            return dict(connected=self.connected, busy=dict(self.busy),
                        faults=dict(self.faults), steps=dict(self.steps),
                        step_known=dict(self.step_known), servo_actual=self.servo_actual,
                        servo_target=self.servo_target, angle=angle,
                        cw_sign=self.cw_sign, resetting=self.resetting,
                        servo_zero=self.servo_zero, window=self.window,
                        pulse_step=self.pulse_step, hz=self.hz,
                        servo_warning=self.last_servo_warning)

    def initialize(self):
        """Read-only servo checks; X/Y session zero was established by operator."""
        old = self.servo.software_limits
        self.servo.software_limits = None
        try:
            state = self.servo.snapshot()
            if state['mode'] != 1:
                raise PanelFault('舵机不是位置模式；未修改模式')
            lo, hi = state['limits_raw']
            cap = math.floor(self.angle_limit*self.units_per_degree)-self.servo_margin
            if not lo <= self.servo_zero <= hi or cap <= 0:
                raise PanelFault('零位或角度参数无效')
            window = (max(lo, self.servo_zero-cap), min(hi, self.servo_zero+cap))
            # Respect the operator's existing mechanical/bench window. Never
            # silently expand it merely because the GUI permits up to 20 degrees.
            if old is not None:
                window = (max(window[0], old[0]), min(window[1], old[1]))
            if not window[0] <= self.servo_zero <= window[1]:
                raise PanelFault('现有软件窗口不包含零位2050，请先检查窗口')
            p = state['position_raw']
            if not window[0] <= p <= window[1]:
                raise PanelFault('舵机偏离本次±20°窗口，请先用原程序空载归零')
            self.hw_limits = (lo, hi)
            self.window = window
            self.servo.software_limits = window
            with self.lock:
                self.servo_actual = p
                self.servo_target = p
                self.connected = True
            self.emit('status', text='初始化完成；X/Y当前位置已记录为本次起点，无运动')
            return state
        except BaseException:
            self.servo.software_limits = old
            raise

    def set_direction(self, sign):
        if sign not in (-1, 1):
            raise ValueError('请选择顺时针对应的原始值方向')
        with self.lock:
            if any(self.busy.values()) or self.resetting:
                raise PanelFault('运动期间不能修改方向')
            self.cw_sign = sign
        self.emit('changed')

    def settings(self, pulses, hz):
        if type(pulses) is not int or not 1 <= pulses <= 1000:
            raise ValueError('每次脉冲数范围1..1000')
        if not math.isfinite(hz) or not 1 <= hz <= 50:
            raise ValueError('频率范围1..50Hz')
        with self.lock:
            if any(self.busy.values()) or self.resetting:
                raise PanelFault('请先停止运动再修改参数')
            self.pulse_step, self.hz = pulses, float(hz)
        self.emit('changed')

    def _allowed(self, axis, in_reset=False):
        if self.closed or not self.connected:
            raise PanelFault('请先初始化')
        if self.resetting and not in_reset:
            raise PanelFault('复位中，请等待或点击STOP')
        if self.busy[axis]:
            raise PanelFault('该电机正在运动；不排队累加动作')
        if self.faults[axis]:
            raise PanelFault(self.faults[axis])
        if axis in self.steps and not self.step_known[axis]:
            raise PanelFault('该轴位置计数不确定，不能继续运动或复位')

    def _launch(self, axis, target, in_reset=False):
        with self.lock:
            self._allowed(axis, in_reset)
            self.stop_events[axis].clear()
            self.busy[axis] = True
            t = threading.Thread(target=self._worker, args=(axis, target), daemon=True)
            self.threads[axis] = t
            t.start()
        self.emit('changed')
        return t

    def jog(self, axis, direction):
        if axis not in self.AXES or direction not in (-1, 1):
            raise ValueError('电机或方向无效')
        with self.lock:
            self._allowed(axis)
            if axis == 'servo':
                if self.cw_sign is None:
                    raise PanelFault('先完成顺时针方向校准')
                delta = math.floor(self.angle_step*self.units_per_degree)*direction*self.cw_sign
                target = max(self.window[0], min(self.window[1], self.servo_target+delta))
                if target == self.servo_target:
                    raise PanelFault('已到±20°附近限位，不能继续向该方向运动')
            else:
                target = self.steps[axis]+direction*self.pulse_step
                if abs(target) > self.step_window:
                    raise PanelFault('超过本次临时累计脉冲窗口，请先返回')
            return self._launch(axis, target)

    def calibrate_positive(self):
        """Small +raw test within the same absolute angle window."""
        with self.lock:
            self._allowed('servo')
            target = self.servo_target + math.floor(self.units_per_degree)
            if not self.window[0] <= target <= self.window[1]:
                raise PanelFault('校准试转将超出窗口，请先复位')
            return self._launch('servo', target)

    def _worker(self, axis, target):
        text = '完成'
        try:
            if axis == 'servo':
                if self._servo_move(target) is False:
                    text = '本次点动结束，有偏差，未完全到位'
            else:
                self._step_move(axis, target)
        except MotionCancelled:
            text = '已请求停止' if axis == 'servo' else '已停止发送脉冲'
        except BaseException as exc:
            with self.lock:
                self.faults[axis] = str(exc)
                if axis != 'servo':
                    # Both step axes share one GPIO data register. Treat an
                    # unexpected I/O failure as a shared counter uncertainty.
                    for a in ('x', 'y'):
                        self.step_known[a] = False
                        self.stop_events[a].set()
                        self.faults[a] = 'GPIO异常，位置计数需人工重新确认：'+str(exc)
            text = '异常：'+str(exc)
            if self.resetting:
                self.reset_abort.set()
                for event in self.stop_events.values():
                    event.set()
        finally:
            with self.lock:
                self.busy[axis] = False
            self.emit('axis', axis=axis, text=text)

    def _step_move(self, axis, target):
        event = self.stop_events[axis]
        pulse, direct = (0, 1) if axis == 'x' else (2, 3)
        with self.lock:
            delta = target-self.steps[axis]
        if not delta:
            return
        direction = 1 if delta > 0 else -1
        self.bank.bit(direct, int((direction > 0) ^ self.dir_invert[axis]))
        if event.wait(0.01):
            raise MotionCancelled()
        try:
            for i in range(abs(delta)):
                if event.is_set():
                    raise MotionCancelled()
                # Count a successfully commanded rising edge, not real displacement.
                self.bank.bit(pulse, 1)
                with self.lock:
                    self.steps[axis] += direction
                self.sleep(0.005)  # finish minimum high pulse even if STOP arrives
                self.bank.bit(pulse, 0)
                if i % 10 == 0:
                    self.emit('changed')
                if event.wait(max(0.005, 1/self.hz-0.005)):
                    raise MotionCancelled()
        finally:
            self.bank.bit(pulse, 0)

    def _position(self):
        p = self.servo.read_position()
        if not self.hw_limits[0] <= p <= self.hw_limits[1]:
            raise PanelFault('舵机位置反馈异常')
        with self.lock:
            self.servo_actual = p
        return p

    def _send_target(self, target, duration=1000, hold=False):
        if not self.hw_limits[0] <= target <= self.hw_limits[1]:
            raise PanelFault('舵机目标超过内部范围')
        if not hold and not self.window[0] <= target <= self.window[1]:
            raise PanelFault('舵机目标超过20°窗口')
        params = bytes([0x2A])+int(target).to_bytes(2, 'big')+duration.to_bytes(2, 'big')
        # Existing, validated JOHO position protocol. No guessing a stop register.
        return self.servo._exchange(0x03, params, optional=True) is not None

    def _hold(self):
        p = self._position()
        self._send_target(p, hold=True)
        with self.lock:
            self.servo_target = p
        # This is best-effort retargeting, not a certified immediate stop.
        self.emit('status', text='舵机已尝试保持当前位置；实际停止效果需台架验证')

    def _servo_move(self, target):
        event = self.stop_events['servo']
        self.last_servo_warning = ''
        close_enough = True
        if not self.window[0] <= target <= self.window[1]:
            raise PanelFault('舵机目标超过20°窗口')
        if self.servo.read_mode() != 1:
            raise PanelFault('舵机位置模式改变，未继续运动')
        p = self._position()
        if not self.window[0] <= p <= self.window[1]:
            raise PanelFault('舵机已离开允许窗口，请人工检查')
        # Plan once using absolute targets; never auto-chase tracking error.
        sign = 1 if target > p else -1
        points = list(range(p+sign*self.servo_segment, target, sign*self.servo_segment))
        if target != p:
            points.append(target)
        for point in points:
            if event.is_set():
                self._hold()
                raise MotionCancelled()
            sent_at = self.now()
            self._send_target(point, duration=self.servo_duration_ms)
            if event.wait(max(0, self.servo_duration_ms/1000+0.3-(self.now()-sent_at))):
                self._hold()
                raise MotionCancelled()
            actual = self._position()
            if not self.window[0] <= actual <= self.window[1]:
                self._hold()
                raise PanelFault('舵机反馈超出试动窗口')
            if abs(actual-point) > self.feedback_tolerance:
                # Under load, a moderate residual is reported rather than
                # silently compensated. Require substantial correct-direction
                # motion; blocked/reversed/larger errors still latch a fault.
                requested = point-p
                progress = (actual-p)*(1 if requested>0 else -1)
                moderate = (not self.resetting and
                            abs(actual-point) <= self.servo_warning_raw and
                            progress >= max(1, abs(requested)*0.5))
                if moderate:
                    self.last_servo_warning = '未完全到位：目标={}，反馈={}，偏差={}；未自动补偿'.format(point,actual,actual-point)
                    # Do not overwrite a normal completed position command with
                    # a second hold command. Explicit STOP still uses _hold().
                    self.emit('status', text=self.last_servo_warning)
                    close_enough = False
                    break  # never chase or submit additional targets
                detail = '舵机跟踪偏差较大：目标={}，反馈={}，偏差={}，阈值={}；停止后续小段，不自动补偿'.format(
                    point, actual, actual-point, self.feedback_tolerance)
                try:
                    self._hold()
                except Exception as exc:
                    raise PanelFault(detail+'；尝试保持时异常：'+str(exc)) from exc
                raise PanelFault(detail)
            p = actual
            self.emit('changed')
        with self.lock:
            self.servo_target = self.servo_actual
        return close_enough

    def stop(self, axis):
        if axis not in self.AXES:
            raise ValueError('电机名称无效')
        with self.lock:
            if self.resetting:
                self.reset_abort.set()
                for event in self.stop_events.values():
                    event.set()
            else:
                self.stop_events[axis].set()
        self.emit('status', text=('复位已中止，保留当前计数' if self.resetting
                                 else {'servo':'舵机','x':'X轴','y':'Y轴'}[axis]+'停止请求'))

    def request_reset(self):
        """UI must call only after the explicit confirmation button."""
        with self.lock:
            if self.closed or not self.connected or self.resetting:
                raise PanelFault('当前不能开始复位')
            if not all(self.step_known.values()) or any(self.faults.values()):
                raise PanelFault('存在故障或计数不确定，禁止自动复位')
            self.resetting = True
            self.reset_abort.clear()
            for event in self.stop_events.values():
                event.set()
            self.reset_thread = threading.Thread(target=self._reset_worker, daemon=True)
            self.reset_thread.start()
        self.emit('changed')

    def _reset_worker(self):
        try:
            # Finish or cancel existing jobs before computing absolute reset targets.
            for t in list(self.threads.values()):
                t.join(timeout=5)
                if t.is_alive():
                    raise PanelFault('已有动作未停止，未开始复位')
            if self.reset_abort.is_set():
                raise MotionCancelled()
            if any(self.faults.values()):
                raise PanelFault('停止过程异常，未开始复位')
            jobs = []
            for axis, target in [('x', 0), ('y', 0), ('servo', self.servo_zero)]:
                with self.lock:
                    if self.reset_abort.is_set():
                        raise MotionCancelled()
                    jobs.append(self._launch(axis, target, in_reset=True))
            for t in jobs:
                t.join()
            if self.reset_abort.is_set() or any(self.faults.values()):
                raise MotionCancelled()
            if self.steps != {'x': 0, 'y': 0}:
                raise PanelFault('复位脉冲计数未归零')
            if abs(self.servo_actual-self.servo_zero) > self.feedback_tolerance:
                raise PanelFault('舵机未到参考零位')
            self.emit('status', text='复位命令完成：X/Y命令计数归零，舵机已到参考位附近')
        except MotionCancelled:
            self.emit('status', text='复位中止；未将当前位置强行记为零')
        except BaseException as exc:
            self.emit('error', text='复位失败：'+str(exc))
        finally:
            with self.lock:
                self.resetting = False
            self.emit('changed')

    def recover_servo(self):
        with self.lock:
            if any(self.busy.values()) or self.resetting:
                raise PanelFault('请等待电机停止')
            if self.closed or not self.connected:
                raise PanelFault('请先初始化')
            self.busy['servo'] = True
        try:
            with self.servo._lock:
                u = self.servo.mmio
                u.write(0x0C, 3)
                u.read(0x08)
                self.sleep(0.1)
                if u.read(0x08) & 0xE0:
                    raise PanelFault('空闲UART仍有错误，请检查接线供电')
                state = self.servo.snapshot()
                if state['mode'] != 1 or not self.window[0] <= state['position_raw'] <= self.window[1]:
                    raise PanelFault('舵机模式或位置超限')
                with self.lock:
                    self.servo_actual = state['position_raw']
                    self.servo_target = self.servo_actual
                    self.faults['servo'] = ''
            self.emit('status', text='状态读取完成，未发送运动')
        finally:
            with self.lock:
                self.busy['servo'] = False
            self.emit('changed')

    def close(self):
        with self.lock:
            self.closed = True
            self.reset_abort.set()
            for event in self.stop_events.values():
                event.set()
        jobs = list(self.threads.values())
        if self.reset_thread:
            jobs.append(self.reset_thread)
        for t in jobs:
            if t is not threading.current_thread():
                t.join(timeout=5)
        if any(t.is_alive() for t in jobs):
            raise PanelFault('旧界面仍有任务，不能重新加载配置')
        self.bank.bit(0, 0)
        self.bank.bit(2, 0)
        self.connected = False
