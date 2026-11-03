"""Adapt the supplied v1.5 controller to the shared robot_base GPIO/UART.

The v1.5 pulse timing, per-axis workers, direction bits and JOHO packet format
are retained. Only this adapter owns the unified hardware's arm/heartbeat.
"""
from contextlib import contextmanager
import math
import threading
import time

from .panel_v15.core import MotorPanelController, PanelFault, MotionCancelled


class MotionGate:
    def __init__(self, driver, current=lambda: None, now=time.monotonic, motion_enabled=True):
        self.driver, self.current, self.now = driver, current, now
        self.lock = threading.RLock()
        self.active = {}
        self.fault = ''
        self.closed = False
        self.motion_enabled = bool(motion_enabled)
        self.shutdown = threading.Event()
        self.on_fault = lambda reason: None
        self.thread = threading.Thread(target=self._run, name='panel-interlocks', daemon=True)
        self.thread.start()

    def precheck(self):
        self.current()
        if self.closed or self.fault:
            raise PanelFault(self.fault or '硬件会话已关闭')
        if not self.motion_enabled:
            raise PanelFault('仅观察模式：禁止电机点动与复位')
        if not self.driver.interlocks_ok():
            raise PanelFault('急停或限位反馈未就绪；AR0、AR10–AR13 必须为健康状态')

    def snapshot(self):
        with self.lock:
            try:
                self.current()
                bits = self.driver.g.read()
                healthy = self.driver.interlocks_ok()
                error = self.fault
            except Exception as exc:
                bits, healthy, error = 0, False, str(exc)
            ready = bool(healthy) and not self.closed and not error
            return dict(healthy=ready, motion_enabled=self.motion_enabled,
                        motion_allowed=ready and self.motion_enabled,
                        inputs={str(p): bool(bits & (1 << p)) for p in (0, 10, 11, 12, 13)},
                        permit=bool(bits & (1 << 22)), fault=error,
                        active_axes=list(self.active))

    @contextmanager
    def motion(self, axis, maximum_seconds):
        with self.lock:
            self.precheck()
            if axis in self.active:
                raise PanelFault('同轴动作已存在')
            if not self.active:
                self.driver.arm()
            self.active[axis] = self.now() + maximum_seconds
        try:
            yield
        finally:
            with self.lock:
                self.active.pop(axis, None)
                if not self.active:
                    self.driver.stop()

    def check_command(self):
        with self.lock:
            self.precheck()
            if not self.active:
                raise PanelFault('没有正在执行的手动动作')
            if any(self.now() > deadline for deadline in self.active.values()):
                raise PanelFault('本次动作超过预计时长，已停止后续命令')
            self.driver.heartbeat()

    def trip(self, reason):
        with self.lock:
            first = not self.fault
            if first:
                self.fault = str(reason)
            self.driver.stop()
        if first:
            self.on_fault(str(reason))

    def _run(self):
        while not self.shutdown.wait(0.1):
            with self.lock:
                active = bool(self.active)
            if active:
                try:
                    self.check_command()
                except Exception as exc:
                    self.trip(exc)

    def close(self):
        self.closed = True
        self.shutdown.set()
        self.driver.stop()
        self.thread.join(2)
        if self.thread.is_alive():
            raise PanelFault('联锁线程尚未退出，保留硬件会话')


class MappedPulseBank:
    """v1.5 bits 0..3 -> physical AR2..5, sharing the I2C shadow and lock."""
    def __init__(self, gpio, gate):
        self.gpio, self.gate = gpio, gate
        self.lock = gpio.lock

    def bit(self, index, value):
        if index not in (0, 1, 2, 3) or value not in (0, 1):
            raise PanelFault('未知电机 GPIO')
        if value:
            self.gate.check_command()
        else:
            self.gate.current()  # Never write stale MMIO after another overlay loads.
        self.gpio.put(index + 2, value)


class IntegratedMotorController(MotorPanelController):
    def __init__(self, servo, bank, gate, journal=lambda *a, **k: None, **kwargs):
        super().__init__(servo, bank, **kwargs)
        self.gate, self.journal = gate, journal
        self.angle_step = 1.0  # The user asked for small servo angles.
        self.last_command = None
        self.sequence = None
        self.gate.on_fault = self._gate_fault

    def _sequence_guard(self):
        sequence = getattr(self, 'sequence', None)
        if sequence is not None:
            sequence.assert_owner()

    def settings(self, pulses, hz):
        with self.lock:
            self._sequence_guard()
            return super().settings(pulses, hz)

    def set_direction(self, sign):
        with self.lock:
            self._sequence_guard()
            return super().set_direction(sign)

    def stop(self, axis):
        with self.lock:
            sequence = getattr(self, 'sequence', None)
            if sequence is not None and sequence.reserved:
                sequence.signal_stop()
                for name in self.AXES:
                    super().stop(name)
            else:
                super().stop(axis)

    def emit(self, kind, **data):
        if kind in ('status', 'error', 'axis'):
            self.journal('motor_'+kind, monotonic=time.monotonic(), **data,
                         command_steps=dict(self.steps), step_known=dict(self.step_known),
                         servo_actual=self.servo_actual)
        super().emit(kind, **data)

    def initialize(self):
        # A servo error must remain visible without preventing camera/ToF preview.
        # This is a new operator-confirmed session, never a migration of old counts.
        with self.lock:
            self._sequence_guard()
            self.window = tuple(self.servo.software_limits or (1922, 2178))
            self.connected = True
            try:
                state = self._read_servo_state()
                self.emit('status', text='已读取舵机；记录本次 X/Y 起点，没有运动')
                return state
            except Exception as exc:
                self.faults['servo'] = str(exc)
                self.emit('error', text='舵机保持锁定：'+str(exc))
                return None

    def _read_servo_state(self):
        self.gate.current()
        old = self.servo.software_limits
        with self.servo._lock:
            try:
                self.servo.software_limits = None
                state = self.servo.snapshot()
            finally:
                self.servo.software_limits = old
        self.servo_actual = state['position_raw']
        self.hw_limits = tuple(state['limits_raw'])
        if state['mode'] != 1:
            raise PanelFault('舵机不是位置模式；未修改模式')
        low = max(self.hw_limits[0], self.window[0])
        high = min(self.hw_limits[1], self.window[1])
        if not low <= self.servo_zero <= high:
            raise PanelFault('现有窗口不包含参考位，未修改窗口')
        self.window = (low, high)
        self.servo.software_limits = self.window
        if not low <= self.servo_actual <= high:
            raise PanelFault('舵机反馈 {} 超出窗口 {}；未发送回退或复位'.format(self.servo_actual, self.window))
        self.servo_target = self.servo_actual
        return state

    def close(self):
        # Stop every worker even if another program has replaced the FPGA.
        # Old MMIO must never be written merely to clean up a stale session.
        sequence = getattr(self, 'sequence', None)
        if sequence is not None:
            sequence.close()
        with self.lock:
            self.closed = True
            self.reset_abort.set()
            for event in self.stop_events.values():
                event.set()
        jobs = list(self.threads.values())
        if self.reset_thread is not None:
            jobs.append(self.reset_thread)
        for thread in jobs:
            if thread is not threading.current_thread():
                thread.join(5)
        if any(thread.is_alive() for thread in jobs):
            raise PanelFault('控制线程仍在退出，保留硬件资源锁')
        try:
            self.gate.current()
        except Exception:
            self.step_known = dict(x=False, y=False)
        else:
            self.bank.bit(0, 0)
            self.bank.bit(2, 0)
        self.connected = False

    def recover_servo(self):
        with self.lock:
            self._sequence_guard()
            if self.closed or any(self.busy.values()) or self.resetting:
                raise PanelFault('请先停止所有动作')
            self.busy['servo'] = True
        try:
            self._read_servo_state()
            self.faults['servo'] = ''
            self.emit('status', text='舵机只读检查通过，未发送运动')
        except Exception as exc:
            self.faults['servo'] = str(exc)
            raise
        finally:
            self.busy['servo'] = False
            self.emit('changed')

    def _gate_fault(self, reason):
        with self.lock:
            self.reset_abort.set()
            for axis, event in self.stop_events.items():
                event.set()
                if self.busy[axis]:
                    self.faults[axis] = '联锁停止：'+reason
                    if axis in self.steps:
                        self.step_known[axis] = False
        self.emit('error', text='联锁停止：'+reason)

    def _allowed(self, axis, in_reset=False):
        self._sequence_guard()
        super()._allowed(axis, in_reset)
        self.gate.precheck()

    def _step_move(self, axis, target):
        seconds = abs(target-self.steps[axis])/self.hz
        with self.gate.motion(axis, max(5.0, seconds*1.3+3.0)):
            self.journal('step_command', axis=axis, target_count=target,
                         start_count=self.steps[axis], hz=self.hz, monotonic=time.monotonic())
            try:
                return super()._step_move(axis, target)
            except MotionCancelled:
                raise
            except Exception as exc:
                self.gate.trip(exc)
                raise

    def _servo_move(self, target):
        # Reset can have several segments; each remains within the original window.
        segments = max(1, math.ceil(abs(target-self.servo_actual)/self.servo_segment))
        with self.gate.motion('servo', segments*(self.servo_duration_ms/1000+2)+5):
            return super()._servo_move(target)

    def _send_target(self, target, duration=1000, hold=False):
        self.gate.check_command()
        self.last_command = dict(target_raw=int(target), duration_ms=int(duration),
                                 hold=bool(hold), monotonic=time.monotonic(), outcome='sending')
        self.journal('servo_command', **self.last_command)
        try:
            ack = super()._send_target(target, duration, hold)
            self.last_command['outcome'] = 'ack' if ack else 'sent_no_ack'
            return ack
        except BaseException:
            self.last_command['outcome'] = 'uncertain_no_retry'
            raise
        finally:
            self.journal('servo_command_result', **self.last_command)

    def request_reset(self):
        with self.lock:
            self._sequence_guard()
            self.gate.precheck()
            return super().request_reset()

    def set_servo_step(self, degrees):
        if degrees not in (1, 2, 5):
            raise ValueError('舵机名义点动角度仅支持 1、2、5°')
        with self.lock:
            self._sequence_guard()
            if any(self.busy.values()) or self.resetting:
                raise PanelFault('运动期间不能修改点动角度')
            self.angle_step = float(degrees)
        self.emit('changed')

    def snapshot(self):
        state = super().snapshot()
        state.update(interlocks=self.gate.snapshot(), angle_step=self.angle_step,
                     last_servo_command=None if self.last_command is None else dict(self.last_command))
        sequence = getattr(self, 'sequence', None)
        state['sequence_reserved'] = bool(sequence is not None and sequence.reserved)
        return state
