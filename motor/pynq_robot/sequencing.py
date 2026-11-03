"""Finite operator-started sequences over the existing v1.5 controller.

No motion on construction or preview. This module never clears a fault, changes
an origin/window, or offers the one-off out-of-window servo recovery path.
"""
from dataclasses import dataclass
import math
import threading
import time

from .panel_v15.core import PanelFault


@dataclass(frozen=True)
class DemoStep:
    axis: str
    direction: int = 1
    pulses: int = 0
    degrees: int = 0


@dataclass(frozen=True)
class DemoPlan:
    steps: tuple
    hz: float = 50.0
    pause_s: float = 2.0
    expected_counts: tuple = ()


class SequentialDemo:
    """Reserve the controller for one finite sequence; any STOP cancels it."""
    def __init__(self, controller, gate, observe_only=False, pulse_cap=300):
        if type(pulse_cap) is not int or not 1 <= pulse_cap <= 300:
            raise ValueError('顺序演示单轴上限为原报告的 300 脉冲')
        self.controller, self.gate = controller, gate
        self.observe_only, self.pulse_cap = bool(observe_only), pulse_cap
        self.worker = None
        self.cancel = threading.Event()
        self.reserved = self.running = self.closed = False
        self.current_axis = None
        self.phase = '等待点击开始'
        self.error = ''
        self.completed = 0
        self.plan = None
        self.active_job = None
        existing = getattr(controller, 'sequence', None)
        if existing is not None and not (existing.closed and not existing.reserved):
            raise PanelFault('该会话已有顺序演示控制器')
        controller.sequence = self

    def assert_owner(self):
        # Caller holds controller.lock; all public control mutations use that lock.
        if self.reserved and threading.current_thread() is not self.worker:
            raise PanelFault('顺序演示正在占用控制器；请先 STOP，不能插入其他动作')

    def signal_stop(self):
        # Called inside controller.lock, atomically with step launch.
        if self.reserved:
            self.cancel.set()
            self.phase = '正在停止本轮；后续动作已取消'

    def _validate(self, plan, check_counts=True):
        c, g = self.controller, self.gate
        if self.closed or c.closed or not c.connected:
            raise PanelFault('请先连接设备')
        if self.observe_only:
            raise PanelFault('仅观察模式不能启动顺序演示')
        if not isinstance(plan, DemoPlan) or not isinstance(plan.steps,tuple) or not 1 <= len(plan.steps) <= 3:
            raise PanelFault('本轮只能包含 1～3 个不同轴的动作')
        if not math.isfinite(plan.hz) or not 1 <= plan.hz <= 50:
            raise PanelFault('频率须在原报告的 1～50 Hz 范围')
        if not math.isfinite(plan.pause_s) or not 0 <= plan.pause_s <= 5:
            raise PanelFault('轴间暂停须为 0～5 秒')
        if c.resetting or any(c.busy.values()):
            raise PanelFault('已有动作或复位，不能开始另一轮')
        g.current()
        if g.closed or g.fault or not g.driver.interlocks_ok():
            raise PanelFault(g.fault or '急停、限位或固件检查未通过')
        if check_counts and plan.expected_counts and dict(plan.expected_counts) != c.steps:
            raise PanelFault('起点计数已变化，请查看更新后的动作预览再点击')
        seen, preview = set(), []
        for step in plan.steps:
            if not isinstance(step, DemoStep) or step.axis not in ('x', 'y', 'servo'):
                raise PanelFault('未知演示轴')
            if step.axis in seen or step.direction not in (-1, 1):
                raise PanelFault('每轴每轮仅一次，方向须明确')
            seen.add(step.axis)
            if c.faults[step.axis]:
                raise PanelFault(step.axis.upper()+'：'+c.faults[step.axis])
            if step.axis in ('x', 'y'):
                if not c.step_known[step.axis]:
                    raise PanelFault('该轴计数不确定，不能继续')
                if type(step.pulses) is not int or not 1 <= step.pulses <= self.pulse_cap:
                    raise PanelFault('每轴本轮须为 1～{} 脉冲'.format(self.pulse_cap))
                target = c.steps[step.axis]+step.direction*step.pulses
                if abs(target) > c.step_window:
                    raise PanelFault('{} 本轮将超出 ±{} 累计脉冲窗口'.format(step.axis.upper(),c.step_window))
                preview.append(dict(axis=step.axis, start=c.steps[step.axis], target=target,
                                    pulses=step.pulses, nominal_seconds=step.pulses/plan.hz))
            else:
                if step.degrees not in (1, 2, 5):
                    raise PanelFault('舵机当前仅开放名义 1°/2°/5°；15°尚未核定')
                if c.cw_sign not in (-1,1) or c.servo_actual is None or c.servo_target is None:
                    raise PanelFault('舵机方向或参考状态未确认')
                low, high = c.window
                if not low <= c.servo_actual <= high:
                    raise PanelFault('舵机当前位置越界，禁止顺序演示')
                delta = math.floor(step.degrees*c.units_per_degree)*step.direction*c.cw_sign
                target = c.servo_target+delta
                # Refuse an impossible request instead of silently clipping its angle.
                if not low <= target <= high:
                    raise PanelFault('舵机本轮目标将超出原窗口')
                preview.append(dict(axis='servo', start=c.servo_actual, target=target,
                                    degrees=step.degrees, nominal_seconds=c.servo_duration_ms/1000))
        return preview

    def preview(self, plan):
        with self.controller.lock:
            if self.reserved:
                raise PanelFault('本轮仍未结束')
            return self._validate(plan)

    def start(self, plan):
        c = self.controller
        with c.lock:
            if self.reserved or (self.worker is not None and self.worker.is_alive()):
                raise PanelFault('本轮尚未结束，不排队累加')
            preview = self._validate(plan)
            self.cancel.clear()
            self.plan, self.completed, self.error = plan, 0, ''
            self.reserved = self.running = True
            self.phase = '准备开始一轮'
            self.worker = threading.Thread(target=self._run, name='panel-sequence', daemon=True)
            try:
                c.journal('sequence_requested', preview=preview, hz=plan.hz, pause_s=plan.pause_s,
                          automatic_repeat=False)
                self.worker.start()
            except BaseException:
                self.reserved = self.running = False
                raise
        return self.worker

    def _run(self):
        c, g, plan = self.controller, self.gate, self.plan
        original = (c.pulse_step, c.hz, c.angle_step)
        stuck = False
        try:
            for index, step in enumerate(plan.steps):
                with c.lock:
                    if self.cancel.is_set():
                        break
                    # STOP and launch are serialized by the same controller lock.
                    remaining = DemoPlan(plan.steps[index:], plan.hz, plan.pause_s)
                    self._validate(remaining, check_counts=False)
                    self.current_axis = step.axis
                    self.phase = '正在执行 '+step.axis.upper()
                    if step.axis in ('x','y'):
                        c.settings(step.pulses, plan.hz)
                        expected = c.steps[step.axis]+step.direction*step.pulses
                        seconds = step.pulses/plan.hz
                    else:
                        c.set_servo_step(step.degrees)
                        expected = None
                        seconds = c.servo_duration_ms/1000+1
                    g.motion_enabled = True
                    self.active_job = c.jog(step.axis, step.direction)
                deadline = time.monotonic()+max(5.0, seconds*1.3+3.0)+3.0
                while self.active_job.is_alive():
                    self.active_job.join(.02)
                    if time.monotonic() > deadline:
                        c.stop(step.axis)
                        g.motion_enabled = False
                        g.trip('顺序演示等待执行线程超时')
                        self.active_job.join(2)
                        stuck = self.active_job.is_alive()
                        raise PanelFault('执行线程超时；后续动作取消')
                g.motion_enabled = False
                g.driver.stop()
                with c.lock:
                    if self.cancel.is_set():
                        break
                    if c.faults[step.axis] or g.fault:
                        raise PanelFault(c.faults[step.axis] or g.fault)
                    if expected is not None and c.steps[step.axis] != expected:
                        raise PanelFault('命令脉冲未完成，取消剩余动作')
                    if step.axis=='servo' and c.last_servo_warning:
                        raise PanelFault('舵机未完全到位，结束本轮：'+c.last_servo_warning)
                    self.completed += 1
                    c.journal('sequence_step_finished', axis=step.axis, command_steps=dict(c.steps),
                              measured_displacement=False)
                    self.current_axis = None
                    self.phase = '轴间暂停；下一步 '+plan.steps[index+1].axis.upper() if index+1<len(plan.steps) else '本轮指令完成'
                if index+1<len(plan.steps) and self.cancel.wait(plan.pause_s):
                    break
        except Exception as exc:
            self.error = str(exc)
            self.phase = '本轮中止：'+str(exc)
        finally:
            g.motion_enabled = False
            g.driver.stop()
            with c.lock:
                if not stuck and not any(c.busy.values()):
                    c.pulse_step, c.hz, c.angle_step = original
                    self.reserved = False
                else:
                    self.error = self.error or '执行线程仍未退出，保留控制占用'
                    self.phase = '停止未完成；请勿重新初始化'
                self.running = False
                self.current_axis = None
                if self.cancel.is_set() and not self.error:
                    self.phase = '本轮已取消；没有自动回程或下一轮'
                c.journal('sequence_finished', completed_steps=self.completed,
                          cancelled=self.cancel.is_set(), error=self.error,
                          reserved=self.reserved, command_steps=dict(c.steps))
            c.emit('changed')

    def stop(self):
        with self.controller.lock:
            if self.reserved:
                self.controller.stop(self.current_axis or 'x')

    def snapshot(self):
        with self.controller.lock:
            return dict(running=self.running, reserved=self.reserved, phase=self.phase,
                        error=self.error, completed=self.completed, axis=self.current_axis)

    def close(self):
        if self.closed:
            return
        self.stop()
        worker = self.worker
        if worker is not None and worker.ident is not None and worker is not threading.current_thread():
            worker.join(5)
        if (worker is not None and worker.is_alive()) or self.reserved:
            raise PanelFault('顺序演示线程尚未退出，保留设备锁')
        self.closed = True

