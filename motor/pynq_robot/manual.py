"""Unloaded-bench jog and calibration entry. Never performs automatic insertion.

Axis units are raw pulses until physically calibrated. Each explicit command
is bounded and disarms afterward. A STOP invalidates queued commands using a
generation token, so clearing STOP cannot resurrect an older queued movement.
"""
import math
import queue
import threading
import time
from .control import Rejected
from .simulation import SimDriver

INPUTS = {'急停反馈 AR0':0, '横向限位 AR10':10, '横向限位 AR11':11,
          '进退轴限位 AR12':12, '进退轴限位 AR13':13}
REQUIRED = sum(1 << bit for bit in INPUTS.values())
SERVO_STEP_RAW = 1
SERVO_ALLOWED_STEPS_RAW = (1, 2, 4)
SERVO_RADIUS_RAW = 4
SERVO_TRAVEL_RAW = 8
AXIS_MAX_PULSES = {'lateral':100,'needle':20}
AXIS_MAX_HZ = {'lateral':100,'needle':20}
AXIS_SESSION_PULSES = {'lateral':400,'needle':200}


def estimate_axis(signed_pulses, signed_displacement_mm):
    """Use a measured single-direction move; positive mm is the chosen axis +."""
    if type(signed_pulses) is not int or signed_pulses == 0:
        raise Rejected('需要已完整发出的非零有符号脉冲数')
    distance=signed_displacement_mm
    if isinstance(distance,bool) or not isinstance(distance,(int,float)) or not math.isfinite(distance) or distance==0:
        raise Rejected('需要尺量得到的非零有符号位移，单位mm')
    return dict(steps_per_mm=abs(signed_pulses/distance),
                direction_sign=1 if signed_pulses*distance>0 else -1)


class ManualSimDriver(SimDriver):
    def read_interlock_bits(self): return REQUIRED if self.healthy else 0
    def verify_servo(self): return dict(id=1,mode=1,baud_code=5)


class ManualController:
    def __init__(self, driver, clock=time.monotonic, log=None):
        self.driver, self.clock = driver, clock
        self.log = log or (lambda *a,**k: None)
        self.cancel = threading.Event()
        self.control_lock = threading.RLock()
        self.cancel.set()
        self.generation = 0
        self.ready = False
        self.expires = 0
        self.state, self.reason = 'DISARMED', '先核对反馈和空载机构，再允许点动'
        self.counts = {'lateral':0,'needle':0}
        self.budget_used = {'lateral':0,'needle':0}
        self.counts_certain = True
        self.inputs = None
        self.servo_position = None
        self.servo_anchor = None
        self.servo_travel_used = 0

    def status(self):
        return dict(state=self.state,reason=self.reason,
            interlocks={} if self.inputs is None else {k:bool(self.inputs&(1<<b)) for k,b in INPUTS.items()},
            command_pulses=dict(self.counts),command_counts_certain=self.counts_certain,
            session_absolute_pulses=dict(self.budget_used),servo_raw=self.servo_position,
            axis_max_pulses_per_command=dict(AXIS_MAX_PULSES),
            axis_max_hz=dict(AXIS_MAX_HZ),axis_session_pulse_limits=dict(AXIS_SESSION_PULSES),
            servo_anchor_raw=self.servo_anchor,
            servo_session_window_raw=None if self.servo_anchor is None else
                [max(0,self.servo_anchor-SERVO_RADIUS_RAW),min(4095,self.servo_anchor+SERVO_RADIUS_RAW)],
            servo_step_raw=SERVO_STEP_RAW,servo_session_travel_used_raw=self.servo_travel_used,
            servo_allowed_steps_raw=list(SERVO_ALLOWED_STEPS_RAW),
            servo_session_travel_limit_raw=SERVO_TRAVEL_RAW,
            permitted_seconds=max(0,self.expires-self.clock()) if self.ready else 0)

    def poll_inputs(self):
        self.inputs = self.driver.read_interlock_bits()
        if self.ready and (self.inputs & REQUIRED != REQUIRED or self.clock()>=self.expires):
            self.stop('联锁断开或点动许可到期，已撤销许可')

    def authorize(self, confirmed, token):
        if confirmed is not True:
            raise Rejected('先确认已卸针、处于行程中段、停止/限位反馈已逐项核对')
        self.driver.stop()
        self.poll_inputs()
        if self.inputs & REQUIRED != REQUIRED:
            raise Rejected('急停或限位反馈不是正常高电平')
        with self.control_lock:
            if token != self.generation: raise Rejected('待执行的许可已被STOP取消')
            self.generation += 1
            self.cancel.clear()
            self.ready = True
            self.expires = self.clock()+120
            self.state, self.reason = 'READY', '允许120秒内的人工单次点动；每次动作后脉冲门关闭'
        self.log('manual_authorized',inputs=self.inputs,generation=self.generation)

    def stop(self, reason='STOP：已取消后续脉冲和待执行命令'):
        self.cancel.set()
        with self.control_lock:
            self.generation += 1
            self.ready = False
            self.driver.stop()
            if self.state == 'MOVING': self.counts_certain = False
            self.state, self.reason = 'DISARMED', reason

    def guard(self, token):
        if self.cancel.is_set() or not self.ready or token!=self.generation or self.clock()>=self.expires:
            raise Rejected('点动许可已撤销/到期，请重新检查现场')
        if not self.driver.interlocks_ok(): raise Rejected('急停/限位/硬件门控反馈异常')
        self.driver.heartbeat()

    def _execute(self, token, action):
        self.guard(token)
        self.state = 'MOVING'
        try:
            self.driver.arm()
            self.guard(token)
            result = action(lambda: self.guard(token))
            self.guard(token)
            with self.control_lock:
                if self.cancel.is_set() or token != self.generation: raise Rejected('STOP')
                self.state, self.reason = 'READY', '本次命令完成；请观察实际位移'
            return result
        except Exception as exc:
            self.counts_certain = False
            self.stop('动作中断，实际位置须人工核对：'+str(exc))
            self.log('manual_fault',error=str(exc),command_pulses=dict(self.counts))
            raise
        finally:
            self.driver.stop()

    def jog(self, axis, pulses, hz, token):
        if axis not in self.counts or type(pulses) is not int or not 1<=abs(pulses)<=AXIS_MAX_PULSES[axis]:
            raise Rejected('横向X单次1～100脉冲，进退Y单次1～20脉冲')
        if isinstance(hz,bool) or not isinstance(hz,(int,float)) or not math.isfinite(hz) or not 1<=hz<=AXIS_MAX_HZ[axis]:
            raise Rejected('X设定频率为1～100Hz，Y为1～20Hz；实际频率受软件调度影响')
        if self.budget_used[axis]+abs(pulses)>AXIS_SESSION_PULSES[axis]:
            raise Rejected('本会话该轴累计命令将超过%d脉冲，先记录位移并检查位置'%AXIS_SESSION_PULSES[axis])
        self.guard(token)
        # Reserve the full pulse count even if stopped halfway through.
        self.budget_used[axis] += abs(pulses)
        def move_chunks(guard):
            remaining=abs(pulses)
            sign=1 if pulses>0 else -1
            while remaining:
                guard()
                chunk=min(20,remaining)
                self.driver.move(axis,sign*chunk,hz,guard)
                remaining-=chunk
        self._execute(token,move_chunks)
        self.counts[axis] += pulses
        self.log('manual_axis_jog',axis=axis,pulses=pulses,hz=hz,command_pulses=dict(self.counts))

    def read_servo(self):
        identity = self.driver.verify_servo()
        self.servo_position = self.driver.read_servo()
        self._check_servo_position(self.servo_position)
        self.log('manual_servo_read',identity=identity,raw=self.servo_position)
        return dict(**identity,raw=self.servo_position)

    def _check_servo_position(self, position):
        if type(position) is not int or not 0<=position<=4095:
            self.stop('舵机位置读数无效；不发送或重试目标')
            raise Rejected(self.reason)
        if self.servo_anchor is None:
            self.servo_anchor = position
        if abs(position-self.servo_anchor)>SERVO_RADIUS_RAW:
            self.stop('舵机反馈超出首次读数±4 raw；请核对机构，不自动回位')
            raise Rejected(self.reason)

    def servo_jog(self, delta, minimum, maximum, tolerance, token):
        if type(delta) is not int or abs(delta) not in SERVO_ALLOWED_STEPS_RAW:
            raise Rejected('舵机单次步幅仅允许1、2或4 raw；仍受首次读数±4 raw限制')
        if any(type(x) is not int for x in (minimum,maximum,tolerance)) or not 0<=minimum<maximum<=4095 or not 0<=tolerance<=8:
            raise Rejected('先填写已核对的舵机机械窗口与反馈容差')
        self.guard(token)
        position = self.read_servo()['raw']
        target = position+delta
        if not minimum<=position<=maximum or not minimum<=target<=maximum:
            raise Rejected('当前位置或微调目标超出声明的机械窗口')
        if abs(target-self.servo_anchor)>SERVO_RADIUS_RAW:
            raise Rejected('目标超出首次读数±4 raw；不能通过连续点击扩大角度')
        if self.servo_travel_used+abs(delta)>SERVO_TRAVEL_RAW:
            raise Rejected('本会话舵机累计微调已达8 raw，先核对机构和记录结果')
        self.guard(token)
        # Reserve before dispatch; STOP, another read, or reauthorization never
        # resets the anchor or refunds a command whose outcome may be uncertain.
        self.servo_travel_used += abs(delta)
        actual = self._execute(token,lambda guard:self.driver.servo_to(target,1500,guard))
        self.servo_position = actual
        self._check_servo_position(actual)
        if abs(actual-target)>tolerance or not minimum<=actual<=maximum:
            self.stop('舵机反馈未达到本次目标，已锁定；不自动重试')
            raise Rejected(self.reason)
        self.log('manual_servo_jog',start=position,target=target,actual=actual,
                 anchor=self.servo_anchor,session_travel_raw=self.servo_travel_used)


class ManualApplication:
    """One command worker; optional shared live camera/ToF display, no auto moves."""
    def __init__(self,mode='simulation',overlay=None,display=True):
        from .runtime import Journal,ROOT,VisionWorker
        if mode not in ('simulation','live'): raise ValueError('Unknown mode')
        self.mode, self.closed, self.last_message = mode, False, ''
        self.driver = self.resource_lock = self.vision_worker = None
        self.shutdown = threading.Event()
        self.commands = queue.Queue(maxsize=1)
        self.submission_lock = threading.Lock()
        self.busy = threading.Event()
        self.distance = None
        self.journal = Journal(ROOT/'logs')
        try:
            if mode == 'live':
                import fcntl
                from .hardware import PynqDriver
                self.resource_lock = open('/tmp/pynq_robot_integration.lock','a+')
                fcntl.flock(self.resource_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                self.driver = PynqDriver(overlay,verify_servo=False)
                # Stepper setup remains available with the servo powered off.
            else:
                self.driver = ManualSimDriver()
            self.controller = ManualController(self.driver,log=self.journal)
            self.controller.poll_inputs()
            if mode=='live' and display:
                self.driver.sensor.initialize()
                self.vision_worker = VisionWorker(overlay,self.controller,
                    '/home/xilinx/jupyter_notebooks/HDMI_Display_Test/native_waveshare')
                self.vision_worker.thread.start()
            self.thread = threading.Thread(target=self.run,name='manual-motion',daemon=True)
            self.thread.start()
        except BaseException:
            if self.driver:
                try: self.driver.close()
                except Exception as exc: self.journal('manual_cleanup_error',message=str(exc))
            if self.vision_worker: self.vision_worker.close()
            if self.resource_lock: self.resource_lock.close()
            self.journal.close()
            raise

    def submit(self,command,**arguments):
        if self.closed or self.shutdown.is_set(): raise Rejected('会话已关闭')
        if command not in ('authorize','jog','servo_read','servo_jog'): raise Rejected('未知命令')
        with self.submission_lock:
            if self.busy.is_set(): raise Rejected('当前命令尚未结束，不接受排队点动')
            if command in ('authorize','jog','servo_jog'): arguments['token']=self.controller.generation
            self.busy.set()
            try: self.commands.put_nowait((command,arguments))
            except queue.Full:
                self.busy.clear()
                raise Rejected('已有待执行命令')

    def stop(self):
        self.controller.stop()
        while True:
            try:
                self.commands.get_nowait()
                self.busy.clear()
            except queue.Empty: break

    def run(self):
        try:
            while not self.shutdown.is_set():
                try:
                    self.controller.poll_inputs()
                    if self.mode=='live' and self.driver.sensor.running:
                        value=self.driver.poll_range()
                        if value: self.distance=dict(mm=value.mm,raw_status=value.raw_status)
                except Exception as exc:
                    self.stop()
                    self.last_message='输入读取失败，待执行动作已取消：'+str(exc)
                    self.journal('manual_input_fault',message=str(exc))
                    self.shutdown.wait(.1)
                    continue
                try:
                    try: command,arguments=self.commands.get_nowait()
                    except queue.Empty: command=None
                    if command:
                        self.busy.set()
                        try:
                            method={'authorize':self.controller.authorize,'jog':self.controller.jog,
                                    'servo_read':self.controller.read_servo,'servo_jog':self.controller.servo_jog}[command]
                            method(**arguments)
                            self.last_message=self.controller.reason
                        finally: self.busy.clear()
                except Exception as exc:
                    self.last_message=str(exc)
                    self.journal('manual_command_or_input_error',message=str(exc))
                self.shutdown.wait(.1)
        finally: self.driver.stop()

    def snapshot(self):
        return dict(**self.controller.status(),mode=self.mode,message=self.last_message,
            busy=self.busy.is_set(),distance=self.distance,log=str(self.journal.path),
            vision_error=None if not self.vision_worker else self.vision_worker.error)

    def close(self):
        if self.closed: return
        self.stop(); self.shutdown.set(); self.thread.join(3)
        if self.thread.is_alive(): raise Rejected('工作线程尚未退出，保留资源锁')
        if self.vision_worker: self.vision_worker.close()
        self.driver.close()
        if self.resource_lock: self.resource_lock.close()
        self.journal.close()
        self.closed=True


def manual_panel(app):
    import html
    import json
    import ipywidgets as w
    from IPython.display import display
    status=w.HTML()
    confirmed=w.Checkbox(value=False,description='已卸针、机构在行程中段、停止/限位反馈已核对',indent=False,
                         layout=w.Layout(width='650px'))
    pulses={axis:w.Dropdown(options=([1,2,5,10,20,50,100] if axis=='lateral' else [1,2,5,10,20]),
        value=1,description=('X' if axis=='lateral' else 'Y')+'脉冲',layout=w.Layout(width='180px'))
        for axis in AXIS_MAX_PULSES}
    rate={axis:w.Dropdown(options=([1,2,5,10,20,50,100] if axis=='lateral' else [1,2,5,10,20]),
        value=5,description='设定Hz',layout=w.Layout(width='160px')) for axis in AXIS_MAX_HZ}
    low=w.Text(description='舵机下限',placeholder='实测 raw')
    high=w.Text(description='舵机上限',placeholder='实测 raw')
    tolerance=w.BoundedIntText(value=2,min=0,max=8,description='反馈容差')
    delta=w.Dropdown(options=list(SERVO_ALLOWED_STEPS_RAW),value=SERVO_STEP_RAW,description='舵机步幅raw')
    def refresh(_=None):
        status.value='<pre>'+html.escape(json.dumps(app.snapshot(),ensure_ascii=False,indent=2))+'</pre>'
    def button(title,command,args):
        result=w.Button(description=title,layout=w.Layout(width='210px'))
        def callback(_):
            try: app.submit(command,**args())
            except Exception as exc: app.last_message=str(exc)
            refresh()
        result.on_click(callback)
        return result
    enable=button('确认台架条件，许可120秒','authorize',lambda:dict(confirmed=confirmed.value))
    rows=[]
    for name,axis in [('横向轴','lateral'),('进退轴','needle')]:
        rows.append(w.HBox([pulses[axis],rate[axis],button(name+' DIR=0 点动','jog',lambda a=axis:dict(axis=a,pulses=-pulses[a].value,hz=rate[a].value)),
                           button(name+' DIR=1 点动','jog',lambda a=axis:dict(axis=a,pulses=pulses[a].value,hz=rate[a].value))]))
    read=button('只读舵机身份和位置','servo_read',lambda:{})
    def servo_args(sign): return dict(delta=sign*delta.value,minimum=int(low.value),maximum=int(high.value),tolerance=tolerance.value)
    servo=w.HBox([button('舵机负向微调','servo_jog',lambda:servo_args(-1)),button('舵机正向微调','servo_jog',lambda:servo_args(1))])
    stop=w.Button(description='STOP 立即停止后续动作',button_style='danger',layout=w.Layout(width='250px'))
    stop.on_click(lambda _:(app.stop(),refresh()))
    update=w.Button(description='刷新反馈/执行结果'); update.on_click(refresh)
    close=w.Button(description='结束并释放资源')
    def finish(_):
        try: app.close()
        except Exception as exc: app.last_message=str(exc)
        refresh()
    close.on_click(finish)
    display(w.VBox([w.HTML('<b>空载点动标定 · '+('仿真，无实物动作' if app.mode=='simulation' else '实机：每次仅执行一个有界命令')+'</b>'),
        w.HTML('先验证五路输入随急停/限位开合变化。X单次1～100脉冲、设定1～100Hz、会话累计最多400脉冲；Y单次1～20脉冲、1～20Hz、累计最多200脉冲。实际频率受软件调度影响，DIR实际方向待观察。'),
        confirmed,enable,*rows,read,w.HBox([low,high]),w.HBox([delta,tolerance]),servo,
        w.HTML('舵机默认1 raw，可选2或4 raw，动作时间1500ms；仍仅在本会话首次有效读数±4 raw内微调，累计命令行程最多8 raw。读取、STOP、重新许可均不重置限额。机械窗口须人工确认；raw不是已标定角度。'),
        w.HTML('保持原接线：AR6 TX→3.3V/5V转换器→UT-01 RX；AR7 RX←转换器←UT-01 TX，115200。软件STOP不能撤回已发送的舵机目标。'),
        w.HBox([stop,update,close]),status]))
    refresh()
