"""One-click, single-round controls; showing the widgets never moves hardware."""
import html

from .panel_v15.core import PanelFault
from .sequencing import DemoPlan, DemoStep, SequentialDemo


class SequenceControls:
    def __init__(self, panel, start_timer=True):
        import ipywidgets as W
        self.panel, self.runner, self.closed = panel, None, False
        self.session = None
        self.x_pulses = W.BoundedIntText(value=300, min=1, max=300, description='X 脉冲')
        self.y_pulses = W.BoundedIntText(value=300, min=1, max=300, description='Y 脉冲')
        choices=[('与刚才试动同向',1),('与刚才试动反向',-1)]
        self.x_direction = W.Dropdown(options=choices,value=1,description='X 方向')
        self.y_direction = W.Dropdown(options=choices,value=1,description='Y 方向')
        self.hz = W.BoundedIntText(value=50,min=1,max=50,description='频率 Hz')
        self.include_servo = W.Checkbox(value=False,description='把舵机加入本轮',indent=False)
        self.servo_degrees = W.Dropdown(options=[('名义1°',1),('名义2°',2),('名义5°',5)],
                                        value=1,description='舵机幅度')
        self.servo_direction = W.Dropdown(options=[('顺时针',1),('逆时针',-1)],value=1,description='舵机方向')
        self.start_button = W.Button(description='开始一轮 X → Y',button_style='success',
                                     layout=W.Layout(width='240px',height='44px'))
        self.stop_button = W.Button(description='停止本轮 / STOP',button_style='danger',
                                    layout=W.Layout(width='210px',height='44px'))
        self.preview = W.HTML()
        self.progress = W.HTML('等待连接')
        self.servo_note = W.HTML()
        self.request_note = W.HTML('目标需求：X 20 mm、Y 20 mm、舵机顺时针15°。'
            '<br><b>尚未标定脉冲/毫米；以下按脉冲执行，不代表20 mm。舵机15°暂未开放。</b>')
        self.root = W.VBox([W.HTML('<h3>一键顺序演示</h3>点击一次执行一轮；X → 停2秒 → Y。'
            '没有自动回程或循环。任意 STOP 取消剩余动作。'),self.request_note,
            W.HBox([self.x_pulses,self.x_direction]),W.HBox([self.y_pulses,self.y_direction]),
            self.hz,W.HBox([self.include_servo,self.servo_degrees,self.servo_direction]),
            self.servo_note,self.preview,W.HBox([self.start_button,self.stop_button]),self.progress])
        self.fields=(self.x_pulses,self.y_pulses,self.x_direction,self.y_direction,self.hz,
                     self.include_servo,self.servo_degrees,self.servo_direction)
        for field in self.fields:
            field.observe(lambda change:self.tick(),names='value')
        self.start_button.on_click(self.start)
        self.stop_button.on_click(lambda _:self.stop())
        self.timer=None
        if start_timer:
            from tornado.ioloop import PeriodicCallback
            self.timer=PeriodicCallback(self.tick,250)
            self.timer.start()
        self.tick()

    def _bind(self):
        session=self.panel.session
        if session is None:
            raise PanelFault('先在原三电机面板连接设备')
        if self.session is not None and self.session is not session:
            raise PanelFault('设备会话已改变，请重新显示演示按钮')
        if self.runner is None:
            c=session.controller
            if not hasattr(c,'_sequence_guard'):
                raise PanelFault('当前内核仍是旧控制类，请使用已更新的整合入口')
            self.runner=SequentialDemo(c,session.gate,observe_only=session.observe_only)
            self.session=session
        return self.runner

    def _plan(self):
        c=self.session.controller
        steps=[DemoStep('x',self.x_direction.value,self.x_pulses.value),
               DemoStep('y',self.y_direction.value,self.y_pulses.value)]
        if self.include_servo.value:
            steps.append(DemoStep('servo',self.servo_direction.value,degrees=self.servo_degrees.value))
        with c.lock:
            counts=tuple(c.steps.items())
        return DemoPlan(tuple(steps),self.hz.value,2.0,counts)

    def start(self,_=None):
        try:
            runner=self._bind()
            runner.start(self._plan())
        except Exception as exc:
            self.progress.value='<b>未启动：</b>'+html.escape(str(exc))
            return
        self.tick()

    def stop(self):
        if self.runner is not None:
            self.runner.stop()
        self.tick()

    def tick(self):
        if self.closed:
            return
        if self.panel.closed:
            self.close()
            return
        try:
            runner=self._bind()
            state=runner.snapshot()
            c=self.session.controller
            reserved=state['reserved']
            for field in self.fields:
                field.disabled=reserved
            servo_blocked=bool(c.faults['servo']) or c.cw_sign not in (-1,1)
            if not reserved:
                self.include_servo.disabled=servo_blocked and not self.include_servo.value
                self.servo_degrees.disabled=servo_blocked or not self.include_servo.value
                self.servo_direction.disabled=servo_blocked or not self.include_servo.value
            reason=c.faults['servo'] or ('顺时针方向尚未确认' if c.cw_sign not in (-1,1) else '')
            self.servo_note.value=html.escape((('舵机已锁定；取消勾选后可仅演示 X/Y：' if self.include_servo.value else
                '舵机未加入本轮：')+reason) if servo_blocked else
                '舵机只按原窗口与已确认方向执行；不会自动解除故障。')
            self.stop_button.disabled=not reserved
            self.start_button.description='开始一轮 X → Y → 舵机' if self.include_servo.value else '开始一轮 X → Y'
            if reserved:
                self.start_button.disabled=True
                self.progress.value='<b>'+html.escape(state['phase'])+'</b>'
                return
            try:
                preview=runner.preview(self._plan())
                parts=[]
                for item in preview:
                    if item['axis'] in ('x','y'):
                        parts.append('{}：{} 脉冲，计数 {} → {}，设定 {} Hz'.format(
                            item['axis'].upper(),item['pulses'],item['start'],item['target'],self.hz.value))
                    else:
                        parts.append('舵机：名义{}°，目标原始值 {}'.format(item['degrees'],item['target']))
                self.preview.value='<br>'.join(html.escape(x) for x in parts)+'<br>完成后恢复禁动；计数不是实测位移。'
                self.start_button.disabled=False
            except Exception as exc:
                self.preview.value='<b>本轮不可启动：</b>'+html.escape(str(exc))
                self.start_button.disabled=True
            self.progress.value='<b>'+html.escape(state['phase'])+'</b>'
        except Exception as exc:
            self.start_button.disabled=True
            self.stop_button.disabled=True
            self.progress.value=html.escape(str(exc))

    def close(self):
        if self.closed:
            return
        if self.runner is not None:
            self.runner.close()
        if self.timer:
            self.timer.stop()
        self.closed=True
        for field in self.fields:
            field.disabled=True
        self.start_button.disabled=self.stop_button.disabled=True


def attach_sequence_controls(panel,start_timer=True):
    """Idempotent attachment preserves the active session and command counters."""
    old=getattr(panel,'sequence_controls',None)
    if old is not None and not old.closed:
        return old
    controls=SequenceControls(panel,start_timer=start_timer)
    panel.sequence_controls=controls
    children=list(panel.root.children)
    children.insert(max(0,len(children)-1),controls.root)
    panel.root.children=tuple(children)
    return controls
