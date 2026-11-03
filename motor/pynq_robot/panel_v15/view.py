"""Jupyter ipywidgets panel. Hardware loads only on explicit initialize click."""
import html
import threading
import queue
import time
from .core import PanelFault


def load_panel_hardware():
    raise PanelFault('请使用统一面板提供的连接器；此入口不加载独立三电机固件')


class MotorPanel:
    def __init__(self, loader=load_panel_hardware, start_timer=True):
        import ipywidgets as W
        from IPython.display import display, HTML
        self.W = W
        self.controller = None
        self.loader = loader
        self.initializing = False
        self.messages = queue.Queue()
        self.log_lines = []
        self.closed = False
        self._last_render_key = None
        self.reset = W.Button(description='复位', icon='undo',
                              layout=W.Layout(width='145px',height='54px'))
        self.init = W.Button(description='初始化并记录起点', button_style='primary',
                             layout=W.Layout(width='210px',height='40px'))
        self.ready = W.Checkbox(value=False,description='X/Y已放在本次起始位置',indent=False)
        self.status = W.HTML('<b>未初始化</b> · 打开界面不会运动')
        self.reference = W.HTML('舵机参考零位：2050<br>X/Y起点：等待记录')
        self.note = W.HTML('先停止旧Notebook的所有动作，再勾选起点并初始化。')
        self.row_info = {}
        self.plus = {}; self.minus = {}; self.stop_buttons = {}
        rows=[]
        for axis,name in [('servo','舵机'),('x','X轴直线模组'),('y','Y轴直线模组')]:
            plus=W.Button(description=name+'正转',layout=W.Layout(width='175px',height='46px'))
            minus=W.Button(description=name+'反转',layout=W.Layout(width='175px',height='46px'))
            stop=W.Button(description='STOP',button_style='danger',
                          layout=W.Layout(width='90px',height='46px'))
            plus.on_click(lambda _,a=axis:self.action(a,1))
            minus.on_click(lambda _,a=axis:self.action(a,-1))
            stop.on_click(lambda _,a=axis:self.stop(a))
            info=W.HTML('等待初始化')
            row=W.VBox([W.HTML('<b>'+name+'</b>'),W.HBox([plus,minus,stop]),info])
            row.add_class('mp-row');rows.append(row)
            self.plus[axis]=plus;self.minus[axis]=minus
            self.stop_buttons[axis]=stop;self.row_info[axis]=info
        self.direction=W.Dropdown(description='顺时针对应',
            options=[('请选择（从输出轴正面观察）',None),('原始值增大是顺时针',1),
                     ('原始值减小是顺时针',-1)],value=None,
            layout=W.Layout(width='420px'))
        self.calibrate=W.Button(description='校准试转约1°（原始值增加）',
                                 layout=W.Layout(width='270px'))
        self.pulses=W.BoundedIntText(value=300,min=1,max=1000,description='每次脉冲',
                                     layout=W.Layout(width='220px'))
        self.hz=W.BoundedIntText(value=25,min=1,max=50,description='脉冲频率',
                                 layout=W.Layout(width='220px'))
        self.apply=W.Button(description='应用点动参数')
        self.refresh=W.Button(description='读取舵机状态')
        settings=W.VBox([
            W.HTML('舵机点动角度以上方选择为准，默认约1°；方向需确认。保留原1922–2178窗口。角度按厂家名义换算，未作本机实测标定。'),
            W.HBox([self.calibrate,self.refresh]),self.direction,
            W.HBox([self.pulses,self.hz,self.apply]),
            W.HTML('X/Y累计临时窗口各±1000脉冲。脉冲不是毫米，初始化起点不是机械回零。')])
        self.settings_box=W.Accordion(children=[settings])
        self.settings_box.set_title(0,'点动设置与方向校准')
        self.settings_box.selected_index=0
        self.log=W.HTML('',layout=W.Layout(height='170px',overflow='auto'))
        self.confirm_text=W.HTML('是否将三个电机复位到本次参考位置？')
        yes=W.Button(description='确认复位',button_style='danger')
        no=W.Button(description='取消')
        yes.on_click(self.confirm_reset);no.on_click(lambda _:self.hide_confirm())
        dialog=W.VBox([W.HTML('<h3>是否复位？</h3>'),self.confirm_text,
                       W.HTML('X/Y按记录的脉冲返回本次初始化起点；舵机返回2050。这是开环返回命令，急停和端点限位不提供位置测量，不能证明机械回零。'),W.HBox([no,yes])])
        dialog.add_class('mp-dialog')
        self.modal=W.Box([dialog]);self.modal.add_class('mp-modal')
        self.modal.layout.display='none'
        left=W.VBox([self.reset,self.reference],layout=W.Layout(width='170px'))
        main=W.HBox([left,W.VBox(rows)])
        self.root=W.VBox([W.HTML('<h2>三电机控制面板</h2>'),self.status,main,
                          W.HBox([self.ready,self.init]),self.note,self.settings_box,
                          W.HTML('<b>STOP说明：</b>X/Y停止后续脉冲；舵机取消后续小段并尝试保持当前位置，有通信和执行延迟，不是硬件急停。复位中任一STOP会中止整轮复位。'),
                          self.log,self.modal])
        self.root.add_class('mp-root')
        self.init.on_click(self.initialize)
        self.reset.on_click(self.show_confirm)
        self.calibrate.on_click(lambda _:self.call('calibrate_positive'))
        self.refresh.on_click(lambda _:self.background('recover_servo'))
        self.direction.observe(self.change_direction,names='value')
        self.apply.on_click(self.apply_settings)
        self.ready.observe(lambda _:self.render(),names='value')
        self.timer=None
        if start_timer:
            from tornado.ioloop import PeriodicCallback
            self.timer=PeriodicCallback(self.tick,250)
            self.timer.start()
        self.render()

    def show(self):
        from IPython.display import display,HTML
        display(HTML('''<style>
        .mp-root {max-width:850px;padding:22px;border:1px solid #d5dce5;border-radius:12px;background:#f6f8fb;color:#203047;gap:14px;}
        .mp-root h2 {margin:0 0 8px;font-size:24px;}
        .mp-root .widget-hbox {gap:10px;flex-wrap:wrap;}
        .mp-root .widget-button {border-radius:6px;font-size:14px;}
        .mp-row {padding:12px 16px;margin-bottom:10px;background:white;border:1px solid #dce3ec;border-radius:8px;}
        .mp-row > .widget-html:last-child {min-height:42px;}
        .mp-modal {position:fixed!important;inset:0!important;z-index:10000;background:rgba(20,30,45,.45);align-items:center;justify-content:center;}
        .mp-dialog {width:460px;max-width:90vw;padding:24px;background:white;border-radius:12px;border:1px solid #cdd5df;box-shadow:0 12px 50px #0003;gap:14px;}
        </style>'''))
        display(self.root)

    def message(self,text):
        self.log_lines=(self.log_lines+[time.strftime('%H:%M:%S')+' '+str(text)])[-12:]
        self.log.value='<div style="font:12px monospace;white-space:pre-wrap">'+html.escape('\n'.join(self.log_lines))+'</div>'

    def tick(self):
        if self.closed:return
        for _ in range(100):
            try:kind,data=self.messages.get_nowait()
            except queue.Empty:break
            if kind=='loaded':
                self.controller=data['controller'];self.initializing=False
                self.message(getattr(self, 'connection_message', '初始化完成。记录了本次X/Y起点，无运动。'))
            elif kind=='load_error':
                self.initializing=False;self.message(data['text'])
            elif kind in ('status','error','axis'):
                self.message((data.get('axis','')+' '+data.get('text','')).strip())
        self.render()

    def initialize(self,_=None):
        if self.closed or self.initializing or self.controller:return
        if not self.ready.value:
            self.message('先确认X/Y在本次起始位置');return
        self.initializing=True;self.render()
        # PYNQ device probing/Overlay construction must use the kernel thread's
        # event loop. Do not initialize it in a plain threading.Thread.
        # This short phase has no motion; only later motor jobs are asynchronous.
        try:
            c=self.loader()
            c.callback=lambda kind,data:self.messages.put((kind,data))
            if self.closed:
                c.close()
                return
            self.controller=c
            self.message(getattr(self, 'connection_message', '初始化完成。记录了本次X/Y起点，无运动。'))
        except Exception as exc:
            self.message('初始化失败：'+str(exc))
        finally:
            self.initializing=False
            self.render()

    def call(self,method,*args):
        try:
            if not self.controller:raise PanelFault('先初始化')
            getattr(self.controller,method)(*args)
        except Exception as exc:self.message(str(exc))
        self.render()

    def background(self,method):
        if not self.controller:return
        def job():
            try:getattr(self.controller,method)()
            except Exception as exc:self.messages.put(('error',{'text':str(exc)}))
        threading.Thread(target=job,daemon=True).start()

    def action(self,axis,direction):self.call('jog',axis,direction)
    def stop(self,axis):self.call('stop',axis)

    def change_direction(self,change):
        if change['new'] is not None:self.call('set_direction',change['new'])

    def apply_settings(self,_=None):self.call('settings',int(self.pulses.value),float(self.hz.value))

    def show_confirm(self,_=None):
        if not self.controller:return
        s=self.controller.snapshot()
        self.confirm_text.value='是否复位？当前X/Y命令计数为 '+html.escape(str(s['steps']))+'，舵机将返回参考值2050。'
        self.modal.layout.display='flex'

    def hide_confirm(self):self.modal.layout.display='none'

    def confirm_reset(self,_=None):
        self.hide_confirm();self.call('request_reset')

    def render(self):
        connected=self.controller is not None and self.controller.connected
        s=self.controller.snapshot() if connected else None
        # No repeated widget writes while state is unchanged. Keep log growth
        # inside its own scroll region rather than moving the whole notebook.
        key=(self.initializing,bool(self.ready.value),repr(s))
        if key==self._last_render_key:return
        self._last_render_key=key
        self.init.disabled=connected or self.initializing or not self.ready.value
        self.ready.disabled=connected or self.initializing
        sequence=bool(s and s.get('sequence_reserved',False))
        self.reset.disabled=not connected or sequence or (s and (s['resetting'] or any(s['faults'].values()) or not all(s['step_known'].values())))
        for a in ('servo','x','y'):
            blocked=not connected or sequence or s['busy'][a] or s['resetting'] or bool(s['faults'][a])
            if a=='servo' and connected and s['cw_sign'] is None:blocked=True
            self.plus[a].disabled=blocked;self.minus[a].disabled=blocked
            self.stop_buttons[a].disabled=not connected
        changing=not connected or sequence or s['resetting'] or any(s['busy'].values())
        self.direction.disabled=changing
        self.calibrate.disabled=changing or (connected and bool(s['faults']['servo']))
        self.apply.disabled=changing;self.pulses.disabled=changing;self.hz.disabled=changing
        self.refresh.disabled=changing
        if not connected:
            self.status.value='<b>'+('正在初始化…' if self.initializing else '未初始化')+'</b>'
            return
        self.status.value='<b>'+('复位中' if s['resetting'] else '已连接 · 点击点动')+'</b>'
        self.reference.value='舵机零位：2050<br>X/Y：本次初始化起点'
        angle='方向待校准' if s['angle'] is None else '相对零位约{:+.2f}°（名义）'.format(s['angle'])
        self.row_info['servo'].value=angle+' · 原始值 '+str(s['servo_actual'])+' · 窗口 '+str(s['window'])+(' · 运动中' if s['busy']['servo'] else '')
        if s.get('servo_warning'):
            self.row_info['servo'].value+=' · '+html.escape(s['servo_warning'])
        for a in ('x','y'):
            self.row_info[a].value='累计命令脉冲：{} · 每次{}脉冲'.format(s['steps'][a],s['pulse_step'])+(' · 运动中' if s['busy'][a] else '')
        for a in ('servo','x','y'):
            if s['faults'][a]:self.row_info[a].value+=' · '+html.escape(s['faults'][a])

    def close(self):
        self.closed=True
        if self.timer:self.timer.stop()
        if getattr(self,'load_thread',None):
            self.load_thread.join(timeout=5)
            if self.load_thread.is_alive():raise PanelFault('初始化尚未结束，不能重复建立面板')
        # A completed loader may still be waiting in the UI event queue.
        while True:
            try:kind,data=self.messages.get_nowait()
            except queue.Empty:break
            if kind=='loaded' and self.controller is None:self.controller=data['controller']
        if self.controller:self.controller.close()
        self.root.close()
