"""Single command worker and latest-frame camera worker, for Jupyter."""
import json
import queue
import sys
import threading
import time
from pathlib import Path
from .control import Controller, Rejected, VisionSample
from .simulation import SimDriver, config as sim_config, samples
from .overlay import assert_overlay_current

ROOT = Path(__file__).resolve().parents[1]


class Journal:
    def __init__(self, directory):
        Path(directory).mkdir(parents=True, exist_ok=True)
        self.path = Path(directory)/('robot_%s_%s.jsonl' % (time.strftime('%Y%m%d_%H%M%S'), time.time_ns()))
        self.file = self.path.open('x', encoding='utf-8')
        self.lock = threading.Lock()
    def __call__(self, event, **data):
        with self.lock:
            self.file.write(json.dumps({'event': event, **data}, ensure_ascii=False, allow_nan=False)+'\n')
            self.file.flush()
    def close(self): self.file.close()


class VisionWorker:
    def __init__(self, overlay, controller, backend_dir, display=True, device='/dev/video0'):
        sys.path.insert(0, str(ROOT/'vendor'))
        import pynq_vision as v
        import fcntl
        self.v = v
        self.camera_lock = v.open_lock('/tmp/pynq_fast_v3_camera.lock')
        fcntl.flock(self.camera_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.camera = v.Camera(device)
        self.processor = v.Processor('turbo')
        self.overlay, self.controller = overlay, controller
        self.backend_dir, self.display = backend_dir, display
        self.latest, self.error = None, None
        self.hdmi = None
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run, name='robot-vision', daemon=True)

    def run(self):
        try:
            if self.display:
                self.hdmi = self.v.Hdmi(self.overlay, self.backend_dir)
            self.camera.thread.start()
            sequence = -1
            started = time.monotonic()
            while not self.stop.is_set():
                item = self.camera.get()
                if item is None:
                    if time.monotonic()-started > 20:
                        raise TimeoutError('No camera frame')
                    self.stop.wait(0.01); continue
                seq, captured, frame = item
                if seq == sequence:
                    self.stop.wait(0.01); continue
                sequence = seq
                ui, info = self.processor.process(frame)
                self.latest = VisionSample(seq, captured, info['target_uv'], info['tracker'],
                    info['tracking_score'], (info['frame_width'], info['frame_height']),
                    info['gray_mean'] >= 12 and info['gray_std'] >= 3)
                ui[550:] = 10
                state = self.controller.status()
                self.v.label(ui, 'PHANTOM DEMO | '+state['state'], (12, 572), 0.6)
                self.v.label(ui, state['reason'][:110], (12, 594), 0.45)
                if self.hdmi:
                    assert_overlay_current(self.overlay)
                    self.hdmi.write(ui)
        except BaseException as exc:
            self.error = str(exc)
            self.latest = VisionSample(0, time.monotonic(), None, 'INVALID', 0, (640, 480), False)
        finally:
            if self.camera.thread.ident:
                self.camera.close()
            if self.hdmi:
                self.hdmi.close()

    def close(self):
        self.stop.set()
        if self.thread.ident:
            self.thread.join(3)
        if self.thread.is_alive() or self.camera.thread.is_alive():
            raise Rejected('Vision worker still exiting; retain resource locks')
        self.camera_lock.close()


class Application:
    """Construct once. Live mode requires an already loaded integration overlay."""
    def __init__(self, mode='simulation', config_path=None, overlay=None, display=True,
                 backend_dir='/home/xilinx/jupyter_notebooks/HDMI_Display_Test/native_waveshare'):
        self.mode = mode
        if mode not in ('simulation', 'live'):
            raise ValueError('mode must be simulation or live')
        self.journal = Journal(ROOT/'logs')
        self.vision_worker = None
        self.resource_lock = None
        self.driver = None
        self.closed = False
        self.last_message = ''
        self.sequence = 0
        self.last_sensor_poll = -1.0
        self.commands = queue.Queue(maxsize=1)
        self.shutdown = threading.Event()
        try:
            if mode == 'simulation':
                cfg = sim_config()
                self.driver = SimDriver()
            else:
                import fcntl
                from .hardware import PynqDriver
                self.resource_lock = open('/tmp/pynq_robot_integration.lock', 'a+')
                fcntl.flock(self.resource_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if config_path is None or overlay is None:
                    raise Rejected('Live mode needs configuration and the single shared overlay')
                cfg = json.loads(Path(config_path).read_text(encoding='utf-8'))
                if cfg.get('calibration', {}).get('record') == 'SYNTHETIC SIMULATION ONLY':
                    raise Rejected('Simulation scales cannot be loaded in live mode')
                self.driver = PynqDriver(overlay)
                self.driver.sensor.initialize()  # zero motor outputs; continuous ranging still needs acceptance
            self.controller = Controller(self.driver, cfg, log=self.journal)
            if mode == 'live':
                self.vision_worker = VisionWorker(overlay, self.controller, backend_dir, display)
                self.vision_worker.thread.start()
            self.controller.refresh = self.refresh_inputs
            self.thread = threading.Thread(target=self.run, name='robot-controller', daemon=True)
            self.thread.start()
            self.journal('session_started', mode=mode, configuration=cfg)
        except BaseException:
            if self.driver:
                self.driver.stop()
            if self.vision_worker:
                self.vision_worker.close()
            if self.resource_lock:
                self.resource_lock.close()
            self.journal.close()
            raise

    def refresh_inputs(self):
        now = time.monotonic()
        if self.mode == 'simulation':
            if now-self.last_sensor_poll >= 0.2:
                self.sequence += 1
                self.controller.observe(*samples(now, self.sequence))
                self.last_sensor_poll = now
        else:
            if self.vision_worker.latest is not None:
                self.controller.observe(vision=self.vision_worker.latest)
            if now-self.last_sensor_poll >= 0.05:
                self.last_sensor_poll = now
                distance = self.driver.poll_range()
                if distance is not None:
                    self.controller.observe(distance=distance)

    def submit(self, command, token=None):
        if command not in ('reference', 'align', 'confirm', 'retract'):
            raise Rejected('Unknown command')
        if self.closed or self.shutdown.is_set():
            raise Rejected('Application closed')
        try:
            self.commands.put_nowait((command, token))
        except queue.Full:
            raise Rejected('An action is already pending; do not repeat it')

    def stop(self):
        self.controller.request_stop()
        try:
            self.commands.get_nowait()
        except queue.Empty:
            pass

    def run(self):
        try:
            while not self.shutdown.is_set():
                try:
                    self.refresh_inputs()
                    try:
                        cmd, token = self.commands.get_nowait()
                    except queue.Empty:
                        cmd = None
                    if cmd == 'reference': self.controller.declare_origin()
                    elif cmd == 'align': self.controller.start_alignment()
                    elif cmd == 'confirm': self.controller.confirm(token)
                    elif cmd == 'retract': self.controller.retract()
                    self.controller.tick()
                    self.last_message = self.controller.reason
                except Exception as exc:
                    self.last_message = str(exc)
                    self.journal('action_or_input_error', message=str(exc))
                    if self.controller.state not in ('IDLE', 'READY', 'FAULT', 'COMPLETE'):
                        self.controller.fault(exc)
                self.shutdown.wait(0.02)
        finally:
            self.driver.stop()

    def snapshot(self):
        result = self.controller.status()
        d, v = self.controller.distance, self.controller.vision
        result.update(mode=self.mode, message=self.last_message,
                      distance=None if d is None else {'mm': d.mm, 'raw_status': d.raw_status,
                                                      'age_s': time.monotonic()-d.sampled},
                      vision=None if v is None else {'sequence': v.sequence, 'uv': v.uv,
                                                    'state': v.tracker, 'age_s': time.monotonic()-v.captured},
                      vision_error=None if self.vision_worker is None else self.vision_worker.error,
                      journal=str(self.journal.path))
        return result

    def close(self):
        if self.closed: return
        self.stop()
        self.shutdown.set()
        self.thread.join(3)
        if self.thread.is_alive():
            raise Rejected('Controller still stopping; keep lock and use physical stop if needed')
        if self.vision_worker:
            self.vision_worker.close()
        self.driver.close()
        if self.resource_lock:
            self.resource_lock.close()
        self.journal('session_closed', mode=self.mode)
        self.journal.close()
        self.closed = True


def panel(app):
    """No automatic real motion. Confirmation uses the plan last shown to the operator."""
    import html
    import ipywidgets as w
    from IPython.display import display
    status = w.HTML()
    seen_token = [None]
    def refresh(_=None):
        state = app.snapshot()
        seen_token[0] = state.get('confirmation_token')
        status.value = '<pre>'+html.escape(json.dumps(state, ensure_ascii=False, indent=2))+'</pre>'
    def action(command):
        def callback(_):
            try:
                app.submit(command, seen_token[0] if command == 'confirm' else None)
            except Exception as exc:
                app.last_message = str(exc)
            refresh()
        return callback
    buttons = []
    for title, cmd in [('已检查并置于回撤参考姿态', 'reference'), ('设角并自动横向对准', 'align'),
                       ('确认当前模型行程', 'confirm'), ('沿进针轴回撤', 'retract')]:
        button = w.Button(description=title, layout=w.Layout(width='230px'))
        button.on_click(action(cmd)); buttons.append(button)
    stop = w.Button(description='STOP 停止后续动作', button_style='danger')
    stop.on_click(lambda _: (app.stop(), refresh()))
    refresh_button = w.Button(description='刷新状态和待确认方案')
    refresh_button.on_click(refresh)
    close = w.Button(description='结束并释放相机/HDMI')
    def finish(_):
        try: app.close()
        except Exception as exc: app.last_message = str(exc)
        refresh()
    close.on_click(finish)
    display(w.VBox([w.HTML('<b>'+('仿真模式：没有连接硬件' if app.mode == 'simulation' else '模型台架模式：软件 STOP 不能撤回已发送的舵机指令')+'</b>'),
                    w.HBox(buttons[:2]), w.HBox(buttons[2:]), w.HBox([stop, refresh_button, close]), status]))
    refresh()
