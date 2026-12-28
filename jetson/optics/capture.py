"""只处理 USB 和 CSI 相机，沿用已验证的双路采集实现。"""
import threading,copy,time,cv2
from pathlib import Path
from collections import deque
def usb_inventory():
    """Read sysfs only; no device opened, no subprocess, no serial access."""
    entries = []
    for node in sorted(Path('/sys/class/video4linux').glob('video*')):
        resolved = (node/'device').resolve()
        identity = None
        for parent in [resolved]+list(resolved.parents):
            if (parent/'idVendor').exists() and (parent/'idProduct').exists():
                identity = ((parent/'idVendor').read_text().strip()+':'+
                            (parent/'idProduct').read_text().strip())
                break
        device = '/dev/'+node.name
        aliases = [str(p) for p in Path('/dev/v4l/by-id').glob('*') if str(p.resolve()) == device]
        entries.append(dict(device=device, name=(node/'name').read_text().strip(),
                            usb_id=identity, by_id=aliases))
    return entries


def csi_pipeline(cfg):
    return ('nvarguscamerasrc sensor-id={sensor_id} ! '
            'video/x-raw(memory:NVMM),width=(int){width},height=(int){height},'
            'framerate=(fraction){fps}/1 ! nvvidconv flip-method={flip} ! '
            'video/x-raw,format=(string)BGRx ! videoconvert ! '
            'video/x-raw,format=(string)BGR ! appsink drop=1 max-buffers=1 sync=false').format(**cfg)


class CameraStream:
    def __init__(self, name, cfg):
        self.name, self.cfg = name, copy.deepcopy(cfg)
        self.stop_event, self.lock = threading.Event(), threading.Lock()
        self.latest, self.error, self.report = None, None, {}
        self.times = deque(maxlen=30)
        self.thread = threading.Thread(target=self.run, name='vision-capture-'+name, daemon=True)

    def snapshot(self):
        with self.lock:
            fps = (len(self.times)-1)/(self.times[-1]-self.times[0]) if len(self.times)>1 else 0.0
            return self.latest, dict(error=self.error, capture_fps=fps, report=copy.deepcopy(self.report))

    def run(self):
        cap = None
        try:
            cfg = self.cfg
            if self.name == 'csi':
                cap = cv2.VideoCapture(csi_pipeline(cfg), cv2.CAP_GSTREAMER)
            else:
                cap = cv2.VideoCapture(cfg['device'], cv2.CAP_V4L2)
                set_results = {}
                for key,value in [(cv2.CAP_PROP_FOURCC,cv2.VideoWriter_fourcc(*'MJPG')),
                                  (cv2.CAP_PROP_FRAME_WIDTH,cfg['width']),
                                  (cv2.CAP_PROP_FRAME_HEIGHT,cfg['height']),
                                  (cv2.CAP_PROP_FPS,cfg['fps']), (cv2.CAP_PROP_BUFFERSIZE,1)]:
                    set_results[str(key)] = bool(cap.set(key,value))
                self.report['set_accepted'] = set_results
            if not cap.isOpened():
                raise RuntimeError('Cannot open '+self.name+' camera')
            fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
            with self.lock:
                self.report.update(requested=cfg, driver_width=cap.get(cv2.CAP_PROP_FRAME_WIDTH),
                                   driver_height=cap.get(cv2.CAP_PROP_FRAME_HEIGHT),
                                   driver_fps=cap.get(cv2.CAP_PROP_FPS),
                                   driver_fourcc=''.join(chr((fourcc >> 8*i)&255) for i in range(4)))
            sequence = 0
            while not self.stop_event.is_set():
                ok, frame = cap.read()
                delivered = time.monotonic()  # delivery time, NOT exposure/synchronization time
                if not ok or frame is None:
                    raise RuntimeError('Camera read failed: '+self.name)
                sequence += 1
                with self.lock:
                    self.latest = (sequence,delivered,frame)
                    self.times.append(delivered)
                    self.report['actual_shape'] = list(frame.shape)
        except Exception as exc:
            with self.lock:
                self.error = str(exc)
                self.latest = None
        finally:
            if cap is not None:
                cap.release()

