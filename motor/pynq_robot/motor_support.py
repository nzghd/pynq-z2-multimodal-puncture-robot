import threading
from contextlib import contextmanager
from .hardware import SharedGPIO
from .panel_v15.core import PanelFault
from .panel_v15.servo import JOHoServo


class CheckedMMIO:
    def __init__(self, mmio, current):
        self.mmio, self.current = mmio, current
        self.lock = threading.RLock()
        self.local = threading.local()

    @contextmanager
    def transaction(self):
        """Check a bounded serial exchange before and after its byte stream.

        Filesystem work between UART bytes changes the original protocol timing.
        The original exchange still enforces its timeout and frame validation.
        A firmware change during the exchange rejects its result; no retry or
        subsequent target is sent. FPGA maintenance requires this session closed.
        """
        with self.lock:
            depth = getattr(self.local, 'depth', 0)
            if depth == 0:
                self.current()
            self.local.depth = depth+1
            try:
                yield
            finally:
                self.local.depth = depth
                if depth == 0:
                    self.current()

    def read(self, address):
        with self.lock:
            if not getattr(self.local, 'depth', 0):
                self.current()
            return self.mmio.read(address)

    def write(self, address, value):
        with self.lock:
            if not getattr(self.local, 'depth', 0):
                self.current()
            self.mmio.write(address, value)


class CheckedPanelServo(JOHoServo):
    """Unmodified report protocol, guarded at complete exchange boundaries."""
    def _exchange(self, *args, **kwargs):
        # Match JOHoServo's lock order for nested calls from snapshot().
        with self._lock, self.mmio.transaction():
            return super()._exchange(*args, **kwargs)


class SimMMIO:
    """Explicit software model of the shared GPIO; never used for live mode."""
    def __init__(self):
        self.value, self.tri = 0, 0xFFFFFFFF
        self.healthy = True
        self.rises = {2: 0, 4: 0}
    def write(self, offset, value):
        if offset == 4:
            self.tri = value
        elif offset == 0:
            for bit in self.rises:
                if value & (1 << bit) and not self.value & (1 << bit):
                    self.rises[bit] += 1
            self.value = value
    def read(self, offset):
        if offset == 4:
            return self.tri
        healthy = sum(1 << p for p in (0, 10, 11, 12, 13)) if self.healthy else 0
        permit = (1 << 22) if self.healthy and self.value & (1 << 21) else 0
        return (0x52 << 24) | healthy | permit | (self.value & 0x3C) | (self.tri & 0x300)


class SimPanelDriver:
    def __init__(self):
        self.mmio = SimMMIO()
        self.g = SharedGPIO(self.mmio)
        self.armed = False
    def interlocks_ok(self):
        return self.mmio.healthy
    def arm(self):
        if not self.interlocks_ok():
            raise PanelFault('模拟联锁断开')
        self.g.put(21, 1)
        self.armed = True
    def heartbeat(self):
        if not self.armed or not self.interlocks_ok():
            raise PanelFault('模拟联锁停止')
    def stop(self):
        self.armed = False
        self.g.disable()
    def close(self):
        self.stop()


class SimServo:
    def __init__(self, position=2050):
        self.position = position
        self.software_limits = (1922, 2178)
        self._lock = threading.RLock()
        self.commands = []
    def snapshot(self):
        return dict(id=1, mode=1, position_raw=self.position, limits_raw=(100, 4000), baudrate=115200)
    def read_position(self):
        return self.position
    def read_mode(self):
        return 1
    def _exchange(self, instruction, params, optional=False):
        if instruction != 3 or len(params) != 5 or params[0] != 0x2A:
            raise AssertionError('Unexpected simulated servo instruction')
        target = int.from_bytes(params[1:3], 'big')
        self.commands.append(dict(target=target, duration=int.from_bytes(params[3:5], 'big')))
        self.position = target
        return b''
