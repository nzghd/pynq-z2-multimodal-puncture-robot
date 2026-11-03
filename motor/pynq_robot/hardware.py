"""PYNQ-only drivers for robot_base, no overlay reload and no motion on import."""
import threading
import time
from .control import Rejected, RangeSample
from .overlay import assert_overlay_current, overlay_is_current


class SharedGPIO:
    def __init__(self, mmio):
        self.mmio, self.lock = mmio, threading.RLock()
        self.value = 0
        self.tri = 0xFFFFFFFF
        with self.lock:
            self.mmio.write(4, self.tri)
            self.mmio.write(0, 0)
            # X/Y pulse/dir plus internal heartbeat/arm; sensor stays released.
            self.tri &= ~sum(1 << p for p in (2, 3, 4, 5, 20, 21))
            self.mmio.write(4, self.tri)
        if self.read() >> 24 != 0x52:
            raise Rejected('robot_io revision signature missing; wrong bit/hwh')

    def read(self):
        with self.lock:
            return self.mmio.read(0)

    def put(self, bit, value):
        with self.lock:
            self.value = (self.value & ~(1 << bit)) | (int(bool(value)) << bit)
            self.mmio.write(0, self.value)

    def release(self, bit, released):
        if bit not in (8, 9):
            raise Rejected('Only SDA/SCL can change direction')
        with self.lock:
            self.value &= ~(1 << bit)
            self.mmio.write(0, self.value)
            self.tri = (self.tri | (1 << bit)) if released else (self.tri & ~(1 << bit))
            self.mmio.write(4, self.tri)

    def disable(self):
        with self.lock:
            self.value &= ~((1 << 21) | (1 << 2) | (1 << 4))
            self.mmio.write(0, self.value)


class SoftI2C:
    """Bounded, open-drain AR8/AR9 I2C; shared GPIO shadow prevents clobbering axes."""
    def __init__(self, gpio, delay_s=0.00001, timeout_s=0.05):
        self.g, self.delay, self.timeout = gpio, delay_s, timeout_s
        self.lock = threading.RLock()
        self.g.release(8, True); self.g.release(9, True)

    def sda(self, high):
        self.g.release(8, high)
        time.sleep(self.delay)

    def scl(self, high):
        self.g.release(9, high)
        if high:
            end = time.monotonic()+self.timeout
            while not self.g.read() & (1 << 9):
                if time.monotonic() > end:
                    raise TimeoutError('SCL held low')
                time.sleep(self.delay)
        time.sleep(self.delay)

    def start(self):
        self.sda(True); self.scl(True)
        if not self.g.read() & (1 << 8):
            raise Rejected('SDA held low; check pull-ups/wiring')
        self.sda(False); self.scl(False)

    def stop(self):
        self.scl(False); self.sda(False); self.scl(True); self.sda(True)

    def write_byte(self, value):
        for bit in range(7, -1, -1):
            self.sda(bool(value & (1 << bit))); self.scl(True); self.scl(False)
        self.sda(True); self.scl(True)
        ack = not bool(self.g.read() & (1 << 8))
        self.scl(False)
        if not ack:
            raise Rejected('I2C NACK')

    def read_byte(self, ack):
        self.sda(True)
        value = 0
        for _ in range(8):
            self.scl(True)
            value = (value << 1) | bool(self.g.read() & (1 << 8))
            self.scl(False)
        self.sda(not ack); self.scl(True); self.scl(False); self.sda(True)
        return int(value)

    def transfer(self, data, read_count=0, address=0x29):
        with self.lock:
            try:
                self.start(); self.write_byte(address << 1)
                for value in data:
                    self.write_byte(value)
                if read_count:
                    self.start(); self.write_byte((address << 1) | 1)
                    return bytes(self.read_byte(i < read_count-1) for i in range(read_count))
                return b''
            finally:
                self.stop()


# Configuration 0x002D..0x0087 transcribed from the supplied VL53L1X report.
DEFAULT_CONFIG = bytes.fromhex('''
00 00 00 01 02 00 02 08 00 08 10 01 01 00 00 00
00 FF 00 0F 00 00 00 00 00 20 0B 00 00 02 0A 21
00 00 05 00 00 00 00 C8 00 00 38 FF 01 00 08 00
00 01 CC 0F 01 F1 0D 01 68 00 80 08 B8 00 00 00
00 0F 89 00 00 00 00 00 00 00 01 0F 0D 0E 0E 00
00 02 C7 FF 9B 00 00 00 01 00 00
''')


class VL53L1X:
    def __init__(self, bus):
        self.bus, self.running = bus, False

    def read(self, reg, count=1):
        return int.from_bytes(self.bus.transfer(reg.to_bytes(2, 'big'), count), 'big')

    def write(self, reg, value, count=1):
        self.bus.transfer(reg.to_bytes(2, 'big') + value.to_bytes(count, 'big'))

    def ready(self):
        polarity = 1 if self.read(0x30) & 0x10 else 0
        return (self.read(0x31) & 1) != polarity

    def initialize(self):
        if len(DEFAULT_CONFIG) != 91:
            raise Rejected('VL53L1X configuration length mismatch')
        if self.read(0x10F, 2) != 0xEACC:
            raise Rejected('Expected VL53L1X Model ID 0xEACC')
        self.write(0, 0); time.sleep(0.002); self.write(0, 1)
        end = time.monotonic()+5
        while not self.read(0xE5) & 1:
            if time.monotonic() > end:
                raise TimeoutError('VL53L1X boot timeout')
            time.sleep(0.01)
        for i, value in enumerate(DEFAULT_CONFIG):
            self.write(0x2D+i, value)
        try:
            self.write(0x86, 1); self.write(0x87, 0x40)
            end = time.monotonic()+5
            while not self.ready():
                if time.monotonic() > end:
                    raise TimeoutError('VL53L1X first ranging timeout')
                time.sleep(0.01)
            self.write(0x86, 1); self.write(0x87, 0)
            self.write(8, 9); self.write(0x0B, 0)
            for reg, value in ((0x4B, 0x0A), (0x60, 0x0F), (0x63, 0x0D),
                               (0x69, 0xB8), (0x78, 0x0F), (0x79, 0x0D),
                               (0x7A, 0x0E), (0x7B, 0x0E)):
                self.write(reg, value)
            self.write(0x5E, 0x00AD, 2); self.write(0x61, 0x00C6, 2)
            osc = self.read(0xDE, 2) & 0x3FF
            if not osc:
                raise Rejected('Invalid sensor oscillator calibration')
            self.write(0x6C, int(osc*100*1.075), 4)  # 100 ms period, 50 ms budget
            self.write(0x86, 1); self.write(0x87, 0x40)
            self.running = True
        except BaseException:
            self.close()
            raise

    def poll(self):
        sampled = time.monotonic()
        if not self.running or not self.ready():
            return None
        # Keep raw status; raw 0 is NOT the API's valid status 0.
        raw_status = self.read(0x89) & 0x1F
        mm = self.read(0x96, 2)
        self.write(0x86, 1)
        return RangeSample(sampled, float(mm), raw_status)

    def close(self):
        self.write(0x87, 0)
        self.running = False


def joho_packet(instruction, params=b''):
    body = bytes([1, len(params)+2, instruction]) + params
    return b'\xff\xff' + body + bytes([(~sum(body)) & 255])


def parse_reply(data, count):
    """Return a valid reply or None for a partial/noise-only receive buffer."""
    index = data.find(b'\xff\xf5')
    if index < 0 or len(data) < index+4:
        return None
    size = data[index+3]
    if not 2 <= size <= 16:
        raise Rejected('JOHO invalid response length')
    if len(data) < index+size+4:
        return None
    frame = data[index:index+size+4]
    if frame[2] != 1 or (sum(frame[2:]) & 255) != 255 or frame[4] != 0:
        raise Rejected('JOHO response ID, checksum or servo status error')
    if size-2 != count:
        raise Rejected('JOHO response payload length mismatch')
    return bytes(frame[5:-1])


class JohoUART:
    def __init__(self, mmio, timeout=0.4):
        self.m, self.timeout = mmio, timeout

    def exchange(self, instruction, params, count, optional_ack=False):
        self.m.write(0x0C, 3)
        raw = bytearray()
        deadline = time.monotonic()+self.timeout
        for b in joho_packet(instruction, params):
            while self.m.read(8) & 8:
                if time.monotonic() >= deadline:
                    raise TimeoutError('UART TX timeout; command may be partial')
                time.sleep(0.0001)
            self.m.write(4, b)
        while time.monotonic() < deadline:
            status = self.m.read(8)
            if status & 0xE0:
                raise Rejected('UART hardware error: 0x%02X' % status)
            if status & 1:
                raw.append(self.m.read(0) & 255)
                result = parse_reply(raw, count)
                if result is not None:
                    return result
                if len(raw) > 128:
                    raise Rejected('Excess UART noise')
            else:
                time.sleep(0.0001)
        if optional_ack and not raw:
            return None  # movement may already be in progress; NEVER retransmit
        raise TimeoutError('JOHO no complete valid response')

    def read(self, address, count):
        return int.from_bytes(self.exchange(2, bytes([address, count]), count), 'big')


class PynqDriver:
    """One execution thread owns motion/UART. UI may only call stop()."""
    def __init__(self, overlay, verify_servo=True):
        from pynq import MMIO
        self.overlay = overlay
        self.cancel = threading.Event()
        self.armed = False
        self.hb = 0
        assert_overlay_current(overlay)
        gpio = overlay.ip_dict['robot_gpio']
        uart = overlay.ip_dict['robot_uart']
        expected = {'C_BAUDRATE': 115200, 'C_DATA_BITS': 8, 'C_USE_PARITY': 0,
                    'C_S_AXI_ACLK_FREQ_HZ': 100000000}
        for key, value in expected.items():
            if int(uart['parameters'][key]) != value:
                raise Rejected('Wrong UART HWH parameter: '+key)
        if int(gpio['parameters']['C_GPIO_WIDTH']) != 32:
            raise Rejected('Expected 32-bit robot_gpio')
        self.g = SharedGPIO(MMIO(gpio['phys_addr'], gpio['addr_range']))
        self.uart = JohoUART(MMIO(uart['phys_addr'], uart['addr_range']))
        self.sensor = VL53L1X(SoftI2C(self.g))
        self.stop()
        if verify_servo:
            self.verify_servo()

    def verify_servo(self):
        self._overlay_ok()
        identity = dict(id=self.uart.read(5, 1),mode=self.uart.read(0x1C, 1),
                        baud_code=self.uart.read(0x1E, 1))
        if identity != dict(id=1,mode=1,baud_code=5):
            raise Rejected('Expected servo ID1, position mode1, baud code5')
        return identity

    def read_interlock_bits(self):
        self._overlay_ok()
        return self.g.read()

    def _overlay_ok(self):
        try:
            assert_overlay_current(self.overlay)
        except Rejected:
            self.cancel.set()
            raise

    def read_servo(self):
        self._overlay_ok()
        return self.uart.read(0x38, 2)

    def poll_range(self):
        self._overlay_ok()
        return self.sensor.poll()

    def interlocks_ok(self):
        self._overlay_ok()
        bits = self.g.read()
        required = sum(1 << p for p in (0, 10, 11, 12, 13))
        return bits & required == required and not bits & (1 << 23)

    def heartbeat(self):
        self._overlay_ok()
        if self.armed:
            if self.cancel.is_set():
                raise Rejected('STOP latched')
            self.hb ^= 1
            self.g.put(20, self.hb)
            if not self.g.read() & (1 << 22):
                raise Rejected('Hardware watchdog/interlock gate disabled')

    def arm(self):
        self._overlay_ok()
        self.g.disable()
        if not self.interlocks_ok():
            raise Rejected('Hardware interlock open')
        self.cancel.clear()
        # Arm and heartbeat in one MMIO write; gate sees a fresh edge on arming.
        with self.g.lock:
            self.hb ^= 1
            self.g.value = (self.g.value & ~(1 << 20)) | (self.hb << 20) | (1 << 21)
            self.g.mmio.write(0, self.g.value)
        self.armed = True

    def stop(self):
        self.cancel.set()
        self.armed = False
        # Never write old MMIO into an unrelated overlay.
        if overlay_is_current(self.overlay):
            self.g.disable()

    def _wait(self, seconds, guard):
        end = time.monotonic()+seconds
        while time.monotonic() < end:
            if self.cancel.is_set():
                raise Rejected('STOP latched; already-sent servo motion needs physical stop')
            guard()
            time.sleep(min(0.01, max(0, end-time.monotonic())))

    def move(self, axis, pulses, hz, guard):
        if not self.armed or axis not in ('lateral', 'needle'):
            raise Rejected('Axis command not armed/known')
        if type(pulses) is not int or not 1 <= abs(pulses) <= 20 or not 1 <= hz <= (100 if axis=='lateral' else 50):
            raise Rejected('Unbounded pulse request')
        pin = 2 if axis == 'lateral' else 4
        guard()
        self.g.put(pin+1, pulses > 0)
        self._wait(0.01, guard)
        try:
            for _ in range(abs(pulses)):
                guard()
                if self.cancel.is_set():
                    raise Rejected('STOP latched')
                self.g.put(pin, 1)
                time.sleep(0.005)
                self.g.put(pin, 0)
                self._wait(max(0.001, 1.0/hz-0.005), guard)
        finally:
            if overlay_is_current(self.overlay):
                self.g.put(pin, 0)

    def servo_to(self, raw, duration_ms, guard):
        if not self.armed:
            raise Rejected('Servo not armed')
        guard()
        if self.uart.read(0x1C, 1) != 1:
            raise Rejected('Servo no longer in position mode')
        lower, upper = self.uart.read(9, 2), self.uart.read(0x0B, 2)
        if not lower <= raw <= upper:
            raise Rejected('Servo hardware position limit exceeded')
        start = time.monotonic()
        self.uart.exchange(3, b'\x2a'+raw.to_bytes(2, 'big')+duration_ms.to_bytes(2, 'big'), 0, optional_ack=True)
        self._wait(max(0, start+duration_ms/1000+0.2-time.monotonic()), guard)
        return self.read_servo()

    def close(self):
        self.stop()
        if overlay_is_current(self.overlay) and self.sensor.running:
            self.sensor.close()
