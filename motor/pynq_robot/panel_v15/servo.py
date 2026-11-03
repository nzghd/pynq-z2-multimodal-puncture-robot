"""PYNQ-Z2 AR1/AR0 JOHO UART driver, 115200 baud.

Refactored from the live-tested notebook on 2026-10-28. This packaged class
has offline tests; validate it with read-only calls before the first move.
No motion, mode change, torque change, or EEPROM write occurs on import.
Positions are raw units, not degrees. Use only one owner of this UART.
"""
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
import time


class ServoError(RuntimeError):
    pass


class ServoCommunicationError(ServoError):
    pass


@dataclass(frozen=True)
class MoveResult:
    start: int
    target: int
    actual: int
    error: int
    duration_ms: int
    write_acknowledged: bool


def make_packet(servo_id, instruction, params=()):
    if type(servo_id) is not int or not 1 <= servo_id <= 250:
        raise ValueError("Use an individual servo ID from 1 to 250")
    params = bytes(params)
    if len(params) > 253:
        raise ValueError("Too many parameters")
    body = bytes([servo_id, len(params) + 2, instruction]) + params
    return b"\xff\xff" + body + bytes([(~sum(body)) & 0xFF])


def parse_reply(raw, servo_id, expected_count):
    """Return (payload, status), or None for an incomplete/invalid stream.

    Accept only FF F5 replies with matching ID, length, and checksum.
    TX echo (FF FF), leading noise and corrupt frames are never accepted.
    """
    raw = bytes(raw)
    for pos in range(max(0, len(raw) - 1)):
        if raw[pos:pos + 2] != b"\xff\xf5" or len(raw) - pos < 4:
            continue
        length = raw[pos + 3]
        end = pos + length + 4
        if length != expected_count + 2 or end > len(raw):
            continue
        frame = raw[pos:end]
        if frame[2] != servo_id:
            continue
        if ((~sum(frame[2:-1])) & 0xFF) != frame[-1]:
            continue
        return frame[5:-1], frame[4]
    return None


class JOHoServo:
    """One serialized UART session. Default movement cap: 512 raw units.

    software_limits is an optional (low, high) mechanical working window.
    Hardware limits do not prevent collisions with external mechanisms.
    mmio is a test-injection argument; normal callers should omit it.
    """

    def __init__(self, bitfile="servo_uart115200.bit", servo_id=1,
                 timeout=0.5, software_limits=None, max_relative_step=512,
                 min_duration_ms=1000, mmio=None):
        make_packet(servo_id, 1)
        if not 0.05 <= timeout <= 5:
            raise ValueError("timeout must be between 0.05 and 5 seconds")
        if type(max_relative_step) is not int or not 1 <= max_relative_step <= 4095:
            raise ValueError("max_relative_step must be an integer in 1..4095")
        if type(min_duration_ms) is not int or not 1 <= min_duration_ms <= 65535:
            raise ValueError("min_duration_ms must be an integer in 1..65535")
        if software_limits is not None:
            if (len(software_limits) != 2 or
                any(type(v) is not int for v in software_limits) or
                not 0 <= software_limits[0] <= software_limits[1] <= 4095):
                raise ValueError("software_limits must be (low, high) in 0..4095")
            software_limits = tuple(software_limits)
        self.servo_id = servo_id
        self.timeout = timeout
        self.software_limits = software_limits
        self.max_relative_step = max_relative_step
        self.min_duration_ms = min_duration_ms
        self._lock = RLock()
        self.overlay = None
        if mmio is None:
            path = Path(bitfile).resolve()
            if not path.is_file() or not path.with_suffix(".hwh").is_file():
                raise FileNotFoundError("Matching .bit and .hwh files are required")
            from pynq import Overlay, MMIO
            # Inspect metadata before downloading the bitstream.
            self.overlay = Overlay(str(path), download=False)
            info = self.overlay.ip_dict["axi_uartlite_0"]
            params = info["parameters"]
            for key, expected in (("C_BAUDRATE", 115200),
                                  ("C_DATA_BITS", 8), ("C_USE_PARITY", 0),
                                  ("C_S_AXI_ACLK_FREQ_HZ", 100000000)):
                if int(float(params[key])) != expected:
                    raise ServoError(f"Unexpected hardware parameter: {key}")
            if info["phys_addr"] != 0x42C00000:
                raise ServoError("Unexpected UART address; use the supplied overlay")
            self.overlay.download()
            mmio = MMIO(info["phys_addr"], info["addr_range"])
        self.mmio = mmio

    def _exchange(self, instruction, params=(), expected_count=0, optional=False):
        with self._lock:
            packet = make_packet(self.servo_id, instruction, params)
            raw = bytearray()
            errors = 0
            self.mmio.write(0x0C, 0x03)
            time.sleep(0.001)

            def drain():
                nonlocal errors
                for _ in range(256):
                    status = self.mmio.read(0x08)
                    errors |= status & 0xE0
                    if errors:
                        raise ServoCommunicationError(f"UART error flags: 0x{errors:02X}")
                    if not status & 0x01:
                        return status
                    raw.append(self.mmio.read(0x00) & 0xFF)
                raise ServoCommunicationError("Unexpected continuous RX stream")

            deadline = time.monotonic() + self.timeout
            for value in packet:
                while drain() & 0x08:
                    if time.monotonic() >= deadline:
                        raise ServoCommunicationError("TX timeout; do not retry motion automatically")
                    time.sleep(0.0001)
                self.mmio.write(0x04, value)
            deadline = time.monotonic() + self.timeout
            while time.monotonic() < deadline:
                drain()
                if errors:
                    raise ServoCommunicationError(f"UART error flags: 0x{errors:02X}")
                reply = parse_reply(raw, self.servo_id, expected_count)
                if reply is not None:
                    payload, status = reply
                    if status:
                        raise ServoError(f"Servo protection/status flags: 0x{status:02X}")
                    return payload
                time.sleep(0.0001)
            if optional and not raw:
                return None
            raise ServoCommunicationError(
                "No valid reply (timeout/checksum/ID/length). RX=" + raw.hex(" ") +
                "; a sent motion command may already be executing")

    def ping(self):
        self._exchange(0x01)
        return True

    def read_register(self, address, count):
        # Keep replies within the 16-byte hardware FIFO in ordinary use.
        if type(address) is not int or not 0 <= address <= 255:
            raise ValueError("Invalid address")
        if type(count) is not int or not 1 <= count <= 10 or address + count > 256:
            raise ValueError("Read count must be 1..10 and stay within address space")
        return self._exchange(0x02, [address, count], expected_count=count)

    def read_id(self):
        value = self.read_register(0x05, 1)[0]
        if value != self.servo_id:
            raise ServoError("ID register differs from requested ID")
        return value

    def read_mode(self):
        return self.read_register(0x1C, 1)[0]

    def read_position(self):
        value = int.from_bytes(self.read_register(0x38, 2), "big")
        if not 0 <= value <= 4095:
            raise ServoError("Position outside expected raw range")
        return value

    def read_limits(self):
        data = self.read_register(0x09, 4)
        low, high = int.from_bytes(data[:2], "big"), int.from_bytes(data[2:], "big")
        if not 0 <= low <= high <= 4095:
            raise ServoError("Invalid servo position limits")
        if self.software_limits is not None:
            low = max(low, self.software_limits[0])
            high = min(high, self.software_limits[1])
            if low > high:
                raise ServoError("Software and servo limits do not overlap")
        return low, high

    def snapshot(self):
        with self._lock:
            return {"id": self.read_id(), "mode": self.read_mode(),
                    "position_raw": self.read_position(), "limits_raw": self.read_limits(),
                    "baudrate": 115200}

    def _move(self, current, target, duration_ms):
        if type(target) is not int or type(duration_ms) is not int:
            raise ValueError("target and duration_ms must be integers")
        if not self.min_duration_ms <= duration_ms <= 65535:
            raise ValueError("duration_ms is outside configured timing limits")
        if abs(target - current) > self.max_relative_step:
            raise ValueError("Move exceeds configured single-move distance cap")
        low, high = self.read_limits()
        if not low <= current <= high:
            raise ServoError("Current position is outside the working window")
        if not low <= target <= high:
            raise ValueError(f"Target {target} outside allowed range {low}..{high}")
        if self.read_mode() != 1:
            raise ServoError("Position mode is required; mode was not changed")
        params = bytes([0x2A]) + target.to_bytes(2, "big") + duration_ms.to_bytes(2, "big")
        ack = self._exchange(0x03, params, optional=True)
        # No automatic retry: a missing acknowledgement does not mean no motion.
        time.sleep(duration_ms / 1000 + 0.3)
        actual = self.read_position()
        return MoveResult(current, target, actual, actual - target,
                          duration_ms, ack is not None)

    def move_relative(self, offset=32, duration_ms=3000):
        if type(offset) is not int:
            raise ValueError("offset must be an integer")
        with self._lock:
            current = self.read_position()
            return self._move(current, current + offset, duration_ms)

    def move_to(self, target, duration_ms=3000):
        with self._lock:
            return self._move(self.read_position(), target, duration_ms)
