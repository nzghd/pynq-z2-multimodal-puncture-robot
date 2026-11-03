"""Exercise real JOHO packets with the slow-check/inter-byte-gap failure."""
from collections import deque
import unittest

from pynq_robot.control import Rejected
from pynq_robot.motor_support import CheckedMMIO
from pynq_robot.panel_v15.servo import JOHoServo, ServoCommunicationError


class GapSensitiveUART:
    def __init__(self):
        self.now = 0.0
        self.last_tx = None
        self.tx = bytearray()
        self.rx = deque()
        self.checked = 0
        self.changed = False
        self.write_count = 0

    def current(self):
        self.checked += 1
        self.now += 0.003  # Measured board-scale metadata check overhead.
        if self.changed:
            raise Rejected('overlay changed')

    def read(self, address):
        if address == 8:
            return int(bool(self.rx))
        if address == 0:
            return self.rx.popleft()
        raise AssertionError(address)

    def write(self, address, value):
        self.write_count += 1
        if address == 12:
            self.rx.clear()
            self.tx.clear()
            self.last_tx = None
            return
        if address != 4:
            raise AssertionError(address)
        if self.last_tx is not None and self.now-self.last_tx > 0.001:
            self.tx.clear()
        self.last_tx = self.now
        self.tx.append(value)
        if len(self.tx) >= 4 and len(self.tx) == self.tx[3]+4:
            packet = bytes(self.tx)
            self.tx.clear()
            if packet[:2] != b'\xff\xff' or sum(packet[2:]) & 255 != 255:
                return
            # A real read-ID request, never a movement packet.
            if packet[4:7] != bytes([2, 5, 1]):
                raise AssertionError('Unexpected command in read-only test')
            self.rx.extend(bytes([255, 245, 1, 3, 0, 1, 250]))


class CheckedUARTTests(unittest.TestCase):
    def test_byte_level_file_checks_break_the_original_packet_sequence(self):
        uart = GapSensitiveUART()
        wrapped = CheckedMMIO(uart, uart.current)
        servo = JOHoServo(mmio=wrapped, timeout=0.05)
        with self.assertRaises(ServoCommunicationError):
            servo.read_id()

    def test_transaction_preserves_real_packet_and_checks_both_boundaries(self):
        from pynq_robot.motor_support import CheckedPanelServo
        uart = GapSensitiveUART()
        servo = CheckedPanelServo(mmio=CheckedMMIO(uart, uart.current), timeout=0.05)
        self.assertEqual(servo.read_id(), 1)
        self.assertEqual(uart.checked, 2)

    def test_stale_overlay_rejected_before_any_uart_write(self):
        from pynq_robot.motor_support import CheckedPanelServo
        uart = GapSensitiveUART()
        uart.changed = True
        servo = CheckedPanelServo(mmio=CheckedMMIO(uart, uart.current), timeout=0.05)
        with self.assertRaises(Rejected):
            servo.read_id()
        self.assertEqual(uart.write_count, 0)

    def test_change_during_transaction_is_not_reported_as_success(self):
        from pynq_robot.motor_support import CheckedPanelServo
        uart = GapSensitiveUART()
        read = uart.read
        def replacing_read(address):
            value = read(address)
            if address == 0:
                uart.changed = True
            return value
        uart.read = replacing_read
        wrapped = CheckedMMIO(uart, uart.current)
        servo = CheckedPanelServo(mmio=wrapped, timeout=0.05)
        with self.assertRaises(Rejected):
            servo.read_id()
        count = uart.write_count
        with self.assertRaises(Rejected):
            wrapped.write(4, 255)
        self.assertEqual(uart.write_count, count)


if __name__ == '__main__':
    unittest.main()
