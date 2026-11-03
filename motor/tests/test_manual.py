import threading
import time
import unittest
from pynq_robot.control import Rejected
from pynq_robot.manual import ManualController,ManualSimDriver,ManualApplication,estimate_axis
from pynq_robot.simulation import FakeClock


class ManualMotion(unittest.TestCase):
    def setUp(self):
        self.driver=ManualSimDriver()
        self.clock=FakeClock()
        self.c=ManualController(self.driver,self.clock)
    def authorize(self): self.c.authorize(True,self.c.generation)

    def test_default_rejects_jog_and_does_not_arm(self):
        with self.assertRaises(Rejected): self.c.jog('lateral',1,5,self.c.generation)
        self.assertFalse(self.driver.enabled)
        self.assertFalse(self.driver.moves)

    def test_jog_records_raw_pulses_and_disarms(self):
        self.authorize()
        self.c.jog('lateral',5,5,self.c.generation)
        self.assertEqual(self.driver.counts['lateral'],5)
        self.assertEqual(self.c.counts['lateral'],5)
        self.assertFalse(self.driver.enabled)

    def test_stop_cancels_queued_jog_even_after_reauthorization(self):
        self.authorize(); stale=self.c.generation
        self.c.stop(); self.authorize()
        with self.assertRaises(Rejected): self.c.jog('needle',1,5,stale)
        self.assertFalse(self.driver.moves)

    def test_stop_cancels_pending_authorization(self):
        stale=self.c.generation
        self.c.stop()
        with self.assertRaises(Rejected): self.c.authorize(True,stale)
        self.assertFalse(self.c.ready)

    def test_stop_mid_pulse_locks_and_keeps_conservative_budget(self):
        self.authorize()
        self.driver.on_pulse=self.c.stop
        with self.assertRaises(Rejected): self.c.jog('needle',5,5,self.c.generation)
        self.assertEqual(self.driver.counts['needle'],1)
        self.assertEqual(self.c.budget_used['needle'],5)
        self.assertFalse(self.c.counts_certain)
        self.assertFalse(self.driver.enabled)

    def test_interlock_fault_rejects_before_pulse(self):
        self.authorize(); self.driver.healthy=False
        with self.assertRaises(Rejected): self.c.jog('lateral',1,5,self.c.generation)
        self.assertFalse(self.driver.moves)

    def test_expired_authorization_rejects(self):
        self.authorize(); self.clock.advance(121)
        with self.assertRaises(Rejected): self.c.jog('lateral',1,5,self.c.generation)

    def test_per_command_and_per_session_bounds(self):
        self.authorize()
        for pulses in (0,101,-101,True):
            with self.assertRaises(Rejected): self.c.jog('lateral',pulses,5,self.c.generation)
        for _ in range(20): self.c.jog('lateral',20,20,self.c.generation)
        with self.assertRaises(Rejected): self.c.jog('lateral',1,5,self.c.generation)
        self.assertEqual(self.driver.counts['lateral'],400)

    def test_requested_x100hz_keeps_existing_counts_and_y_limit(self):
        self.authorize()
        self.c.budget_used['lateral']=175
        self.c.counts['lateral']=147
        self.c.jog('lateral',100,100,self.c.generation)
        self.assertEqual(self.c.budget_used['lateral'],275)
        self.assertEqual(self.c.counts['lateral'],247)
        self.c.jog('lateral',100,100,self.c.generation)
        self.assertEqual(self.c.budget_used['lateral'],375)
        with self.assertRaises(Rejected): self.c.jog('lateral',100,100,self.c.generation)
        with self.assertRaises(Rejected): self.c.jog('needle',1,100,self.c.generation)
        with self.assertRaises(Rejected): self.c.jog('lateral',1,101,self.c.generation)

    def test_driver_accepts_x100hz_without_expanding_needle_rate(self):
        from unittest.mock import Mock,patch
        from pynq_robot.hardware import PynqDriver
        driver=PynqDriver.__new__(PynqDriver)
        driver.armed=True
        driver.cancel=threading.Event()
        driver.g=Mock()
        driver.overlay=object()
        driver._wait=lambda seconds,guard: guard()
        with patch('pynq_robot.hardware.time.sleep'),patch('pynq_robot.hardware.overlay_is_current',return_value=True):
            driver.move('lateral',20,100,lambda:None)
            self.assertEqual(sum(call.args==(2,1) for call in driver.g.put.call_args_list),20)
            self.assertEqual(driver.g.put.call_args_list[-1].args,(2,0))
            with self.assertRaises(Rejected): driver.move('needle',1,100,lambda:None)

    def test_x100_uses_five_bounded_driver_chunks(self):
        self.authorize()
        self.c.jog('lateral',100,20,self.c.generation)
        self.assertEqual(self.driver.moves,[('lateral',20)]*5)
        self.assertEqual(self.driver.counts['lateral'],100)
        self.assertEqual(self.c.budget_used['lateral'],100)
        self.assertFalse(self.driver.enabled)

    def test_larger_x_option_does_not_expand_needle_axis(self):
        self.authorize()
        with self.assertRaises(Rejected): self.c.jog('needle',21,20,self.c.generation)
        self.assertFalse(self.driver.moves)

    def test_stop_between_x_chunks_prevents_the_remaining_pulses(self):
        self.authorize()
        def after_pulse():
            if self.driver.counts['lateral']==20: self.c.stop()
        self.driver.on_pulse=after_pulse
        with self.assertRaises(Rejected): self.c.jog('lateral',100,20,self.c.generation)
        self.assertEqual(self.driver.counts['lateral'],20)
        self.assertEqual(self.c.budget_used['lateral'],100)
        self.assertFalse(self.c.counts_certain)
        self.assertFalse(self.driver.enabled)

    def test_servo_movement_requires_declared_window(self):
        self.authorize()
        with self.assertRaises(Rejected): self.c.servo_jog(1,2040,2050,2,self.c.generation)
        self.assertFalse(self.driver.servo_commands)

    def test_servo_read_never_moves(self):
        self.assertEqual(self.c.read_servo()['raw'],2050)
        self.assertFalse(self.driver.servo_commands)
        self.assertFalse(self.driver.enabled)

    def test_servo_small_step_and_disarm(self):
        self.authorize()
        self.c.servo_jog(1,2040,2060,2,self.c.generation)
        self.assertEqual(self.driver.servo_commands,[2051])
        self.assertFalse(self.driver.enabled)

    def test_servo_rejects_larger_steps_without_any_write(self):
        self.authorize()
        for delta in (0,3,-3,5,-5,8,True,1.0):
            with self.assertRaises(Rejected): self.c.servo_jog(delta,2000,2100,2,self.c.generation)
        self.assertFalse(self.driver.servo_commands)
        self.assertEqual(self.c.servo_travel_used,0)

    def test_servo_larger_selected_step_cannot_expand_anchor_window(self):
        self.authorize()
        self.c.servo_jog(4,2000,2100,2,self.c.generation)
        with self.assertRaises(Rejected): self.c.servo_jog(1,2000,2100,2,self.c.generation)
        self.assertEqual(self.driver.servo_commands,[2054])
        self.assertEqual(self.c.servo_anchor,2050)
        self.assertEqual(self.c.servo_travel_used,4)

    def test_servo_selected_step_honors_remaining_travel_budget(self):
        self.authorize()
        for _ in range(3):
            self.c.servo_jog(1,2000,2100,2,self.c.generation)
            self.c.servo_jog(-1,2000,2100,2,self.c.generation)
        with self.assertRaises(Rejected): self.c.servo_jog(4,2000,2100,2,self.c.generation)
        self.c.servo_jog(2,2000,2100,2,self.c.generation)
        self.assertEqual(self.c.servo_travel_used,8)

    def test_servo_anchor_survives_reads_stop_and_reauthorization(self):
        self.c.read_servo()
        self.authorize()
        for _ in range(4):
            self.c.servo_jog(1,2000,2100,2,self.c.generation)
            self.c.read_servo()
            self.c.stop(); self.authorize()
        with self.assertRaises(Rejected): self.c.servo_jog(1,2000,2100,8,self.c.generation)
        self.assertEqual(self.driver.servo_commands,[2051,2052,2053,2054])
        self.assertEqual(self.c.servo_anchor,2050)
        self.assertEqual(self.c.servo_travel_used,4)

    def test_servo_total_travel_bounds_repeated_back_and_forth(self):
        self.authorize()
        for _ in range(4):
            self.c.servo_jog(-1,2000,2100,2,self.c.generation)
            self.c.servo_jog(1,2000,2100,2,self.c.generation)
            self.c.stop(); self.authorize()
        with self.assertRaises(Rejected): self.c.servo_jog(-1,2000,2100,2,self.c.generation)
        self.assertEqual(len(self.driver.servo_commands),8)
        self.assertEqual(self.c.servo_travel_used,8)

    def test_servo_feedback_window_is_stricter_than_tolerance(self):
        self.authorize()
        for _ in range(3): self.c.servo_jog(1,2000,2100,2,self.c.generation)
        original=self.driver.servo_to
        self.driver.servo_to=lambda target,ms,guard: original(target,ms,guard)+1
        with self.assertRaises(Rejected): self.c.servo_jog(1,2000,2100,8,self.c.generation)
        self.assertFalse(self.c.ready)
        self.assertFalse(self.driver.enabled)
        self.assertEqual(self.c.servo_travel_used,4)

    def test_servo_stop_during_write_keeps_reserved_budget(self):
        self.authorize()
        def interrupted(target,ms,guard):
            self.c.stop()
            guard()
        self.driver.servo_to=interrupted
        with self.assertRaises(Rejected): self.c.servo_jog(1,2000,2100,2,self.c.generation)
        self.authorize(); self.c.read_servo()
        self.assertEqual(self.c.servo_travel_used,1)
        self.assertEqual(self.c.servo_anchor,2050)

    def test_servo_read_outside_anchor_cancels_permission_without_return_move(self):
        self.c.read_servo(); self.authorize()
        self.driver.p=2055
        with self.assertRaises(Rejected): self.c.read_servo()
        self.assertFalse(self.c.ready)
        self.assertFalse(self.driver.servo_commands)

    def test_stepper_test_does_not_need_servo_power(self):
        self.driver.verify_servo=lambda:(_ for _ in ()).throw(TimeoutError('off'))
        self.authorize()
        self.c.jog('lateral',1,5,self.c.generation)
        self.assertEqual(self.driver.counts['lateral'],1)

    def test_application_stop_remains_responsive_during_worker(self):
        app=ManualApplication()
        entered,release=threading.Event(),threading.Event()
        try:
            app.controller.authorize(True,app.controller.generation)
            app.driver.on_pulse=lambda:(entered.set(),release.wait(2))
            app.submit('jog',axis='lateral',pulses=5,hz=5)
            self.assertTrue(entered.wait(2))
            with self.assertRaises(Rejected): app.submit('jog',axis='lateral',pulses=5,hz=5)
            app.stop(); release.set()
            deadline=time.monotonic()+2
            while app.busy.is_set() and time.monotonic()<deadline: time.sleep(.01)
            self.assertEqual(app.driver.counts['lateral'],1)
            self.assertFalse(app.driver.enabled)
        finally:
            release.set(); app.close()

    def test_measured_scale_and_direction(self):
        self.assertEqual(estimate_axis(200,-2.5),dict(steps_per_mm=80.0,direction_sign=-1))
        self.assertEqual(estimate_axis(-200,-2.5),dict(steps_per_mm=80.0,direction_sign=1))

    def test_unmeasured_scale_is_rejected(self):
        for value in (None,0,float('nan'),True):
            with self.assertRaises(Rejected): estimate_axis(100,value)


if __name__=='__main__': unittest.main()
