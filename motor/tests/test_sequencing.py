"""Software-only sequence regression checks. Never connects to PYNQ."""
import time
import types
import unittest

from pynq_robot.integrated_motion import IntegratedMotorController, MappedPulseBank, MotionGate
from pynq_robot.motor_support import SimPanelDriver, SimServo
from pynq_robot.panel_v15.core import PanelFault
from pynq_robot.sequencing import DemoPlan, DemoStep, SequentialDemo
from pynq_robot.sequence_panel import attach_sequence_controls


class SequenceTests(unittest.TestCase):
    def setUp(self):
        self.driver=SimPanelDriver()
        self.current=True
        def check():
            if not self.current:
                raise PanelFault('overlay changed')
        self.gate=MotionGate(self.driver,check,motion_enabled=False)
        self.servo=SimServo()
        self.events=[]
        self.c=IntegratedMotorController(self.servo,MappedPulseBank(self.driver.g,self.gate),
            self.gate,journal=lambda event,**data:self.events.append((event,data)))
        self.c.initialize()
        self.runner=SequentialDemo(self.c,self.gate)

    def tearDown(self):
        self.current=True
        self.c.close()
        self.gate.close()

    def plan(self,x=4,y=5,pause=0.01,servo=False):
        steps=[DemoStep('x',1,x),DemoStep('y',-1,y)]
        if servo:
            steps.append(DemoStep('servo',1,degrees=1))
        return DemoPlan(tuple(steps),50,pause,tuple(self.c.steps.items()))

    def wait_for(self,predicate,timeout=3):
        end=time.monotonic()+timeout
        while not predicate() and time.monotonic()<end:
            time.sleep(.002)
        self.assertTrue(predicate())

    def finish(self):
        self.runner.worker.join(6)
        self.assertFalse(self.runner.worker.is_alive())
        self.assertFalse(self.runner.running)
        self.assertFalse(self.runner.reserved)
        self.assertFalse(self.gate.motion_enabled)
        self.assertFalse(self.driver.armed)
        self.assertEqual(self.driver.g.value & ((1<<21)|(1<<2)|(1<<4)),0)

    def test_construction_and_preview_emit_no_motion(self):
        self.runner.preview(self.plan())
        self.assertEqual(self.driver.mmio.rises,{2:0,4:0})
        self.assertEqual(self.servo.commands,[])
        self.assertFalse(self.gate.motion_enabled)

    def test_one_round_preserves_counts_and_restores_manual_parameters(self):
        self.c.steps.update(x=300,y=100)
        original=(self.c.pulse_step,self.c.hz,self.c.angle_step)
        self.runner.start(self.plan())
        self.finish()
        self.assertEqual(self.c.steps,{'x':304,'y':95})
        self.assertEqual(self.driver.mmio.rises,{2:4,4:5})
        self.assertEqual((self.c.pulse_step,self.c.hz,self.c.angle_step),original)
        axes=[d['axis'] for e,d in self.events if e=='sequence_step_finished']
        self.assertEqual(axes,['x','y'])
        self.assertEqual(self.servo.commands,[])

    def test_second_click_and_manual_calls_cannot_enter_between_axes(self):
        plan=self.plan(pause=.4)
        self.runner.start(plan)
        self.wait_for(lambda:self.runner.completed==1 and not any(self.c.busy.values()))
        with self.assertRaises(PanelFault):self.runner.start(plan)
        for call in [lambda:self.c.jog('y',1),lambda:self.c.settings(300,50),
                     lambda:self.c.set_direction(1),self.c.request_reset,
                     self.c.recover_servo,self.c.initialize]:
            with self.assertRaises(PanelFault):call()
        self.finish()
        self.assertEqual(self.c.steps,{'x':4,'y':-5})

    def test_any_axis_stop_cancels_active_axis_and_all_remaining_steps(self):
        self.runner.start(self.plan(x=40,y=40))
        self.wait_for(lambda:self.c.steps['x']>=3)
        self.c.stop('y')
        self.finish()
        self.assertGreaterEqual(self.c.steps['x'],3)
        self.assertLess(self.c.steps['x'],40)
        self.assertEqual(self.c.steps['y'],0)
        self.assertEqual(self.driver.mmio.rises[4],0)

    def test_stop_during_pause_prevents_next_axis(self):
        self.runner.start(self.plan(pause=.4))
        self.wait_for(lambda:self.runner.completed==1 and not any(self.c.busy.values()))
        self.c.stop('servo')
        self.finish()
        self.assertEqual(self.c.steps,{'x':4,'y':0})
        self.assertEqual(self.servo.commands,[])

    def test_servo_fault_blocks_entire_selected_three_axis_plan(self):
        self.servo.position=2182
        self.c.initialize()
        with self.assertRaises(PanelFault):self.runner.start(self.plan(servo=True))
        self.assertEqual(self.driver.mmio.rises,{2:0,4:0})
        self.assertEqual(self.servo.commands,[])
        self.assertEqual(self.c.window,(1922,2178))

    def test_existing_servo_fault_does_not_get_cleared_by_xy_only_demo(self):
        self.servo.position=2182
        self.c.initialize()
        fault=self.c.faults['servo']
        self.runner.start(self.plan())
        self.finish()
        self.assertEqual(self.c.faults['servo'],fault)
        self.assertEqual(self.servo.commands,[])

    def test_healthy_three_axis_sequence_uses_original_servo_sender(self):
        self.c.set_direction(1)
        self.runner.start(self.plan(servo=True))
        self.finish()
        self.assertEqual(self.servo.commands,[{'target':2061,'duration':2000}])
        self.assertEqual(self.runner.completed,3)

    def test_out_of_window_or_15_degree_request_never_clips_or_moves(self):
        self.c.steps['x']=999
        with self.assertRaises(PanelFault):self.runner.start(self.plan(x=2))
        self.c.steps['x']=0
        self.c.set_direction(1)
        with self.assertRaises(PanelFault):
            self.runner.start(DemoPlan((DemoStep('servo',1,degrees=15),)))
        self.assertEqual(self.driver.mmio.rises,{2:0,4:0})
        self.assertEqual(self.servo.commands,[])

    def test_observe_only_and_stale_preview_cannot_start(self):
        self.runner.observe_only=True
        with self.assertRaises(PanelFault):self.runner.start(self.plan())
        self.runner.observe_only=False
        plan=self.plan()
        self.c.steps['x']=2
        with self.assertRaises(PanelFault):self.runner.start(plan)
        self.assertEqual(self.driver.mmio.rises,{2:0,4:0})

    def test_interlock_loss_aborts_without_later_axis(self):
        self.runner.start(self.plan(x=40,y=40))
        self.wait_for(lambda:self.c.steps['x']>=3)
        self.driver.mmio.healthy=False
        self.finish()
        self.assertEqual(self.c.steps['y'],0)
        self.assertFalse(self.c.step_known['x'])
        self.assertTrue(self.runner.error)

    def test_overlay_change_between_steps_cancels_remainder(self):
        self.runner.start(self.plan(pause=.3))
        self.wait_for(lambda:self.runner.completed==1 and not any(self.c.busy.values()))
        self.current=False
        self.finish()
        self.assertEqual(self.c.steps['y'],0)
        self.assertIn('overlay changed',self.runner.error)

    def test_close_cancels_and_joins_sequence(self):
        self.runner.start(self.plan(x=40,y=40))
        self.wait_for(lambda:self.c.steps['x']>=2)
        self.c.close()
        self.assertFalse(self.runner.worker.is_alive())
        self.assertEqual(self.c.steps['y'],0)
        self.assertFalse(self.gate.motion_enabled)

    def test_view_attachment_and_reentry_never_reinitialize_or_move(self):
        import ipywidgets as W
        self.runner.close()
        self.c.steps.update(x=300,y=100)
        panel=types.SimpleNamespace(closed=False,root=W.VBox(),session=types.SimpleNamespace(
            controller=self.c,gate=self.gate,observe_only=False))
        controls=attach_sequence_controls(panel,start_timer=False)
        self.addCleanup(controls.close)
        self.assertIs(controls,attach_sequence_controls(panel,start_timer=False))
        self.assertEqual(len(panel.root.children),1)
        self.assertEqual((controls.x_pulses.value,controls.y_pulses.value,controls.hz.value),(300,300,50))
        self.assertFalse(controls.start_button.disabled)
        self.assertTrue(controls.include_servo.disabled)
        self.assertEqual(self.c.steps,{'x':300,'y':100})
        self.assertEqual(self.driver.mmio.rises,{2:0,4:0})
        self.assertIn('不代表20 mm',controls.request_note.value)

    def test_servo_checkbox_can_be_unselected_after_a_new_fault(self):
        import ipywidgets as W
        self.runner.close()
        self.c.set_direction(1)
        panel=types.SimpleNamespace(closed=False,root=W.VBox(),session=types.SimpleNamespace(
            controller=self.c,gate=self.gate,observe_only=False))
        controls=attach_sequence_controls(panel,start_timer=False)
        self.addCleanup(controls.close)
        controls.include_servo.value=True
        self.servo.position=2182
        self.c.initialize()
        controls.tick()
        self.assertTrue(controls.start_button.disabled)
        self.assertFalse(controls.include_servo.disabled)
        controls.include_servo.value=False
        self.assertFalse(controls.start_button.disabled)
        self.assertEqual(self.driver.mmio.rises,{2:0,4:0})

    def test_command_caps_and_failed_log_do_not_reserve_or_move(self):
        for plan in [DemoPlan((DemoStep('x',1,301),)),DemoPlan((DemoStep('x',1,10),),51)]:
            with self.assertRaises(PanelFault):self.runner.start(plan)
        def broken(*a,**k):raise OSError('journal failed')
        old=self.c.journal
        self.c.journal=broken
        try:
            with self.assertRaises(OSError):self.runner.start(self.plan())
            self.assertFalse(self.runner.reserved)
            self.assertFalse(self.gate.motion_enabled)
            self.assertEqual(self.driver.mmio.rises,{2:0,4:0})
        finally:
            self.c.journal=old


if __name__=='__main__':
    unittest.main()
