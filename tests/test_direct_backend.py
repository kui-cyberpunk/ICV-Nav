"""Exercise both AirSim Python clients against a local RPC stub."""
import multiprocessing as mp
from pathlib import Path
import socket
import unittest
import json
import tempfile
from unittest.mock import patch

from icv_nav.config import load_config
from icv_nav.direct_backend import AirSimDirectBackend, create_backend
from icv_nav.types import PoseState, Subgoal, WaypointDecision

ROOT = Path(__file__).resolve().parents[1]


def serve(port, version):
    import msgpackrpc
    import msgpack
    # The C++ simulator encodes images as MessagePack binary. Older Python servers default to strings.
    # Match the simulator's binary responses only in this isolated test process.
    original_packer = msgpack.Packer
    msgpack.Packer = lambda *a, **kw: original_packer(*a, **dict(kw, use_bin_type=True))

    class SimulatorStub:
        def __init__(self):
            self.position = [0.0, 0.0, 0.0]
            self.control = False
            self.landed = 0
            self.calls = []
            self.collision_mode = 0
            self.collision_time = 1

        def ping(self): return True
        def listVehicles(self): return ['SimpleFlight']
        def simIsPaused(self): return False
        def getSettingsString(self): return '{"SettingsVersion": %s}' % version
        def simGetCameraInfo(self, camera, vehicle, *args): return {'fov':90.0, 'pose':self.pose()}
        def pose(self):
            return {'position':dict(zip(('x_val','y_val','z_val'),self.position)),
                    'orientation':{'x_val':0.0,'y_val':0.0,'z_val':0.0,'w_val':1.0}}
        def simGetVehiclePose(self, vehicle): return self.pose()
        def simGetImages(self, requests, vehicle, *args):
            result=[]
            for request in requests:
                depth=request.get('image_type',request.get(b'image_type'))==1
                result.append({'height':12,'width':16,'image_data_uint8':b'' if depth else bytes([20,80,120])*192,
                               'image_data_float':[10.0]*192 if depth else [],
                               'camera_position':self.pose()['position'],
                               'camera_orientation':self.pose()['orientation']})
            return result
        def isApiControlEnabled(self, vehicle): return self.control
        def enableApiControl(self, enabled, vehicle):
            self.control=enabled;self.calls.append(['control',enabled])
        def armDisarm(self, arm, vehicle): self.calls.append(['arm',arm]);return True
        def getMultirotorState(self, vehicle): return {'landed_state':self.landed}
        def takeoff(self, timeout, vehicle):
            self.landed=1;self.position[2]=-2.0;self.calls.append(['takeoff']);return True
        def hover(self, vehicle): self.calls.append(['hover']);return True
        def land(self, timeout, vehicle):
            self.landed=0;self.position[2]=0;self.calls.append(['land']);return True
        def moveToPosition(self, x,y,z,*args):
            self.calls.append(['move',x,y,z]);self.position=[x,y,z]
            if self.collision_mode==2:self.collision_time+=1
            return True
        def moveByVelocity(self, vx,vy,vz,duration,*args):
            self.calls.append(['velocity',vx,vy,vz,duration])
            self.position=[p+v*duration for p,v in zip(self.position,(vx,vy,vz))]
            if self.collision_mode==2:self.collision_time+=1
            return True
        def simGetCollisionInfo(self, vehicle):
            return {'has_collided':bool(self.collision_mode),'time_stamp':self.collision_time,'object_name':'wall'}
        def getTestCalls(self): return self.calls
        def setTestCollision(self, mode): self.collision_mode=mode;return True

    server=msgpackrpc.Server(SimulatorStub())
    server.listen(msgpackrpc.Address('127.0.0.1',port))
    server.start()


class DirectBackendTests(unittest.TestCase):
    def start(self, config_name):
        import time
        cfg=load_config(ROOT/'configs'/config_name)['simulator']
        with socket.socket() as sock:
            sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
        self.process=mp.Process(target=serve,args=(port,cfg['expected_settings_version']))
        self.process.start()
        for _ in range(100):
            try:
                with socket.create_connection(('127.0.0.1',port),timeout=.1):break
            except OSError:time.sleep(.05)
        else:raise RuntimeError('The local RPC stub failed to start')
        cfg['port']=port
        self.backend=create_backend(cfg)
        self.addCleanup(self.stop, self.backend, self.process)
        self.backend.open()
        return self.backend

    def stop(self, backend=None, process=None):
        backend = backend or self.backend
        process = process or self.process
        backend.close()
        process.terminate();process.join(timeout=5)

    def test_both_clients_read_same_observation_without_flight(self):
        for config in ('ue.yaml','cityenviron.yaml'):
            with self.subTest(config=config):
                backend=self.start(config)
                self.assertIsInstance(backend,AirSimDirectBackend)
                obs=backend.observe()
                self.assertEqual(obs.rgb.shape,(12,16,3))
                self.assertEqual(obs.depth_m.shape,(12,16))
                self.assertEqual(obs.depth_m[0,0],10.0)
                self.assertEqual(backend.client.client.call('getTestCalls'),[])
                self.stop()
                # Remove the redundant cleanup before the next iteration replaces the client.
                self._cleanups.pop()

    def test_physical_flight_lifecycle_and_collision_for_both_clients(self):
        for config in ('ue.yaml','cityenviron.yaml'):
            with self.subTest(config=config):
                b=self.start(config)
                b.prepare_navigation()
                # An earlier ground contact should not count as a collision on subsequent moves.
                b.client.client.call('setTestCollision',1)
                ok,info=b.move_one_setpoint(PoseState((.5,0,-2),(0,0,0,1)))
                self.assertTrue(ok);self.assertFalse(info['collision'])
                b.client.client.call('setTestCollision',2)
                ok,info=b.move_one_setpoint(PoseState((1,0,-2),(0,0,0,1)))
                self.assertFalse(ok);self.assertTrue(info['collision'])
                self.assertFalse(info['rolled_back'])
                with self.assertRaises(ValueError):
                    b.move_one_setpoint(PoseState((20,0,-2),(0,0,0,1)))
                client=b.client
                b.close()
                # Use a new connection to check the order of landing, disarming and releasing control.
                verifier=b.airsim.MultirotorClient(ip='127.0.0.1',port=b.cfg['port'],timeout_value=5)
                calls=verifier.client.call('getTestCalls')
                self.assertEqual(calls[-3:],[['land'],['arm',False],['control',False]])
                verifier.client.close()
                self.stop();self._cleanups.pop()

    def test_wrong_scene_profile_is_rejected(self):
        b=self.start('cityenviron.yaml')
        b.close()
        b.cfg['expected_settings_version']=2.0
        with self.assertRaisesRegex(RuntimeError,'wrong scene'):
            b.open()

    def test_velocity_feedback_stops_on_collision_and_brakes(self):
        b=self.start('ue.yaml')
        b.velocity_control=True
        b.prepare_navigation()
        start=b._pose_state()
        b.client.client.call('setTestCollision',1)
        ok,info=b.move_one_setpoint(PoseState((1,0,start.position[2]),(0,0,0,1)))
        self.assertTrue(ok)
        b.client.client.call('setTestCollision',2)
        ok,info=b.move_one_setpoint(PoseState((2,0,start.position[2]),(0,0,0,1)))
        self.assertFalse(ok)
        self.assertTrue(info['collision'])
        self.assertEqual(b.client.client.call('getTestCalls')[-1],['velocity',0,0,0,.5])

    def test_new_collision_stops_takeoff(self):
        backend = self.start('ue.yaml')
        backend.cfg['takeoff_height_m'] = 5
        backend.client.client.call('setTestCollision', 2)
        with self.assertRaisesRegex(RuntimeError, 'collision during takeoff'):
            backend.prepare_navigation()
        self.assertLess(-backend._pose_state().position[2], 5)
        self.assertEqual(backend.client.client.call('getTestCalls')[-1], ['velocity',0,0,0,.5])

    def test_hover_below_top_fails_inside_radius(self):
        backend = self.start('ue.yaml')
        success, report = backend.hold_at_goal((0,0,-1), 2, 0, top_z=-0.5)
        self.assertFalse(success)
        self.assertEqual(report["status"], "hover_interrupted")

    def test_camera_pitch_targets_crown_and_restores_original_mount(self):
        from dataclasses import replace
        import numpy as np
        from icv_nav.geometry import rotate_vector
        backend = self.start('ue.yaml')
        obs = replace(backend.observe(), camera_position=(.2,0,0))
        with patch.object(backend.client, "simSetCameraPose") as set_pose:
            backend.observe_crown(obs, (9.2,0,5))
            pose = set_pose.call_args.args[1]
            axis = rotate_vector(tuple(pose.orientation),(1,0,0))
            np.testing.assert_allclose(axis,np.array([9,0,5])/np.linalg.norm([9,0,5]))
            backend.restore_camera()
            original = set_pose.call_args.args[1]
            self.assertAlmostEqual(original.position.x_val,.2)
            np.testing.assert_allclose(tuple(original.orientation),(0,0,0,1))

    def test_tracker_keeps_sending_while_observations_pause_then_hovers(self):
        import time
        backend = self.start('ue.yaml')
        backend.prepare_navigation()
        pos = backend._pose_state()
        backend.follow_track_sample(PoseState((pos.position[0]+3,0,pos.position[2]),pos.orientation))
        deadline = time.monotonic()+2.5
        while time.monotonic() < deadline and backend._track_count < 3 and not backend._track_failure:
            time.sleep(.05)
        self.assertIsNone(backend._track_failure)
        self.assertGreaterEqual(backend._track_count,3)
        time.sleep(1.2)
        self.assertEqual(backend.client.client.call('getTestCalls')[-1], ['hover'])
        backend.stop_tracking()

    def test_tracker_hovers_inside_circle_before_next_depth_frame(self):
        import time
        backend = self.start('ue.yaml')
        backend.prepare_navigation()
        pos = backend._pose_state()
        x,y,z = pos.position
        target = PoseState((x+3,y,z),pos.orientation)
        backend.follow_track_sample(target, arrival_circle=((x+10.1,y),10.0))
        deadline = time.monotonic()+.9
        while time.monotonic() < deadline:
            calls = backend.client.client.call('getTestCalls')
            if backend._track_count and calls[-1] == ['hover']:
                break
            time.sleep(.02)
        self.assertEqual(backend._track_count,1)
        self.assertEqual(calls[-1],['hover'])
        backend.stop_tracking()

    def test_missing_version_does_not_block_valid_observation(self):
        b=self.start('ue.yaml')
        real=b.client.getSettingsString
        b.client.getSettingsString=lambda:'{}'
        # Exercise open() with a real client and a mocked settings response on the same port.
        original=b.airsim.MultirotorClient
        client=b.client
        with patch.object(b.airsim,'MultirotorClient',return_value=client):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("error", UserWarning)
                b.open()
        self.assertEqual(b.connection_info['settings_version_check'],'unavailable')
        self.assertIsNone(b.connection_info['settings_version'])
        self.assertEqual(b.observe().depth_m.shape,(12,16))
        client.getSettingsString=real

    def test_same_navigation_loop_uses_both_profiles_without_paid_api(self):
        from icv_nav.loop import run_instruction

        class ModelStub:
            model='TEST-STUB-NO-API'
            calls=prompt_tokens=completion_tokens=0
            def __init__(self, **kw): pass

        class PlannerStub:
            def __init__(self, *a, **kw): pass
            def decompose(self, instruction): return [Subgoal('Test target')], {'test_only':True}
            def decide(self, **kw):
                return WaypointDecision(.5,.5,.6,False,False,'',1,'Mock decision to move forward 0.6 m'), {'test_only':True,'matched_view':'current'}

        for config in ('ue.yaml','cityenviron.yaml'):
            with self.subTest(config=config), tempfile.TemporaryDirectory() as folder:
                b=self.start(config)
                b.close()
                cfg=load_config(ROOT/'configs'/config)
                cfg['simulator']['port']=b.cfg['port']
                cfg['results_dir']=folder
                with patch('icv_nav.loop.OpenAICompatibleVLM',ModelStub), patch('icv_nav.loop.RoutePlanner',PlannerStub):
                    output=run_instruction(cfg,11,'Synthetic interface test',max_steps=1)
                result=json.loads(output.read_text(encoding='utf-8'))
                self.assertEqual(result['steps'][0]['execution']['status'],'moved_one_setpoint')
                self.assertEqual(result['simulator_connection']['client_module'],cfg['simulator']['client_module'])
                self.assertIsNone(result['endpoint_success'])
                self.assertIsNone(result['scene_id'])
                self.assertEqual(result['vlm']['calls'],0)
                self.assertEqual(result['scene_name'],cfg['simulator']['name'])
                self.stop();self._cleanups.pop()


if __name__=='__main__':
    mp.freeze_support()
    unittest.main(verbosity=2)
