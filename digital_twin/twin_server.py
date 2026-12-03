"""Digital twin of the squeegee arm (MAE263A, 2026-12-03). Browser GUI over the same driver the CLI uses.

  python twin_server.py              simulation only (default)
  python twin_server.py --hardware   also allow the real arm through the U2D2
  python twin_server.py --lan        simulation only, served to the same Wi-Fi

Binds to 127.0.0.1 and opens http://127.0.0.1:8263. The sim runs the real driver.Arm against sim.py motors that
speak Protocol 2.0 bytes, so every plan, limit and table check is the code path the real arm gets.

Safety on top of driver.Arm
  * --hardware at launch AND typed HARDWARE to connect, typed ON for torque
  * with --hardware, torque goes OFF on every motor at startup if anything was still holding
  * hardware speed starts at 5 deg/s, capped at max_speed_deg_s in config.json
  * tip floor table_clearance_mm (0.5 mm), joints 3 and 4 floor min_joint_z_mm
  * dead-man, the arm holds if the browser stops polling for deadman_s during a hardware move
  * STOP holds the present pose. E-STOP is torque off (the real arm falls, hold it)
"""
import argparse, json, math, os, sys, threading, time, webbrowser
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
MC = os.path.normpath(os.path.join(HERE, '..', 'motor_control_squeegee'))
RL = os.path.normpath(os.path.join(HERE, '..', 'rl_sweep'))
WEB = os.path.join(HERE, 'web')
CAL_FILE = os.path.join(MC, 'calibration.json')
sys.path.insert(0, MC); sys.path.insert(1, RL)

import kinematics as kin  # noqa: E402
import sim  # noqa: E402
import twin_traj  # noqa: E402
from driver import COUNTS_PER_DEG, JOINTS, MX, Arm, ArmError, Bus, find_port  # noqa: E402

RATE = 25.0
CAL_RANGE_DEG = 90.0            # neutral pose (all links up, base forward) = 0, every joint 0 +-90 deg
CAL_STEPS = ['up', 'verify']
GEOMETRY_RANGE = dict(d1=(20, 300), a1=(0, 150), a2=(20, 300), a3=(20, 300), G=(0, 200))
CUBE_LABELS = ('sweep cube', 'push cube ')


def load_json(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def finite(*values):
    try:
        out = [float(v) for v in values]
    except (TypeError, ValueError):
        raise ArmError('Values must be numbers.')
    if not all(math.isfinite(v) for v in out):
        raise ArmError('Values must be ordinary numbers.')
    return out


class TwinArm(Arm):
    """driver.Arm where joint 4 is the straight virtual tool from the joint 4 axis to the blade edge.
    motor 4 = tool 4 - tool_offset_deg. Devin's holder points the blade straight out, offset 0, same as driver.Arm."""

    def __init__(self, *args, tool_offset_deg=0.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.offset = float(tool_offset_deg)

    def _shift(self, angles, sign):
        return list(angles[:3]) + [angles[3] + sign * self.offset]

    def to_raw(self, angles):
        return super().to_raw(self._shift(angles, -1))

    def to_deg(self, raws):
        return self._shift(super().to_deg(raws), 1)

    def limits(self):
        lim = super().limits()
        return lim[:3] + [(lim[3][0] + self.offset, lim[3][1] + self.offset)]

    def motor_deg(self, angles):
        return self._shift(angles, -1)


class Twin:
    def __init__(self, allow_hardware, settings=None):
        self.lock = threading.RLock()
        self.allow_hardware = allow_hardware
        self.settings = settings or load_json(os.path.join(HERE, 'twin_config.json'))
        self.mode = None; self.arm = self.bus = None; self.measured = None
        self.queue, self.current, self.trace = [], None, []
        self.pending, self.timeline = None, []      # pending = planned, not started, dict(steps, start, mode)
        self.last_poll = time.monotonic()
        self.log_lines = deque(maxlen=40); self.error = ''; self.tick = 0
        self.calib = None
        self.auto = None                            # auto sweep while it runs, dict(prev_speed, n)
        self.cube = None                            # cube sweep for the GUI, dict(start, end, track, policy, ...)
        self._reach_key = self._reach_val = None
        if allow_hardware:
            self._release_torque_at_start()
        self.start_sim()

    def log(self, text):
        self.log_lines.append(time.strftime('%H:%M:%S ') + str(text))

    def _cfg(self):
        cfg = load_json(os.path.join(MC, 'config.json'))
        cfg['min_tip_z_mm'] = self.settings['table_clearance_mm']
        if 'wrist_axis' in self.settings:           # the GUI profile picks the arm it draws
            cfg['wrist_axis'] = self.settings['wrist_axis']
        return cfg

    def _open(self, cfg, cal):
        bus = Bus(find_port(cfg['port']), cfg['baud'])
        return bus, TwinArm(bus, cfg, cal, log=self.log, tool_offset_deg=cfg.get('tool_offset_deg', 0.0))

    def _release_torque_at_start(self):
        """startup safety. Any motor still holding from an earlier run, torque off on every motor first."""
        try:
            cfg = self._cfg()
            ids = [cfg['joints'][n]['id'] for n in JOINTS]
            bus = Bus(find_port(cfg['port']), cfg['baud'])
        except Exception as exc:
            self.log(f'Startup torque check skipped, no motor bus ({exc}).')
            return
        try:
            on = []
            for i in ids:
                try:
                    if bus.read(i, MX.TORQUE):
                        on.append(i)
                except Exception as exc:
                    self.log(f'Startup torque check could not read ID {i} ({exc}).')
            if not on:
                self.log('Startup: every motor already has torque off.')
                return
            for i in ids:
                try:
                    bus.write(i, MX.TORQUE, 0)
                except Exception as exc:
                    self.log(f'ERROR could not switch torque off on ID {i} ({exc}).')
            self.log(f"Startup: torque was ON on ID {', '.join(map(str, on))}. Switched torque OFF on every motor.")
        finally:
            bus.close()

    def _end_auto(self, why=None):
        if self.auto:
            if self.arm:
                self.arm.speed = self.auto['prev_speed']
            self.log(f"Auto sweep stopped after {self.auto['n']} stroke(s){why or ''}.")
            self.auto = None

    def _clear(self):
        self._end_auto()
        self.queue, self.current, self.trace = [], None, []
        self.pending, self.timeline = None, []

    def _close(self):
        self._clear(); self.calib = None
        if self.bus:
            try:
                self.bus.close()
            except Exception:
                pass
        self.arm = self.bus = None; self.measured = None

    def busy(self):
        return self.current is not None or bool(self.queue)

    def _need_idle(self):
        if self.busy():
            raise ArmError('A move is running. Press STOP first.')

    # ---- modes ----

    def start_sim(self):
        with self.lock:
            self._close()
            cfg = self._cfg()
            cfg['geometry_mm'].update(self.settings['sim_geometry_mm'])
            port, cal = sim.demo(cfg)
            cfg['gripper']['enabled'] = False
            self.bus = Bus('SIMULATED', cfg['baud'], port)
            self.arm = TwinArm(self.bus, cfg, cal, log=self.log, tool_offset_deg=self.settings['sim_tool_offset_deg'])
            self.arm.enable()
            self.arm.speed = min(self.settings['sim_speed_deg_s'], cfg['max_speed_deg_s'])
            self.mode = 'sim'; self.error = ''
            self.log('Simulation started. No real motors are used.')

    def start_hardware(self, confirm):
        with self.lock:
            if not self.allow_hardware:
                raise ArmError('Hardware mode is off. Restart with: python twin_server.py --hardware')
            if confirm != 'HARDWARE':
                raise ArmError('Type HARDWARE to connect to the real arm.')
            self._need_idle()
            if not os.path.exists(CAL_FILE):
                raise ArmError("No calibration.json in motor_control_squeegee. Run 'python arm.py calibrate' first "
                               "(GUIDE.md section 5).")
            cfg = self._cfg()
            bus, arm = self._open(cfg, load_json(CAL_FILE))
            try:
                arm.check_motors(); arm.check_faults(need_torque=False)
            except Exception:
                bus.close()
                raise
            self._close()
            self.bus, self.arm, self.mode = bus, arm, 'hardware'
            arm.speed = min(self.settings['hardware_start_speed_deg_s'], cfg['max_speed_deg_s'])
            self.error = ''
            torque = '/'.join('on' if bus.read(i, MX.TORQUE) else 'off' for i in arm.ids)
            self.log(f'Connected to the real arm. Torque: {torque}. Speed {arm.speed:.0f} deg/s.')

    def torque_on(self, confirm):
        with self.lock:
            if self.mode == 'calib':
                raise ArmError('Torque stays off during calibration.')
            if self.mode == 'hardware' and confirm != 'ON':
                raise ArmError('Type ON to switch torque on. Hold the arm near straight up.')
            if self.arm.goal is not None:
                return
            self.arm.enable()
            self.log('Torque on, holding the present pose.')

    def stop(self, reason='STOP pressed. Holding the present pose.'):
        with self.lock:
            self._clear()
            if self.arm and self.arm.goal is not None:
                self.arm.hold_here()
            self.log(reason)

    def estop(self):
        """torque off on every joint first, then clean up"""
        with self.lock:
            self._clear()
            if self.arm:
                self.arm.relax()
            self.log('E-STOP. Torque is off on all joints.')

    # ---- calibration on the real arm, torque off, guided by the GUI ----

    def start_calibration(self, confirm):
        with self.lock:
            if not self.allow_hardware:
                raise ArmError('Calibration needs the real arm. Restart with: python twin_server.py --hardware')
            if confirm != 'CALIBRATE':
                raise ArmError('Type CALIBRATE to start.')
            self._need_idle()
            bus, arm = self._open(self._cfg(), None)
            try:
                arm.check_motors()
                if any(bus.read(i, MX.TORQUE) for i in arm.ids):
                    raise ArmError('Torque is on. Hold the arm, press E-STOP in Real arm mode, then calibrate.')
                for name, i in zip(JOINTS, arm.ids):
                    if bus.read(i, MX.HOMING) or bus.read(i, MX.DRIVE_MODE):
                        raise ArmError(f"{name} has a homing offset or reverse mode set. Run 'python arm.py setup "
                                       f"{name}' with only that motor connected.")
            except Exception:
                bus.close()
                raise
            self._close()
            self.bus, self.arm, self.mode = bus, arm, 'calib'
            old = load_json(CAL_FILE) if os.path.exists(CAL_FILE) else {}
            self.calib = dict(step=0, zeros=None, joints={}, raw=None, old=old)
            self.error = ''
            self.log('Calibration started. Torque is off and stays off.')

    def _cal_need(self):
        if self.mode != 'calib' or not self.calib:
            raise ArmError('Calibration is not running.')
        return self.calib

    def calib_capture(self):
        with self.lock:
            c = self._cal_need()
            if CAL_STEPS[c['step']] == 'verify':
                raise ArmError('Press Save when the GUI arm matches the real arm.')
            raw = self.arm.read_raw()
            old = c['old'].get('joints', {})
            c['zeros'] = raw
            c['joints'] = {n: dict(zero=int(raw[k]), direction=int(old.get(n, {}).get('direction', 1)),
                                   min_deg=-CAL_RANGE_DEG, max_deg=CAL_RANGE_DEG) for k, n in enumerate(JOINTS)}
            self.arm.cal = dict(c['old'], joints=c['joints'])
            self.log(f'Neutral pose readings {raw}. Every joint 0 +-{CAL_RANGE_DEG:.0f} deg.')
            c['step'] += 1; self.error = ''

    def calib_back(self):
        with self.lock:
            c = self._cal_need()
            c['step'] = max(0, c['step'] - 1)
            if CAL_STEPS[c['step']] != 'verify':
                self.arm.cal = None; self.measured = None

    def calib_save(self):
        with self.lock:
            c = self._cal_need()
            if CAL_STEPS[c['step']] != 'verify':
                raise ArmError('Finish every step first.')
            with open(CAL_FILE + '.tmp', 'w', encoding='utf-8') as f:
                json.dump(dict(c['old'], joints=c['joints']), f, indent=2)
            os.replace(CAL_FILE + '.tmp', CAL_FILE)
            self.log(f'Saved {CAL_FILE}')
            self._close()
            self.start_hardware('HARDWARE')
            self.log('Calibration saved. Real arm mode, torque off.')

    def _calib_state(self):
        c = self.calib
        kind = CAL_STEPS[c['step']]
        if kind == 'up':
            title = 'Neutral pose'
            text = ('Hold the arm in the neutral pose, as in the picture. Every link straight up, and the base in the '
                    'middle of its travel facing forward. Press Capture. That pose becomes 0 deg on every joint, with '
                    '+-90 deg each way.')
        else:
            title = 'Check'
            text = ('Move each joint by hand. The GUI arm should follow the real one in the same direction, and the '
                    'sliders now run -90 to +90. If a joint turns the wrong way, tell Claude which one. Press Save '
                    'when it matches.')
        raw, delta = c['raw'], None
        if raw and c['zeros']:
            delta = [round((r - z) / COUNTS_PER_DEG, 1) for r, z in zip(raw, c['zeros'])]
        return dict(step=c['step'], total=len(CAL_STEPS), kind=kind, joint=None, title=title, text=text,
                    target=[0.0] * 4, raw=raw, delta=delta, done=[n for n in JOINTS if n in c['joints']],
                    joints=c['joints'])

    # ---- settings ----

    def set_speed(self, speed):
        with self.lock:
            self.arm.set_speed(finite(speed)[0])
            self.log(f'Speed {self.arm.speed:.1f} deg/s')

    def set_geometry(self, values):
        with self.lock:
            if self.mode != 'sim':
                raise ArmError('Geometry edits are for the simulation only. On the real arm, measure it and edit '
                               'config.json.')
            self._need_idle()
            g = self.arm.cfg['geometry_mm']; new = dict(g)
            for key, value in values.items():
                if key not in GEOMETRY_RANGE:
                    raise ArmError(f'Unknown length {key}.')
                v = finite(value)[0]; lo, hi = GEOMETRY_RANGE[key]
                if not lo <= v <= hi:
                    raise ArmError(f'{key} must be {lo:g} to {hi:g} mm.')
                new[key] = v
            g.update(new)
            self.log('Sim geometry ' + ' '.join(f'{k}={v:g}' for k, v in g.items()))

    def set_clearance(self, value):
        with self.lock:
            v = finite(value)[0]
            if not 0.5 <= v <= 50:
                raise ArmError('The table clearance must be 0.5 to 50 mm.')
            self.settings['table_clearance_mm'] = v; self.arm.cfg['min_tip_z_mm'] = v
            self.log(f'Tip floor {v:.1f} mm above the table.')

    # ---- planning ----

    def ik(self, x, y, z, pitch):
        with self.lock:
            near = self.arm.goal or self.measured or [0.0] * 4
            return self.arm._inverse(finite(x, y, z), finite(pitch)[0], near)

    def move(self, req):
        with self.lock:
            self._need_idle()
            arm, kind, s = self.arm, req.get('kind'), self.settings
            start = arm._need_enabled()
            if kind == 'joints':
                steps = [('joints', arm.plan_joints(start, finite(*req['joints'])))]
            elif kind == 'home':
                steps = [('home', arm.plan_joints(start, [0.0] * 4))]
            elif kind in ('tip', 'line'):
                x, y, z, pitch = finite(req['x'], req['y'], req['z'], req.get('pitch', -90))
                steps = [(kind, (arm.plan_tip if kind == 'tip' else arm.plan_line)(start, [x, y, z], pitch))]
            elif kind == 'square':
                q = s['square']
                steps = arm.plan_square(q['center'], q['side'], s['contact_z_mm'], q['pitch'], q['hover'])
            elif kind == 'sweep':
                q = s['sweep']
                steps = twin_traj.sweep(arm, start, q['radius'], q['half_angle_deg'], s['contact_z_mm'], q['pitch'],
                                        q['hover'], q['cycles'])
            elif kind == 'auto':
                self.auto = dict(prev_speed=arm.speed, n=0)
                arm.speed = min(float(s.get('auto', {}).get('speed_deg_s', 30)), arm.cfg['max_speed_deg_s'])
                try:
                    steps = self._auto_stroke(start)
                except Exception:
                    self._end_auto()
                    raise
            elif kind == 'cube':
                steps = self.plan_cube(start, req)
                try:
                    total = self._queue(kind, start, steps)
                except Exception:
                    self.cube = None
                    raise
                self.cube['queued'] = True
                return total
            else:
                raise ArmError(f'Unknown move {kind!r}.')
            return self._queue(kind, start, steps)

    def _prep(self, start, steps):
        """validate every sample, strict floor, trace and plot timeline. Raises before anything moves."""
        steps = [(label, self.arm._validate(path)) for label, path in steps]
        self._check_floor(start, steps)
        self.trace = self._trace(steps); self.timeline = twin_traj.timeline(self.arm, steps)
        return steps, sum(self.arm.duration(p) for _, p in steps)

    def _queue(self, kind, start, steps):
        steps, total = self._prep(start, steps)
        self.pending = None; self.queue = list(steps)
        self.log(f'Running {kind}, {len(steps)} step(s), {total:.1f} s at {self.arm.speed:.0f} deg/s.')
        return total

    def plan(self, req):
        """click to move. IK for the clicked point(s) and a timed trajectory, nothing moves until run_pending()"""
        with self.lock:
            self._need_idle()
            arm = self.arm
            start = arm._need_enabled()
            mode = req.get('mode', 'hop')
            pitch = finite(req.get('pitch', -90))[0]
            z = finite(req.get('z', self.settings['contact_z_mm']))[0]
            targets = [finite(p[0], p[1], p[2] if len(p) > 2 else z) for p in req['points']]
            if len(targets) > 20:
                raise ArmError('At most 20 waypoints.')
            steps, total = self._prep(start, twin_traj.plan(arm, start, targets, mode, pitch, self.settings['hop_mm']))
            self.pending = dict(steps=steps, start=start, mode=mode)
            end = steps[-1][1][-1]
            return dict(duration=total, joints=end, motor=arm.motor_deg(end), steps=len(steps))

    def run_pending(self):
        with self.lock:
            self._need_idle()
            p = self.pending
            if not p:
                raise ArmError('Nothing planned. Click a point on the table first.')
            if max(abs(a - b) for a, b in zip(self.arm._need_enabled(), p['start'])) > 0.5:
                self.pending = None
                raise ArmError('The arm moved since this was planned. Click again.')
            return self._queue(p['mode'], p['start'], p['steps'])

    def _check_floor(self, start, steps):
        """strict tip floor, driver.Arm allows 0.5 mm of slack and this does not"""
        g, floor = self.arm.cfg['geometry_mm'], self.settings['table_clearance_mm']
        if None in g.values():
            return
        allowed = min(floor, kin.forward(start, g)[2][2])         # moving up from low is fine
        for _, path in steps:
            low = min(kin.forward(p, g)[2][2] for p in path)
            if low < allowed - 0.01:
                raise ArmError(f'The tip would go {low:.2f} mm above the table, below the {floor:.1f} mm floor. '
                               'The arm was not moved.')

    def plan_cube(self, start, req):
        """sweep a cube back toward the base. rl = PPO policy rolled out in the MuJoCo model (rl_sweep/),
        scripted = hop, drop behind, pull in"""
        policy = req.get('policy', 'rl')
        if policy not in ('rl', 'scripted'):
            raise ArmError(f'Unknown cube policy {policy!r}.')
        x, y = finite(req['x'], req['y'])
        goal = finite(req['gx'], req['gy']) if req.get('gx') is not None else None
        try:
            import twin_rl
            steps, info = twin_rl.plan_steps(self.arm, start, (x, y), policy, goal)
        except ImportError as exc:
            raise ArmError(f'The RL sweep needs numpy and mujoco in this venv (pip install mujoco). Use the scripted '
                           f'sweep. ({exc})')
        except (RuntimeError, ValueError) as exc:
            raise ArmError(str(exc))
        self.cube = dict(start=[x, y], end=info['end'], track=info['track'], policy=info['used'],
                         success=info['success'], goal=info['goal'], queued=True)   # queued, shown at the end once pushed
        if info['note']:
            self.log(info['note'])
        if info['used'] == 'rl':
            what = 'swept the cube home' if goal is None else 'pushed the cube to the end point'
            self.log(f"RL policy {what} in the model in {info['policy_steps'] / 10.0:.1f} s. Playing that path.")
        elif info['used'] == 'fallback':
            self.log('RL policy missed this one in the model, so the scripted IK path runs.')
        return steps

    def _cube_state(self):
        c = self.cube
        if not c:
            return None
        out = dict(start=c['start'], end=c['end'], policy=c['policy'], now=c['start'], goal=c.get('goal'),
                   track=c['track'][::4] if c['track'] else [c['start'], c['end']])
        cur = self.current
        if cur and cur['label'][:10] in CUBE_LABELS:
            f = cur['elapsed'] / cur['total']
            if c['track']:
                out['now'] = c['track'][min(len(c['track']) - 1, int(f * (len(c['track']) - 1)))]
            else:
                s0, s1 = c['start'], c['end']
                f = max(0.0, (f - 0.08) / 0.92)                    # the blade reaches the cube a bit in
                out['now'] = [s0[0] + f * (s1[0] - s0[0]), s0[1] + f * (s1[1] - s0[1])]
        elif c.get('queued') and not any(l[:10] in CUBE_LABELS for l, _ in self.queue):
            out['now'] = c['end']
        return out

    def _auto_stroke(self, start):
        """one Can't Help Myself stroke. Hover over the far edge of the reach, drop, pull straight in, lift.
        The angle walks across the table, every 4th stroke is a wide wiping arc."""
        arm, s = self.arm, self.settings
        q = s.get('auto', {})
        band = self._reach()
        if not band:
            raise ArmError('The blade cannot reach the table with this setup.')
        r_out = band['r'][1] - 4
        r_in = max(band['r'][0] + 4, r_out - q.get('pull_mm', 70))
        z, pitch, hover = s['contact_z_mm'], q.get('pitch', -90), q.get('hover', 20)
        angles = q.get('angles_deg', [0, 25, -25, 12, -12, 35, -35])
        n = self.auto['n']
        if n % 4 == 3:
            return twin_traj.sweep(arm, start, (r_in + r_out) / 2, q.get('arc_half_deg', 35), z, pitch, hover, 1)
        a = math.radians(angles[n % len(angles)])
        inner = [r_in * math.cos(a), r_in * math.sin(a), z]
        steps = twin_traj.plan(arm, start, [[r_out * math.cos(a), r_out * math.sin(a), z]], 'hop', pitch, hover)
        steps.append(('pull', twin_traj.safe_line(arm, steps[-1][1][-1], inner, pitch)))
        steps.append(('lift', twin_traj.safe_line(arm, steps[-1][1][-1], inner[:2] + [z + hover], pitch, 30)))
        return steps

    def _trace(self, steps):
        g = self.arm.cfg['geometry_mm']
        return [[round(v, 2) for v in kin.forward(p, g)[2]] for _, path in steps for p in path[::4] + [path[-1]]]

    # ---- motion loop, one thread owns the motors through self.lock ----

    def run(self):
        period = 1.0 / RATE
        while True:
            t0 = time.monotonic()
            with self.lock:
                try:
                    self._tick(period)
                except (ArmError, OSError) as exc:
                    self._fail(exc)
            self.tick += 1
            time.sleep(max(0.0, period - (time.monotonic() - t0)))

    def _fail(self, exc):
        self._end_auto(f', {exc}')
        self.queue, self.current, self.trace = [], None, []
        note = ''
        try:
            if self.arm and self.arm.goal is not None:
                self.arm.hold_here()
                note = ' The arm was told to hold where it is.'
        except (ArmError, OSError):
            note = ' The hold command could not be confirmed. Keep clear.'
        msg = str(exc) + note
        if msg != self.error:
            self.log('ERROR ' + msg)
        self.error = msg

    def _start_next(self):
        arm = self.arm
        label, path = self.queue.pop(0)
        if max(abs(a - b) for a, b in zip(arm._need_enabled(), path[0])) > 1.0:
            raise ArmError('The next step does not start where the arm is. Plan again.')
        arm.check_faults()
        if self.mode == 'hardware':
            temps = self.bus.sync_read(arm.ids, *MX.TEMP)
            for name, i in zip(JOINTS, arm.ids):
                if temps[i][0] >= arm.cfg['max_start_temp_c']:
                    raise ArmError(f'{name} is at {temps[i][0]} C. Let it cool.')
        self.current = dict(label=label, path=path, elapsed=0.0, total=arm.duration(path), last=time.monotonic(),
                            late_since=None, ticks=0)
        self.error = ''

    def _tick(self, period):
        arm = self.arm
        if arm is None:
            return
        if self.mode == 'calib':
            self.calib['raw'] = arm.read_raw()
            self.measured = arm.read_deg() if arm.cal else None
            return
        self.measured = arm.read_deg()
        if self.current is None:
            if not self.queue:
                return
            self._start_next()
        c, now = self.current, time.monotonic()
        if self.mode == 'hardware' and now - self.last_poll > self.settings['deadman_s']:
            self.stop('The GUI stopped answering, so the arm is holding (dead-man).')
            return
        c['elapsed'] = min(c['total'], c['elapsed'] + min(now - c['last'], 2 * period)); c['last'] = now
        path, n = c['path'], len(c['path']) - 1
        place = c['elapsed'] / c['total'] * n
        k = min(int(place), n - 1)
        arm._send([a + (place - k) * (b - a) for a, b in zip(path[k], path[k + 1])])
        lags = [abs(g - a) for g, a in zip(arm.goal, self.measured)]
        if max(lags) > self.settings['max_lag_deg']:
            c['late_since'] = c['late_since'] or now
            if now - c['late_since'] > self.settings['lag_time_s']:
                raise ArmError(f'{JOINTS[lags.index(max(lags))]} is {max(lags):.0f} deg behind its goal. It may be '
                               'blocked, overloaded or unplugged.')
        else:
            c['late_since'] = None
        c['ticks'] += 1
        if c['ticks'] % 10 == 0:
            arm.check_faults()
        if c['elapsed'] >= c['total'] and c['late_since'] is None:
            self.current = None
            if not self.queue and self.auto:
                self.auto['n'] += 1
                self._queue(f"auto stroke {self.auto['n'] + 1}", arm.goal, self._auto_stroke(list(arm.goal)))
            elif not self.queue:
                self.trace, self.timeline = [], []
                self.log('Move finished.')

    def _reach(self):
        g = self.arm.cfg['geometry_mm']
        if None in g.values():
            return None
        key = (tuple(sorted(g.items())), tuple(map(tuple, self.arm.limits())), self.settings['contact_z_mm'])
        if self._reach_key != key:
            band = twin_traj.reach_band(self.arm, self.settings['contact_z_mm'], -90.0)
            self._reach_key = key
            self._reach_val = dict(r=band, theta=list(self.arm.limits()[0])) if band else None
        return self._reach_val

    # ---- CAD meshes ----

    def mesh_dir(self):
        return os.path.normpath(os.path.join(HERE, self.settings['cad']['mesh_dir']))

    def cad_info(self):
        """mesh files g<link>_<name>.stl, CAD frame at the CAD pose"""
        d = self.mesh_dir()
        names = sorted(os.listdir(d)) if os.path.isdir(d) else []
        files = [dict(file=n, link=int(n[1])) for n in names if n.lower().endswith('.stl') and n[:1] == 'g' and n[1:2].isdigit()]
        return dict(self.settings['cad'], files=files)

    # ---- state for the GUI ----

    def state(self):
        with self.lock:
            self.last_poll = time.monotonic()
            arm, st = self.arm, self.settings
            cfg = arm.cfg; g = cfg['geometry_mm']
            try:
                limits = arm.limits()
            except ArmError:
                limits = [(-90, 90)] * 4
            out = dict(mode=self.mode, allow_hardware=self.allow_hardware, torque=arm.goal is not None, goal=arm.goal,
                       measured=self.measured, busy=self.busy(), auto=bool(self.auto), speed=arm.speed,
                       max_speed=cfg['max_speed_deg_s'], limits=limits, geometry=g, clearance=st['table_clearance_mm'],
                       contact_z=st['contact_z_mm'], min_joint_z=cfg['min_joint_z_mm'], trace=self.trace,
                       timeline=self.timeline, planned=self.pending is not None,
                       motor=arm.motor_deg(self.measured) if self.measured else None, tool_offset=arm.offset,
                       reach=self._reach() if arm.cal else None, error=self.error, log=list(self.log_lines)[-14:],
                       step=None, calib=self._calib_state() if self.mode == 'calib' else None, cube=self._cube_state())
            if self.current:
                c = self.current
                out['step'] = dict(label=c['label'], progress=c['elapsed'] / c['total'], remaining=len(self.queue))
            if self.measured and None not in g.values():
                tip = kin.forward(self.measured, g)[2]
                out.update(tip=tip, pitch=kin.tool_pitch_deg(self.measured), tip_height=tip[2])
            return out

    def to_sim(self):
        with self.lock:
            self._need_idle()
            if self.mode == 'hardware' and self.arm.goal is not None:
                self.log('Left the real arm with torque ON. It keeps holding.')
            self.start_sim()


# POST routes, each takes (twin, body) and returns a dict
ROUTES = {
    'estop': lambda t, b: t.estop(),
    'stop': lambda t, b: t.stop(),
    'move': lambda t, b: dict(duration=t.move(b)),
    'plan': lambda t, b: t.plan(b),
    'run': lambda t, b: dict(duration=t.run_pending()),
    'ik': lambda t, b: dict(joints=t.ik(b['x'], b['y'], b['z'], b.get('pitch', -90))),
    'speed': lambda t, b: t.set_speed(b['speed']),
    'geometry': lambda t, b: t.set_geometry(b),
    'clearance': lambda t, b: t.set_clearance(b['value']),
    'torque_on': lambda t, b: t.torque_on(b.get('confirm')),
    'calib/start': lambda t, b: t.start_calibration(b.get('confirm')),
    'calib/capture': lambda t, b: t.calib_capture(),
    'calib/back': lambda t, b: t.calib_back(),
    'calib/save': lambda t, b: t.calib_save(),
    'hardware': lambda t, b: t.start_hardware(b.get('confirm')),
    'sim': lambda t, b: t.to_sim(),
}
TYPES = {'.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.png': 'image/png', '.txt': 'text/plain'}


class Handler(BaseHTTPRequestHandler):
    twin = None

    def log_message(self, *_):
        pass

    def _send(self, code, body, ctype='application/json'):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header('Content-Type', ctype); self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _file(self, full, ctype):
        with open(full, 'rb') as f:
            self._send(200, f.read(), ctype)

    def do_GET(self):
        path = self.path.split('?')[0]
        if path == '/api/state':
            return self._send(200, self.twin.state())
        if path == '/api/cad':
            return self._send(200, self.twin.cad_info())
        if path.startswith('/mesh/'):
            full = os.path.join(self.twin.mesh_dir(), os.path.basename(path[6:]))
            if not full.lower().endswith('.stl') or not os.path.isfile(full):
                return self._send(404, {'error': 'not found'})
            return self._file(full, 'application/octet-stream')
        full = os.path.normpath(os.path.join(WEB, 'index.html' if path in ('/', '') else path.lstrip('/')))
        if not full.startswith(WEB + os.sep) or not os.path.isfile(full):
            return self._send(404, {'error': 'not found'})
        self._file(full, TYPES.get(os.path.splitext(full)[1], 'text/plain'))

    def do_POST(self):
        # a custom header forces a CORS preflight that this server never answers, so other pages cannot drive the arm
        if self.headers.get('X-Twin') != '1':
            return self._send(403, {'error': 'missing X-Twin header'})
        try:
            body = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))) or b'{}')
        except ValueError:
            return self._send(400, {'error': 'bad JSON'})
        fn = ROUTES.get(self.path[5:]) if self.path.startswith('/api/') else None
        if fn is None:
            return self._send(404, {'error': 'unknown route'})
        try:
            result = fn(self.twin, body) or {}
        except (ArmError, OSError, KeyError, TypeError, ValueError) as exc:
            return self._send(400, {'error': f'Missing value {exc}.' if isinstance(exc, KeyError) else str(exc)})
        self._send(200, dict(result, ok=True))


def lan_ip():
    import socket
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(('10.255.255.255', 1))                          # no packet is sent, only picks the LAN interface
        ip = s.getsockname()[0]; s.close()
        return ip
    except OSError:
        return socket.gethostbyname(socket.gethostname())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--hardware', action='store_true', help='allow switching to the real arm (still asks to confirm)')
    ap.add_argument('--port', type=int, help='web port (default from twin_config.json)')
    ap.add_argument('--no-browser', action='store_true')
    ap.add_argument('--lan', action='store_true', help='serve to other devices on the same network (simulation only)')
    a = ap.parse_args(argv)
    if a.lan and a.hardware:
        ap.error('--lan is simulation only. Drop --hardware.')
    twin = Twin(a.hardware)
    threading.Thread(target=twin.run, daemon=True).start()
    Handler.twin = twin
    port = a.port or twin.settings['port']
    server = ThreadingHTTPServer(('0.0.0.0' if a.lan else '127.0.0.1', port), Handler)
    url = f'http://127.0.0.1:{port}'
    if a.lan:
        print(f'Share this link on the same Wi-Fi:  http://{lan_ip()}:{port}')
        print('Everyone who opens it drives the same simulated arm.')
    print(f"Digital twin at {url}  ({'hardware allowed' if a.hardware else 'simulation only'})")
    print('Ctrl+C here quits. Torque on a real arm stays as it is.')
    if not a.no_browser:
        threading.Timer(0.5, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        with twin.lock:
            if twin.mode == 'hardware' and twin.busy():
                twin.stop('Server closed during a move. Holding.')
        server.server_close()


if __name__ == '__main__':
    main()
