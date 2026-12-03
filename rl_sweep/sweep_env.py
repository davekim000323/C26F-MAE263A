"""MuJoCo env for the squeegee arm: sweep a cube on the table back toward the base.

The arm is exact kinematics (motor_control_squeegee/kinematics.py, parallel wrist,
d1 107.92, a1 37.4, a2 75, a3 80, G 90 mm, joints 0 +-90 deg). The blade (10 cm wide
across the arm, 4.5 cm along the tool) is a MuJoCo mocap body placed by forward
kinematics, so it pushes the cube with real contact while the arm can only go where
the joints allow. Lengths in the env are metres, the kinematics works in mm.

Action  a in [-1, 1]^3 = blade-edge Cartesian step, scaled to STEP_MM per 0.1 s.
        IK picks the blade pitch nearest -90 deg that is reachable (same rule as the
        GUI driver's flexible pitch), then each joint step is capped at MAX_DQ deg.
"""
import math
import os
import sys

try:
    import gymnasium as gym
except ImportError:          # the twin only needs reset/step, not training
    class _Box:
        def __init__(self, low, high, shape, dtype):
            self.low, self.high, self.shape = low, high, shape

        def sample(self):
            return np.random.uniform(self.low, self.high, self.shape)

    class _Env:
        def reset(self, seed=None, options=None):
            if seed is not None or not hasattr(self, 'np_random'):
                self.np_random = np.random.default_rng(seed)

    class gym:  # noqa: N801
        Env = _Env
        spaces = type('spaces', (), {'Box': _Box})
import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'motor_control_squeegee'))
import kinematics as kin  # noqa: E402

kin.set_wrist('parallel')
GEOM = dict(d1=107.92, a1=37.4, a2=75.0, a3=80.0, G=90.0)
LIMITS = [(-90.0, 90.0)] * 4
DT = 0.1            # policy period, s
SUBSTEPS = 25       # physics 4 ms
STEP_MM = 12.0      # max blade step per policy step (120 mm/s)
MAX_DQ = 6.0        # deg per step in the model. The GUI replays the path at its own speed cap
Z_MIN, Z_MAX = 1.0, 70.0   # blade edge height, mm (contact_z 1.0 in the GUI)
CUBE = 0.0125       # half size, m (25 mm cube)
GOAL_R = 0.100      # goal point radius, m
SUCCESS_R = 0.120   # cube centre inside this radius = swept home
LINE_DEV = 15.0     # deg, max angle between a push line and the radial direction
LINE_TOL = 0.015    # m, cube within this of the end point = done
HOME_TIP = (160.0, 0.0, 40.0)
BLADE_L, BLADE_W, BLADE_T = 0.045, 0.100, 0.003

XML = """
<mujoco model="squeegee_sweep">
  <option timestep="0.004" gravity="0 0 -9.81" cone="elliptic" impratio="5"/>
  <visual><global offwidth="960" offheight="720"/><quality shadowsize="2048"/></visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1=".92 .92 .92" rgb2=".86 .86 .86" width="300" height="300"/>
    <material name="grid" texture="grid" texrepeat="12 12"/>
  </asset>
  <worldbody>
    <light pos="0.2 -0.3 0.8" dir="-0.2 0.3 -1" diffuse=".8 .8 .8"/>
    <geom name="table" type="plane" size="0.6 0.6 0.01" material="grid" friction="0.4 0.005 0.0001"/>
    <geom name="base" type="cylinder" size="0.045 0.05" pos="0 0 0.05" rgba=".25 .25 .28 1"/>
    <site name="goal" type="cylinder" size="%(sr)f 0.0005" pos="0 0 0.0005" rgba="0.2 0.7 0.3 0.25"/>
    <body name="cube" pos="0.18 0 %(h)f">
      <freejoint/>
      <geom name="cube" type="box" size="%(h)f %(h)f %(h)f" mass="0.02" rgba=".85 .25 .2 1" friction="0.4 0.005 0.0001"/>
    </body>
    <body name="blade" mocap="true">
      <geom name="blade" type="box" size="%(bl)f %(bw)f %(bt)f" pos="-%(bl)f 0 0" rgba="1 .55 .1 1" friction="0.5 0.005 0.0001"/>
      <geom name="holder" type="box" size="0.0225 0.025 0.01" pos="-0.0675 0 0" rgba=".2 .35 .8 1"/>
    </body>
    <body name="l1" mocap="true"><geom type="capsule" size="0.016 0.5" contype="0" conaffinity="0" rgba=".3 .3 .33 1"/></body>
    <body name="l2" mocap="true"><geom type="capsule" size="0.014 0.5" contype="0" conaffinity="0" rgba=".3 .3 .33 1"/></body>
    <body name="l3" mocap="true"><geom type="capsule" size="0.014 0.5" contype="0" conaffinity="0" rgba=".3 .3 .33 1"/></body>
    <body name="l4" mocap="true"><geom type="capsule" size="0.012 0.5" contype="0" conaffinity="0" rgba=".3 .3 .33 1"/></body>
  </worldbody>
</mujoco>
""" % dict(h=CUBE, sr=SUCCESS_R, bl=BLADE_L / 2, bw=BLADE_W / 2, bt=BLADE_T / 2)


def ik(p_mm, near):
    """GUI driver rule: pitch nearest -90 that works, tie-break by closeness to near."""
    try:
        return kin.inverse_pitch(p_mm, -90.0, GEOM, near, LIMITS)
    except kin.Unreachable:
        pass
    found, first = [], None
    for step in range(2, 181, 2):
        if first is not None and step > first + 12:
            break
        for cand in (-90.0 + step, -90.0 - step):
            if -180.0 <= cand <= 90.0:
                try:
                    q = kin.inverse_pitch(p_mm, cand, GEOM, near, LIMITS)
                except kin.Unreachable:
                    continue
                first = step if first is None else first
                found.append((step + 0.5 * max(abs(a - b) for a, b in zip(q, near)), q))
    if not found:
        return None
    return min(found, key=lambda f: f[0])[1]


def fk_points(q):
    """Base top, shoulder, elbow, wrist, blade edge in metres, plus pitch and yaw (rad)."""
    j3, j4, tip = kin.forward(q, GEOM)
    t1 = math.radians(q[0])
    sh = (GEOM['a1'] * math.cos(t1), GEOM['a1'] * math.sin(t1), GEOM['d1'])
    pts = [np.array(p) / 1000.0 for p in ((0, 0, GEOM['d1']), sh, j3, j4, tip)]
    return pts, math.radians(kin.tool_pitch_deg(q)), t1


def _quat_from_mat(m):
    qt = np.zeros(4)
    mujoco.mju_mat2Quat(qt, np.asarray(m, dtype=float).ravel())
    return qt


def blade_pose(tip, pitch, yaw):
    """Blade frame x = tool direction, y = across the arm. This is Rz(yaw) Ry(-pitch)."""
    qz = (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))
    qy = (math.cos(-pitch / 2), 0.0, math.sin(-pitch / 2), 0.0)
    q = np.array([qz[0] * qy[0], -qz[3] * qy[2], qz[0] * qy[2], qz[3] * qy[0]])
    return tip, q


def seg_pose(a, b):
    d = b - a
    L = np.linalg.norm(d) + 1e-9
    z = d / L
    x = np.cross([0, 0, 1.0], z) if abs(z[2]) < 0.99 else np.array([1.0, 0, 0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return (a + b) / 2, _quat_from_mat(np.column_stack([x, y, z])), L / 2


INWARD_P = float(os.environ.get('LINE_INWARD_P', '0.6'))   # share of inward line goals


class SweepEnv(gym.Env):
    metadata = {'render_modes': ['rgb_array'], 'render_fps': 10}

    def __init__(self, reward='staged', max_steps=80, render_mode=None, seed=None,
                 spawn_r=(0.150, 0.210), spawn_az_deg=40.0, randomize=True, line_frac=0.0):
        self.model = mujoco.MjModel.from_xml_string(XML)
        self.data = mujoco.MjData(self.model)
        self.reward_kind = reward
        self.max_steps = max_steps
        self.render_mode = render_mode
        self.spawn_r, self.spawn_az = spawn_r, math.radians(spawn_az_deg)
        self.randomize = randomize
        self.line_frac = line_frac   # share of episodes with a free goal point (push along a line)
        self._renderer = None
        m = self.model
        self.mocap = {n: m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)]
                      for n in ('blade', 'l1', 'l2', 'l3', 'l4')}
        self.cube_geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, 'cube')
        self.link_geoms = [m.body_geomadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)]
                           for n in ('l1', 'l2', 'l3', 'l4')]
        self.goal_site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, 'goal')
        self.action_space = gym.spaces.Box(-1.0, 1.0, (3,), np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (22,), np.float32)

    # ---- arm placement ----
    def _place_arm(self, q, links=False):
        pts, pitch, yaw = fk_points(q)
        pos, quat = blade_pose(pts[4], pitch, yaw)
        self.data.mocap_pos[self.mocap['blade']] = pos
        self.data.mocap_quat[self.mocap['blade']] = quat
        if not links:
            return pts[4], pitch
        for k, (a, b) in enumerate(zip(pts[:-1], pts[1:])):
            if k == 3:   # wrist to holder top, not to the blade edge
                u = (b - a) / np.linalg.norm(b - a)
                b = b - u * BLADE_L
            c, qt, half = seg_pose(np.array(a, float), np.array(b, float))
            mid = self.mocap['l%d' % (k + 1)]
            self.data.mocap_pos[mid] = c
            self.data.mocap_quat[mid] = qt
            self.model.geom_size[self.link_geoms[k]][1] = max(half, 1e-3)
        return pts[4], pitch

    # ---- gym API ----
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        options = options or {}
        mujoco.mj_resetData(self.model, self.data)
        if self.randomize:
            self.model.geom_friction[self.cube_geom][0] = rng.uniform(0.25, 0.6)
            self.model.body_mass[self.model.geom_bodyid[self.cube_geom]] = rng.uniform(0.01, 0.05)
        if 'cube_xy' in options:
            cx, cy = options['cube_xy']
        else:
            r = rng.uniform(*self.spawn_r)
            az = rng.uniform(-self.spawn_az, self.spawn_az)
            cx, cy = r * math.cos(az), r * math.sin(az)
        yaw = options.get('cube_yaw', rng.uniform(-math.pi / 4, math.pi / 4))
        self.data.qpos[0:3] = [cx, cy, CUBE]
        self.data.qpos[3:7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        az0 = math.atan2(cy, cx)
        self.goal = np.array([GOAL_R * math.cos(az0), GOAL_R * math.sin(az0)])
        self.line = False
        if 'goal_xy' in options:
            self.goal, self.line = np.array(options['goal_xy'], float), True
        elif self.line_frac and rng.uniform() < self.line_frac:
            # The blade face always faces the base (yaw = tip azimuth), so it can only push
            # along the radial line, inward or outward, give or take a few degrees.
            r0, az0c = math.hypot(cx, cy), math.atan2(cy, cx)
            for _ in range(50):
                sign = -1.0 if rng.uniform() < INWARD_P else 1.0
                ang = az0c + (0.0 if sign > 0 else math.pi) + math.radians(rng.uniform(-LINE_DEV, LINE_DEV))
                dist = rng.uniform(0.04, 0.10)
                g = np.array([cx, cy]) + dist * np.array([math.cos(ang), math.sin(ang)])
                rg, ag = np.linalg.norm(g), abs(math.atan2(g[1], g[0]))
                if 0.10 <= rg <= 0.225 and ag <= math.radians(60):
                    self.goal, self.line = g, True
                    break
        self.start_xy = np.array([cx, cy])
        self.model.site_pos[self.goal_site][:2] = [0, 0]
        home = options.get('home_tip', HOME_TIP)
        self.q = list(ik(home, [0.0, -30.0, -30.0, -30.0]))
        self.tip_cmd = np.array(home, float)
        self.tip, self.pitch = self._place_arm(self.q, links=True)
        mujoco.mj_forward(self.model, self.data)
        self.steps = 0
        self.prev_action = np.zeros(3, np.float32)
        self.prev_phi = None
        self.cube_r0 = math.hypot(cx, cy)
        self.dq = np.zeros(4)
        return self._obs(), {}

    def _cube(self):
        return self.data.qpos[0:3].copy(), self.data.qpos[3:7].copy()

    def pull_point(self):
        """Where the blade edge should be: just outside the cube, radially, on the table."""
        c, _ = self._cube()
        if self.line:      # behind the cube, opposite the push direction
            d = self.goal - c[:2]
            n = np.linalg.norm(d)
            rad = -d / n if n > 1e-4 else c[:2] / (np.linalg.norm(c[:2]) + 1e-9)
        else:
            rad = c[:2] / (np.linalg.norm(c[:2]) + 1e-9)
        return np.array([*(c[:2] + rad * (CUBE + 0.006)), 0.002])

    def line_dev(self):
        """Distance of the cube from the start-to-goal line, m."""
        c = self.data.qpos[0:2]
        d = self.goal - self.start_xy
        n = np.linalg.norm(d) + 1e-9
        return float(abs(d[0] * (c[1] - self.start_xy[1]) - d[1] * (c[0] - self.start_xy[0])) / n)

    def _obs(self):
        c, qc = self._cube()
        yaw = 2 * math.atan2(qc[3], qc[0])
        t = self.tip
        return np.concatenate([
            t / 0.25, [self.pitch / math.pi * 2],
            c[:2] / 0.25, (c[:2] - t[:2]) / 0.1, [(c[2] - CUBE) / 0.02],
            self.goal / 0.25, (self.goal - c[:2]) / 0.1,
            [math.sin(4 * yaw), math.cos(4 * yaw)],
            np.array(self.q) / 90.0, self.prev_action]).astype(np.float32)

    def step(self, action):
        a = np.clip(np.asarray(action, float), -1, 1)
        q0 = np.array(self.q)
        # Shrink the Cartesian step until every joint stays under the speed cap, so the
        # blade follows the commanded line (no per-joint clipping, which bends the path).
        def solve(scale):
            target = self.tip_cmd + scale * a * STEP_MM
            target[2] = np.clip(target[2], Z_MIN, Z_MAX)
            qn = ik(tuple(target), self.q)
            if qn is not None and np.max(np.abs(np.array(qn) - q0)) <= MAX_DQ + 1e-9:
                return np.array(qn), target
            return None
        q1, best = None, solve(1.0)
        if best is None:                      # binary search the largest step that fits
            lo, hi = 0.0, 1.0
            for _ in range(5):
                mid = (lo + hi) / 2
                got = solve(mid)
                if got is None:
                    hi = mid
                else:
                    lo, best = mid, got
        if best is not None:
            q1, self.tip_cmd = best
        if q1 is None:
            # IK branch or pitch jump: move toward it along the joint-space line, capped
            qn = ik(tuple(self.tip_cmd + a * STEP_MM * 0.25), self.q)
            dq = (np.array(qn) - q0) if qn is not None else np.zeros(4)
            m = np.max(np.abs(dq))
            q1 = q0 + (dq * (MAX_DQ / m) if m > MAX_DQ else dq)
            tip = np.array(kin.forward(list(q1), GEOM)[2])
            if tip[2] < Z_MIN - 0.2:          # never drive the blade into the table
                q1, tip = q0, np.array(kin.forward(list(q0), GEOM)[2])
            self.tip_cmd = tip
        dq = q1 - q0
        for k in range(SUBSTEPS):
            s = (k + 1) / SUBSTEPS
            self.tip, self.pitch = self._place_arm(list(q0 + s * dq), links=k == SUBSTEPS - 1)
            mujoco.mj_step(self.model, self.data)
        self.q = list(q1)
        self.dq = dq
        self.steps += 1
        r, success, info = self._reward(a)
        self.prev_action = a.astype(np.float32)
        c, _ = self._cube()
        lost = np.linalg.norm(c[:2]) > 0.30 or c[2] < -0.01
        terminated = bool(success or lost)
        truncated = self.steps >= self.max_steps
        info.update(success=success, cube=c, q=list(self.q), tip=self.tip.copy())
        return self._obs(), float(r), terminated, truncated, info

    # ---- rewards ----
    def _terms(self):
        c, _ = self._cube()
        d_reach = float(np.linalg.norm(self.tip - self.pull_point()))
        d_goal = float(np.linalg.norm(c[:2] - self.goal))
        r_c = float(np.linalg.norm(c[:2]))
        success = (d_goal < LINE_TOL) if self.line else (r_c < SUCCESS_R)
        return c, d_reach, d_goal, r_c, success

    def _reward(self, a):
        c, d_reach, d_goal, r_c, success = self._terms()
        kind = self.reward_kind
        info = dict(d_reach=d_reach, d_goal=d_goal)
        if kind == 'sparse':
            return float(success), success, info
        if kind in ('staged', 'staged_smooth'):
            # ManiSkill PullCube-v1 dense reward, normalised by its max of 3
            reach = 1 - math.tanh(5 * d_reach)
            reached = d_reach < 0.01
            r = reach + reached * (1 - math.tanh(5 * d_goal))
            if success:
                r = 3.0
            r /= 3.0
            if kind == 'staged_smooth':
                # IsaacLab-style action_rate_l2 and joint_vel_l2, plus a knock penalty
                r -= 0.01 * float(np.sum((a - self.prev_action) ** 2))
                r -= 0.002 * float(np.sum((self.dq / MAX_DQ) ** 2))
                if not reached and r_c > self.cube_r0 + 0.01:
                    r -= 0.1
            return r, success, info
        if kind == 'staged_k20':
            # same structure, tanh slope scaled to our 0.1 m workspace and a soft gate
            reach = 1 - math.tanh(20 * d_reach)
            gate = 1 - math.tanh(max(0.0, d_reach - 0.005) * 60)
            r = (reach + gate * (1 - math.tanh(10 * d_goal))) / 3.0
            if success:
                r = 1.0
            return r, success, info
        if kind in ('pbrs', 'pbrs_smooth', 'pbrs_goal'):
            # potential-based shaping (Ng, Harada, Russell 1999) on a sparse success reward.
            # pbrs_goal drops the line term: the start point is not in the observation, so
            # d_perp made the reward non-Markov. Reaching the goal is what success measures.
            use_line = self.line and kind != 'pbrs_goal'
            phi = -(d_reach + 2.0 * d_goal + (1.5 * self.line_dev() if use_line else 0.0)) / 0.1
            g = 0.99
            prev = phi if self.prev_phi is None else self.prev_phi
            r = (g * phi - prev) + (10.0 if success else 0.0)
            self.prev_phi = phi
            if kind in ('pbrs_smooth', 'pbrs_goal'):
                # IsaacLab action_rate_l2 and joint_vel_l2 style penalties for the real motors
                r -= 0.3 * float(np.sum((a - self.prev_action) ** 2))
                r -= 0.05 * float(np.sum((self.dq / MAX_DQ) ** 2))
            return r, success, info
        raise ValueError(kind)

    def render(self):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, 480, 640)
            self._cam = mujoco.MjvCamera()
            self._cam.lookat[:] = [0.13, 0, 0.03]
            self._cam.distance, self._cam.azimuth, self._cam.elevation = 0.62, 205, -32
        self._renderer.update_scene(self.data, self._cam)
        return self._renderer.render()
