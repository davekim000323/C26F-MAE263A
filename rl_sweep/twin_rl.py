"""Cube sweep planner for the digital twin (2026-12-03).

plan_steps(arm, start, cube_xy_mm, policy, goal_xy_mm) returns [(label, joint path)] for Twin._queue, so every
GUI check (joint limits, blade floor, speed cap, lag watch, dead-man) runs on every sample before anything moves.

rl        PPO policy rolled out in the MuJoCo model from the clicked cube, blade path then played open loop on the
          arm, predicted cube path shown in the GUI. Needs numpy and mujoco.
scripted  fallback, no extra packages. Hop over the cube, drop just outside it, pull straight in, lift.
"""
import math, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
POLICY_FILE = os.path.join(HERE, 'policy.npz')              # sweep home
POLICY_LINE_FILE = os.path.join(HERE, 'policy_line.npz')    # push start to end point
HOVER = 40.0          # mm, the training start height
CUBE_MM = 25.0
GAP_MM = 6.0          # blade edge this far outside the cube face
END_R_MM = 118.0      # scripted pull ends with the blade here (cube centre near 100 mm)
LEAD_M = 0.008        # RL goal lead past the end point, see rollout()
SUB = 4               # path samples per 0.1 s policy step
LINE_DEV_DEG = 15.0
_policies = {}


class PolicyNP:
    """SB3 MlpPolicy mean action with numpy only (export_policy.py writes the npz)"""

    def __init__(self, path):
        d = np.load(path)
        n = len([k for k in d.files if k.startswith('W') and k != 'Wout'])
        self.layers = [(d[f'W{i}'], d[f'b{i}']) for i in range(n)]
        self.out = (d['Wout'], d['bout'])

    def __call__(self, obs):
        h = np.asarray(obs, dtype=np.float64)
        for W, b in self.layers:
            h = np.tanh(W @ h + b)
        return np.clip(self.out[0] @ h + self.out[1], -1.0, 1.0)


def load_policy(path):
    if not os.path.exists(path):
        raise RuntimeError(f'{os.path.basename(path)} is missing next to twin_rl.py. Use the scripted mode.')
    if path not in _policies:
        _policies[path] = PolicyNP(path)
    return _policies[path]


def rollout(cube_xy_mm, policy='rl', geometry=None, cube_yaw=0.0, goal_xy_mm=None):
    """run the policy in the MuJoCo model, dict(q, cube [[x, y] mm], success, steps)"""
    import sweep_env as se
    from scripted import scripted_action, scripted_line_action
    if geometry:
        se.GEOM.update({k: float(v) for k, v in geometry.items()})
    env = se.SweepEnv(reward='sparse', randomize=False)
    cx, cy = cube_xy_mm[0] / 1000.0, cube_xy_mm[1] / 1000.0
    opts = dict(cube_xy=(cx, cy), cube_yaw=cube_yaw)
    if goal_xy_mm is not None:
        gx, gy = goal_xy_mm[0] / 1000.0, goal_xy_mm[1] / 1000.0
        if policy == 'rl':
            # the policy stops once the cube is inside its 15 mm success radius, about 12 mm short. Aim 8 mm past.
            n = math.hypot(gx - cx, gy - cy) or 1.0
            gx, gy = gx + LEAD_M * (gx - cx) / n, gy + LEAD_M * (gy - cy) / n
        opts['goal_xy'] = (gx, gy)
    obs, _ = env.reset(seed=0, options=opts)
    if policy == 'rl':
        act = load_policy(POLICY_LINE_FILE if goal_xy_mm is not None and os.path.exists(POLICY_LINE_FILE) else POLICY_FILE)
    else:
        phase, fn = [0], scripted_line_action if goal_xy_mm is not None else scripted_action
        act = lambda o: fn(env, phase)
    qs, cube, info = [list(env.q)], [list(env.data.qpos[0:2] * 1000.0)], dict(success=False)
    for _ in range(env.max_steps):
        obs, _, term, trunc, info = env.step(act(obs))
        qs.append(list(env.q)); cube.append([float(v) for v in env.data.qpos[0:2] * 1000.0])
        if term or trunc:
            break
    ok = bool(info['success'])
    if goal_xy_mm is not None:                                 # judged on the end point the person picked
        ok = math.hypot(cube[-1][0] - goal_xy_mm[0], cube[-1][1] - goal_xy_mm[1]) < 15.0
    return dict(q=qs, cube=cube, success=ok, steps=len(qs) - 1)


def densify(pts, sub=SUB):
    out = [list(pts[0])]
    for a, b in zip(pts, pts[1:]):
        out += [[x + k / sub * (y - x) for x, y in zip(a, b)] for k in range(1, sub + 1)]
    return out


def snap_goal(cube_xy_mm, goal_xy_mm):
    """the blade face always faces the base, so it pushes only along the radial line through the cube (about 15 deg).
    Returns the goal, moved inward or onto the radial line if needed, and a note for the log."""
    c, g = [float(v) for v in cube_xy_mm], [float(v) for v in goal_xy_mm]
    d = (g[0] - c[0], g[1] - c[1]); L = math.hypot(*d)
    if L < 20.0:
        raise ValueError('Put the end point at least 20 mm from the cube.')
    rc = math.hypot(*c); u = (c[0] / rc, c[1] / rc)
    s = d[0] * u[0] + d[1] * u[1]
    ang = math.degrees(math.acos(max(-1.0, min(1.0, abs(s) / L))))
    note = None
    if s > 0:                                                  # inward pushes only, the task the policy learned
        g = [c[0] - s * u[0], c[1] - s * u[1]]; s = -s; ang = 0.0
        note = 'End point moved to the inward side of the cube. The push runs toward the base only.'
    if ang > LINE_DEV_DEG:
        if abs(s) < 20.0:
            raise ValueError(f'The blade can only push toward or away from the base. That end point is {ang:.0f} deg '
                             'off that line. Pick a point closer to it.')
        g = [c[0] + s * u[0], c[1] + s * u[1]]
        note = (f'End point moved onto the radial line. It was {ang:.0f} deg off, and the blade pushes only toward or '
                'away from the base.')
    rg = math.hypot(*g)
    if rg > 225.0:
        raise ValueError(f'The end point must be 100 to 225 mm from the base. It is at {rg:.0f} mm.')
    if rg < 100.0:                                             # clamp an inward goal too close to the base
        f = (rc - 100.0) / max(rc - rg, 1e-6)
        g = [c[0] + (g[0] - c[0]) * f, c[1] + (g[1] - c[1]) * f]
        if math.hypot(g[0] - c[0], g[1] - c[1]) < 20.0:
            raise ValueError('The cube is too close to the base for an inward push. Put it past 120 mm.')
    return g, note


def plan_steps(arm, start, cube_xy_mm, policy='rl', goal_xy_mm=None):
    """steps for Twin._queue plus info for the GUI. goal None = sweep the cube home, else push it to that point"""
    import kinematics as kin
    import twin_traj
    x, y = float(cube_xy_mm[0]), float(cube_xy_mm[1])
    r, az = math.hypot(x, y), math.degrees(math.atan2(y, x))
    if not 130.0 <= r <= 220.0 or abs(az) > 55:
        raise ValueError(f'Put the cube 130 to 220 mm from the base and within 55 deg of the front. It is at r '
                         f'{r:.0f} mm, {az:.0f} deg.')
    g = arm.cfg['geometry_mm']
    note = None
    if goal_xy_mm is not None:
        goal_xy_mm, note = snap_goal((x, y), goal_xy_mm)
    ro = rollout((x, y), 'rl', geometry=g, goal_xy_mm=goal_xy_mm) if policy == 'rl' else None
    if ro is not None and not ro['success']:
        policy = 'fallback'                                    # the policy missed in the model, do not play it
    what = 'sweep cube' if goal_xy_mm is None else 'push cube'
    if policy == 'rl':
        q0 = ro['q'][0]
        steps = twin_traj.plan(arm, start, [list(kin.forward(q0, g)[2])], 'hop', kin.tool_pitch_deg(q0), HOVER)
        qe = steps[-1][1][-1]
        if max(abs(a - b) for a, b in zip(qe, q0)) > 0.2:
            steps.append(('to sweep start', twin_traj.joint_segment(qe, q0)))
        steps.append((what + ' (RL)', densify(ro['q'])))
        info = dict(success=ro['success'], policy_steps=ro['steps'], track=densify(ro['cube']), end=ro['cube'][-1],
                    used='rl')
    else:
        if goal_xy_mm is None:
            ux, uy = -x / r, -y / r                            # toward the base
            k = END_R_MM - CUBE_MM / 2 - GAP_MM
            end_c = [-k * ux, -k * uy]
        else:
            dx, dy = goal_xy_mm[0] - x, goal_xy_mm[1] - y
            L = math.hypot(dx, dy); ux, uy = dx / L, dy / L
            end_c = list(goal_xy_mm)
        back = CUBE_MM / 2 + GAP_MM
        z = arm.cfg.get('min_tip_z_mm', 0.5) + 0.5
        steps = twin_traj.plan(arm, start, [[x - back * ux, y - back * uy, z]], 'hop', -90.0, HOVER)
        qe = steps[-1][1][-1]
        end = [end_c[0] - back * ux, end_c[1] - back * uy, z]
        steps.append((what + ' (IK)', twin_traj.safe_line(arm, qe, end, kin.tool_pitch_deg(qe))))
        info = dict(success=None, track=None, used=policy, end=end_c)
    info.update(goal=goal_xy_mm, note=note)
    qe = steps[-1][1][-1]
    tip = kin.forward(qe, g)[2]
    steps.append(('lift', twin_traj.safe_line(arm, qe, [tip[0], tip[1], tip[2] + HOVER], kin.tool_pitch_deg(qe), 30)))
    return steps, info
