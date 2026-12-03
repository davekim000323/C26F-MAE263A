"""Scripted sweep-to-cube (the fallback). Same action interface as the RL policy:
hop over the cube at 40 mm, drop just outside it, pull it radially to the goal, lift."""
import numpy as np
from sweep_env import STEP_MM, CUBE


def scripted_action(env, phase):
    tip = env.tip_cmd / 1000.0
    pp = env.pull_point()
    c = env.data.qpos[0:2]
    if phase[0] == 0:            # travel at hover height to above the pull point
        tgt = np.array([pp[0], pp[1], 0.040])
        if np.linalg.norm(tgt[:2] - tip[:2]) < 0.004:
            phase[0] = 1
    elif phase[0] == 1:          # lower to the table
        tgt = np.array([pp[0], pp[1], 0.001])
        if tip[2] < 0.003:
            phase[0] = 2
    else:                        # pull toward the goal, blade kept just outside the cube
        rad = c / (np.linalg.norm(c) + 1e-9)
        tgt = np.array([*(c - rad * 0.03 + rad * (CUBE + 0.004)), 0.001])
        if np.linalg.norm(c) < 0.11:
            tgt = np.array([*(env.goal - 0.0), 0.001])
    a = (tgt - tip) * 1000.0 / STEP_MM
    return np.clip(a, -1, 1)


def scripted_line_action(env, phase):
    """Push the cube along the start-to-goal line: get behind it, drop, push to the goal."""
    tip = env.tip_cmd / 1000.0
    c = env.data.qpos[0:2]
    d = env.goal - env.start_xy
    u = d / (np.linalg.norm(d) + 1e-9)
    back = CUBE + 0.006
    if phase[0] == 0:
        p = env.start_xy - u * back
        tgt = np.array([p[0], p[1], 0.040])
        if np.linalg.norm(tgt[:2] - tip[:2]) < 0.004:
            phase[0] = 1
    elif phase[0] == 1:
        p = env.start_xy - u * back
        tgt = np.array([p[0], p[1], 0.001])
        if tip[2] < 0.003:
            phase[0] = 2
    else:
        # re-aim every step from where the cube is now, so a cube that drifts off the line
        # is steered back toward the end point instead of pushed along the old line
        dg = env.goal - c
        L = np.linalg.norm(dg)
        ug = dg / (L + 1e-9)
        p = c - ug * back + ug * min(0.012, L)
        tgt = np.array([p[0], p[1], 0.001])
    return np.clip((tgt - tip) * 1000.0 / STEP_MM, -1, 1)
