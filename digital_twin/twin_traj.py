"""Trajectory generator for the twin. Click a point on the table, get IK and a timed path.

Every path is a list of joint vectors sampled at equal time steps with quintic
(minimum-jerk) time scaling s(t) = 10 t^3 - 15 t^4 + 6 t^5, so velocity and
acceleration are zero at both ends. driver.Arm.duration() then stretches the
path so the fastest joint peaks at the set speed.

Modes, blade held at a fixed pitch
  joint  quintic in joint space to the IK solution (fast, tip path is curved)
  line   straight Cartesian line, IK at every sample
  hop    lift to hover height, straight line over, lower to the target
"""
import math

import kinematics as kin
from driver import ArmError

SAMPLES = 120  # per segment; the executor interpolates between samples


def quintic(s):
    return s * s * s * (10 - 15 * s + 6 * s * s)


def joint_segment(q0, q1, n=SAMPLES):
    return [[a + quintic(k / n) * (b - a) for a, b in zip(q0, q1)] for k in range(n + 1)]


def line_segment(arm, q0, p1, pitch, n=SAMPLES):
    """Straight tip line from where q0 puts the tip to p1. IK at every sample, tool pitch
    blended from its start value to pitch."""
    g = arm.geometry()
    p0, f0 = kin.forward(q0, g)[2], kin.tool_pitch_deg(q0)
    path = [list(q0)]
    for k in range(1, n + 1):
        s = quintic(k / n)
        p = [a + s * (b - a) for a, b in zip(p0, p1)]
        try:
            q = arm._inverse(p, f0 + s * (pitch - f0), path[-1])  # pitch blends from the start
        except ArmError as exc:
            raise ArmError('The straight line leaves the reachable space. Use Hop or Joint. (%s)'
                           % exc)
        if max(abs(a - b) for a, b in zip(q, path[-1])) > 8:
            raise ArmError('A straight line to (%.0f, %.0f, %.0f) would flip the arm. Use '
                           'joint mode, or pick a closer point.' % tuple(p1))
        path.append(q)
    return path


def safe_line(arm, q0, p1, pitch, n=SAMPLES):
    """Straight line if it stays on one IK branch, else a joint-space move to the same
    point. Used for the short lift, drop and pull moves near the table."""
    try:
        return line_segment(arm, q0, p1, pitch, n)
    except ArmError:
        return joint_segment(q0, arm._inverse(p1, pitch, q0), n)


def plan(arm, start, targets, mode, pitch, hover):
    """Return [(label, path)] through the target points, starting at joint vector start."""
    if mode not in ('joint', 'line', 'hop'):
        raise ArmError('Unknown trajectory mode %r.' % mode)
    if not targets:
        raise ArmError('Click a point on the table first.')
    g = arm.geometry()
    steps, q = [], list(start)
    for i, p in enumerate(targets):
        label = 'to %.0f, %.0f, %.1f' % tuple(p)
        if mode == 'joint':
            steps.append((label, joint_segment(q, arm._inverse(p, pitch, q))))
        elif mode == 'line':
            steps.append((label, line_segment(arm, q, p, pitch)))
        else:
            here = kin.forward(q, g)[2]
            up = p[2] + hover
            above = [p[0], p[1], up]
            if here[2] > up + 1:  # starting high: swing over in joint space
                steps.append(('above ' + label[3:], joint_segment(q, arm._inverse(above, pitch, q))))
            else:
                lift = safe_line(arm, q, [here[0], here[1], up], pitch, 40)
                # Joint-space swing at hover height: no IK branch flips mid-air.
                steps += [('lift', lift),
                          ('over ' + label[3:], joint_segment(lift[-1], arm._inverse(above, pitch, lift[-1])))]
            steps.append(('down', safe_line(arm, steps[-1][1][-1], p, pitch, 40)))
        q = steps[-1][1][-1]
    return steps


def timeline(arm, steps, every=3):
    """Plan against time for the plots: [[t, q1, q2, q3, q4, x, y, z], ...]."""
    g, out, t0 = arm.cfg['geometry_mm'], [], 0.0
    for _, path in steps:
        total, n = arm.duration(path), len(path) - 1
        for k in list(range(0, n, every)) + [n]:
            tip = kin.forward(path[k], g)[2] if None not in g.values() else (0, 0, 0)
            out.append([round(t0 + total * k / n, 3)] + [round(a, 2) for a in path[k]]
                       + [round(v, 2) for v in tip])
        t0 += total
    return out


def reach_band(arm, z, pitch, step=1.0):
    """Radii on the table plane z that the tip can reach facing forward, as (r_min, r_max)."""
    g, lim = arm.geometry(), arm.limits()
    near = [0.0, -60.0, -60.0, 0.0 if kin.WRIST == 'lateral' else -60.0]
    ok = []
    r = 0.0
    while r <= g['a1'] + g['a2'] + g['a3'] + g['G']:
        try:
            q = arm._inverse((r, 0.0, z), pitch, near)   # includes the tilted-blade fallback
            if (min(kin.forward(q, g)[0][2], kin.forward(q, g)[1][2]) >= arm.cfg.get('min_joint_z_mm', 0)
                    and abs(kin.tool_pitch_deg(q) - pitch) <= 45):   # blade still mostly down
                ok.append(r)
        except (kin.Unreachable, ArmError):
            pass
        r += step
    return (ok[0], ok[-1]) if ok else None


def arc_segment(arm, q0, radius, deg0, deg1, z, pitch, n=SAMPLES * 2):
    """Blade along a circular arc on the table, one smooth quintic pass (no stops)."""
    path = [list(q0)]
    for k in range(1, n + 1):
        a = math.radians(deg0 + quintic(k / n) * (deg1 - deg0))
        q = arm._inverse([radius * math.cos(a), radius * math.sin(a), z], pitch, path[-1])
        if max(abs(x - y) for x, y in zip(q, path[-1])) > 8:
            raise ArmError('The sweep arc would flip the arm. Change the sweep radius.')
        path.append(q)
    return path


def sweep(arm, start, radius, half_deg, z, pitch, hover, cycles):
    """Can't Help Myself style wipe. Hover over one end, drop, arc back and forth, lift."""
    a = math.radians(-half_deg)
    first = [radius * math.cos(a), radius * math.sin(a), z]
    steps = plan(arm, start, [first], 'hop', pitch, hover)
    q, ends = steps[-1][1][-1], (-half_deg, half_deg)
    for c in range(cycles):
        d0, d1 = ends if c % 2 == 0 else ends[::-1]
        steps.append(('sweep %d' % (c + 1), arc_segment(arm, q, radius, d0, d1, z, pitch)))
        q = steps[-1][1][-1]
    here = kin.forward(q, arm.geometry())[2]
    steps.append(('lift', safe_line(arm, q, [here[0], here[1], z + hover], pitch, 40)))
    return steps
