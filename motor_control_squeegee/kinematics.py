"""Arm kinematics for the squeegee configuration (Craig modified DH).

Joint 1 is the base swivel. Joints 2, 3 and 4 are pitch joints with parallel
axes, after the wrist motor was rotated 90 deg. The tool point sits a distance
G along the last link (squeegee edge, pen tip, or 0 for the wrist flange).

DH table (alpha_{i-1}, a_{i-1}, d_i, theta_i)
  1   0     0    d1   theta1
  2   90    a1   0    theta2
  3   0     a2   0    theta3
  4   0     a3   0    theta4
  T   0     G    0    0         (tool frame)

Angles here are SERVO degrees: 0 on every joint = all links vertical.
DH theta = servo angle + (0, 90, 0, 0). Lengths are in mm, table is z = 0.

Closed form, with r the horizontal reach
  r = a1 + a2 cos(t2) + a3 cos(t2 + t3) + G cos(t2 + t3 + t4)
  x = r cos(t1),  y = r sin(t1)
  z = d1 + a2 sin(t2) + a3 sin(t2 + t3) + G sin(t2 + t3 + t4)
  tool pitch from horizontal = t2 + t3 + t4
"""
import math

OFFSET = (0.0, 90.0, 0.0, 0.0)

# "parallel" is the rotated wrist above. "lateral" is the original arm, where the
# joint 4 axis is perpendicular to joints 2 and 3 (Craig alpha_3 = 90 deg). There the
# tool lies along link 3 at joint 4 = 0, and a positive joint 4 swings it to the
# arm's RIGHT (-y in the arm plane frame).
#   reach = G cos(t4),  side = -G sin(t4)
#   r = r4 + reach cos(t2 + t3),  z = z4 + reach sin(t2 + t3)
#   tip = (r c1 - side s1, r s1 + side c1, z)
WRIST = "parallel"


def set_wrist(mode):
    global WRIST
    if mode not in ("parallel", "lateral"):
        raise ValueError("wrist_axis must be 'parallel' or 'lateral', not %r" % (mode,))
    WRIST = mode


class Unreachable(ValueError):
    pass


def _dh(servo_deg):
    return [math.radians(s + o) for s, o in zip(servo_deg, OFFSET)]


def forward(servo_deg, g):
    """Return (joint3, joint4, tip) positions as (x, y, z) tuples."""
    t1, t2, t3, t4 = _dh(servo_deg)
    c1, s1 = math.cos(t1), math.sin(t1)
    t23, t234 = t2 + t3, t2 + t3 + t4
    r3 = g["a1"] + g["a2"] * math.cos(t2)
    z3 = g["d1"] + g["a2"] * math.sin(t2)
    r4 = r3 + g["a3"] * math.cos(t23)
    z4 = z3 + g["a3"] * math.sin(t23)
    if WRIST == "lateral":
        reach, side = g["G"] * math.cos(t4), -g["G"] * math.sin(t4)
        rt = r4 + reach * math.cos(t23)
        zt = z4 + reach * math.sin(t23)
        tip = (rt * c1 - side * s1, rt * s1 + side * c1, zt)
    else:
        rt = r4 + g["G"] * math.cos(t234)
        zt = z4 + g["G"] * math.sin(t234)
        tip = (rt * c1, rt * s1, zt)
    return ((r3 * c1, r3 * s1, z3), (r4 * c1, r4 * s1, z4), tip)


def tool_pitch_deg(servo_deg):
    """Tool angle above the horizontal, in degrees (-90 = pointing straight down)."""
    _, t2, t3, t4 = _dh(servo_deg)
    if WRIST == "lateral":
        return math.degrees(math.asin(max(-1.0, min(1.0, math.cos(t4) * math.sin(t2 + t3)))))
    return math.degrees(t2 + t3 + t4)


def _wrap(servo):
    return [(a + 180) % 360 - 180 for a in servo]


def _pick(found, previous, limits, p, what):
    ok = [s for s in found
          if all(lo - 1e-6 <= a <= hi + 1e-6 for a, (lo, hi) in zip(s, limits))]
    if not ok:
        raise Unreachable("Tip position (%.1f, %.1f, %.1f) mm with %s is out of reach "
                          "within the joint limits." % (*p, what))
    return min(ok, key=lambda s: sum((a - b) ** 2 for a, b in zip(s, previous)))


def _two_link(u, v, l1, l2):
    """Planar 2R solutions (q1, q2) for a point (u, v), elbow both ways."""
    c = (u * u + v * v - l1 * l1 - l2 * l2) / (2 * l1 * l2)
    if abs(c) > 1 + 1e-12:
        return []
    c = max(-1.0, min(1.0, c))
    out = []
    for sign in (1, -1):
        q2 = math.atan2(sign * math.sqrt(1 - c * c), c)
        q1 = math.atan2(v, u) - math.atan2(l2 * math.sin(q2), l1 + l2 * math.cos(q2))
        out.append((q1, q2))
    return out


def _base_options(x, y):
    """Base angle and signed reach. Facing the point, or facing away and reaching back."""
    t1 = math.atan2(y, x)
    rho = math.hypot(x, y)
    return [(t1, rho), (t1 + math.pi, -rho)]


def inverse(p, wrist_deg, g, previous, limits):
    """Servo angles that put the tip at p with joint 4 at wrist_deg (servo degrees).

    Joints 3 and 4 plus the tool form one rigid link of length L at a fixed angle
    delta from link 3, so the problem reduces to a planar 2R solve.
    Up to 4 solutions (base facing or flipped, elbow up or down). The one inside
    limits and closest to previous wins.
    """
    if WRIST == "lateral":
        return _inverse_lateral(p, wrist_deg, g, previous, limits)
    x, y, z = p
    t4 = math.radians(wrist_deg + OFFSET[3])
    ex, ey = g["a3"] + g["G"] * math.cos(t4), g["G"] * math.sin(t4)
    length, delta = math.hypot(ex, ey), math.atan2(ey, ex)
    found = []
    for t1, r in _base_options(x, y):
        for t2, q in _two_link(r - g["a1"], z - g["d1"], g["a2"], length):
            found.append(_wrap([math.degrees(t) - o for t, o in
                                zip((t1, t2, q - delta, t4), OFFSET)]))
    return _pick(found, previous, limits, p, "wrist %.1f deg" % wrist_deg)


def inverse_pitch(p, pitch_deg, g, previous, limits):
    """Servo angles that put the tip at p with the tool at pitch_deg above horizontal.

    This is the squeegee case: hold the blade at a fixed angle to the table.
    Subtract the tool vector to get the wrist point, solve 2R for joints 2 and 3,
    then joint 4 = pitch - theta2 - theta3.
    """
    if WRIST == "lateral":
        # Joints 2 and 3 alone set the tool pitch here, so the pitch cannot be held
        # with the tip position. Joint 4 = 0 keeps the squeegee edge level across the
        # arm and the tool as steep as it gets, so Cartesian moves use that.
        lo, hi = limits[3]
        return _inverse_lateral(p, min(hi, max(lo, 0.0)), g, previous, limits)
    x, y, z = p
    phi = math.radians(pitch_deg)
    found = []
    for t1, r in _base_options(x, y):
        # Pitch is t2 + t3 + t4 in the arm's own plane, so the same formula
        # holds for the flipped base (r < 0 there).
        rw = r - g["G"] * math.cos(phi)
        zw = z - g["G"] * math.sin(phi)
        for t2, t3 in _two_link(rw - g["a1"], zw - g["d1"], g["a2"], g["a3"]):
            t4 = phi - t2 - t3
            found.append(_wrap([math.degrees(t) - o for t, o in
                                zip((t1, t2, t3, t4), OFFSET)]))
    return _pick(found, previous, limits, p, "pitch %.1f deg" % pitch_deg)


def _inverse_lateral(p, wrist_deg, g, previous, limits):
    """Original arm. Joint 4 fixed at wrist_deg. Link 3 plus the tool reach is one link
    of length a3 + G cos(t4) in the arm plane, offset sideways by -G sin(t4)."""
    x, y, z = p
    t4 = math.radians(wrist_deg + OFFSET[3])
    link, side = g["a3"] + g["G"] * math.cos(t4), -g["G"] * math.sin(t4)
    rho2 = x * x + y * y - side * side
    found = []
    if rho2 >= 0:
        for r in (math.sqrt(rho2), -math.sqrt(rho2)):
            t1 = math.atan2(y, x) - math.atan2(side, r)
            for t2, t3 in _two_link(r - g["a1"], z - g["d1"], g["a2"], link):
                found.append(_wrap([math.degrees(t) - o for t, o in
                                    zip((t1, t2, t3, t4), OFFSET)]))
    return _pick(found, previous, limits, p, "wrist %.1f deg" % wrist_deg)
