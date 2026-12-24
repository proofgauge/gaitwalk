"""Humanoid side-view rig: anthropometric proportions, analytic 2-bone IK and gait kinematics.

All lengths are fractions of the figure's standing height (stature = 1). Coordinates are
anatomical: ``x`` points forward (the direction the figure faces) and ``y`` points up, with the
ground at ``y = 0``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np


@dataclass(frozen=True)
class Proportions:
    """Segment lengths and silhouette radii as fractions of stature (adult, about 7.5 heads)."""

    thigh: float = 0.245
    shin: float = 0.236
    upper_arm: float = 0.170
    forearm: float = 0.150
    hip_half_sep: float = 0.020
    shoulder_half_sep: float = 0.018
    foot_len: float = 0.150
    heel_len: float = 0.038
    ankle_h: float = 0.040

    r_thigh_top: float = 0.045
    r_thigh_knee: float = 0.029
    r_calf: float = 0.031
    r_ankle: float = 0.018
    r_upper_arm_top: float = 0.027
    r_elbow: float = 0.020
    r_wrist: float = 0.0135

    shoulder_rise: float = 0.272  # shoulder joint above the hip joint, along the torso
    neck_rise: float = 0.312
    head_rise: float = 0.400  # head centre above the hip joint
    head_rx: float = 0.056
    head_ry: float = 0.066


PROP = Proportions()


# ------------------------------------------------------------------------------------ maths


def rot(v, ang: float) -> np.ndarray:
    c, s = math.cos(ang), math.sin(ang)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def smoothstep(a: float, b: float, x):
    t = np.clip((np.asarray(x, dtype=np.float64) - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _reach_inputs(root, target):
    """Validated finite 2-D displacement, without a fabricated zero direction."""
    try:
        if np.iscomplexobj(root) or np.iscomplexobj(target):
            raise ValueError
        origin = np.asarray(root, dtype=np.float64)
        endpoint = np.asarray(target, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("root and target must be finite 2-D points") from exc
    if origin.shape != (2,) or endpoint.shape != (2,):
        raise ValueError("root and target must be finite 2-D points")
    if not np.all(np.isfinite(origin)) or not np.all(np.isfinite(endpoint)):
        raise ValueError("root and target must be finite 2-D points")
    with np.errstate(over="ignore", invalid="ignore"):
        delta = endpoint - origin
    distance = math.hypot(*delta)
    if not math.isfinite(distance):
        raise ValueError("root-to-target distance is not representable")
    return origin, endpoint, delta, distance


def _reach_length(value, name: str, *, allow_zero: bool = False) -> float:
    try:
        if np.ndim(value) != 0 or np.iscomplexobj(value):
            raise ValueError
        length = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite scalar length") from exc
    if not math.isfinite(length) or length < 0 or (length == 0 and not allow_zero):
        raise ValueError(f"{name} must be a finite {'nonnegative' if allow_zero else 'positive'} length")
    return length


def _unit_displacement(delta: np.ndarray) -> np.ndarray:
    """Normalize even a nonzero subnormal displacement without underflow."""
    scaled = delta / float(np.max(np.abs(delta)))
    return scaled / math.hypot(*scaled)


def two_bone_ik(root, target, l1: float, l2: float, bend: str = "forward") -> np.ndarray:
    """Analytic two-bone IK returning the middle joint (knee or elbow).

    ``bend="forward"`` places the joint on the +x side of the root-to-target line (knees);
    ``bend="back"`` places it on the -x side (elbows). The points and lengths must be
    finite, lengths positive, and the target reachable. A coincident target has
    no unique bend direction and is rejected. Use :func:`clamp_reach` if projection
    into a caller-selected reachable interval is intended.
    """
    l1 = _reach_length(l1, "l1")
    l2 = _reach_length(l2, "l2")
    root, target, d, dist = _reach_inputs(root, target)
    if bend not in ("forward", "back"):
        raise ValueError("bend must be 'forward' or 'back'")
    if dist == 0.0:
        raise ValueError("coincident root and target have no bend direction")
    minimum, maximum = abs(l1 - l2), l1 + l2
    if not math.isfinite(maximum):
        raise ValueError("combined bone length is not representable")
    # Allow only floating-point rounding at the physical limits, never
    # silently solve for a substantially different endpoint.
    endpoint_ulp = math.ulp(max(float(np.max(np.abs(root))), float(np.max(np.abs(target)))))
    # A large world-coordinate ULP must not excuse a sizable fraction of
    # a small bone. Reject geometry whose necessary precision is absent.
    coordinate_roundoff = min(4 * endpoint_ulp, 1e-10 * min(l1, l2))
    if ((dist < minimum and minimum - dist > max(4 * math.ulp(minimum), 4 * math.ulp(dist), coordinate_roundoff))
            or (dist > maximum and dist - maximum > max(4 * math.ulp(maximum), 4 * math.ulp(dist), coordinate_roundoff))):
        raise ValueError("target is outside the two-bone reach interval")
    reach = min(maximum, max(minimum, dist))
    u = d / dist if dist >= np.finfo(np.float64).tiny else _unit_displacement(d)

    if reach == maximum or reach == minimum:
        # The two bend choices coincide at a collinear tangent limit.
        sign = -1.0 if reach == minimum and l1 < l2 else 1.0
        with np.errstate(over="ignore", invalid="ignore"):
            middle = root + sign * l1 * u
    else:
        # Keep the existing arithmetic for ordinary interior targets where
        # the old artificial reach clipping did not change the solve.
        cos_a = math.nan
        if reach == dist and minimum + 1e-6 <= reach <= maximum * 0.9999:
            numerator = l1 * l1 + reach * reach - l2 * l2
            denominator = 2.0 * l1 * reach
            if math.isfinite(numerator) and math.isfinite(denominator) and denominator > 0.0:
                cos_a = numerator / denominator
        if not math.isfinite(cos_a) or not -1.0 <= cos_a <= 1.0:
            # Scaled, factored difference avoids overflow and cancellation
            # close to the true folded/extended limits.
            scale = max(l1, l2, reach)
            a, b, r = l1 / scale, l2 / scale, reach / scale
            if a == 0.0 or r == 0.0:
                raise ValueError("bone lengths and reach cannot be resolved at floating-point precision")
            cos_a = (r + ((l1 - l2) / scale / r) * (a + b)) / (2.0 * a)
        if not math.isfinite(cos_a) or abs(cos_a) > 1.0 + 64 * math.ulp(1.0):
            raise ValueError("bone lengths and reach cannot be resolved at floating-point precision")
        ang = math.acos(float(np.clip(cos_a, -1.0, 1.0)))
        with np.errstate(over="ignore", invalid="ignore"):
            c1 = root + l1 * rot(u, ang)
            c2 = root + l1 * rot(u, -ang)

        def leftness(c):
            v = c - root
            return u[0] * v[1] - u[1] * v[0]

        # For a limb hanging down (u ~ (0, -1)) the left-hand side of u is +x: forward.
        fwd, back = (c1, c2) if leftness(c1) >= leftness(c2) else (c2, c1)
        middle = fwd if bend == "forward" else back

    # Refuse numerically unrepresentable geometry rather than returning
    # a finite but anatomically false middle joint (e.g. a rounded-away bone).
    if not np.all(np.isfinite(middle)):
        raise ValueError("IK middle joint is not representable")
    coordinate_ulp = math.ulp(max(float(np.max(np.abs(root))), float(np.max(np.abs(target))),
                                 float(np.max(np.abs(middle)))))
    for actual, required in ((math.hypot(*(middle - root)), l1), (math.hypot(*(target - middle)), l2)):
        tolerance = max(1e-12 * required, 8 * math.ulp(required), min(8 * coordinate_ulp, 1e-10 * required))
        if not math.isfinite(actual) or actual == 0.0 or abs(actual - required) > tolerance:
            raise ValueError("bone lengths cannot be preserved at floating-point precision")
    return middle


def clamp_reach(root, target, max_len: float, min_len: float = 0.0) -> np.ndarray:
    """Project a finite target into a validated radial interval.

    At a coincident target and positive minimum, choose the downward
    direction deterministically. Do not divide a unit vector by epsilon.
    """
    max_len = _reach_length(max_len, "max_len", allow_zero=True)
    min_len = _reach_length(min_len, "min_len", allow_zero=True)
    if min_len > max_len:
        raise ValueError("min_len must not exceed max_len")
    root, target, d, dist = _reach_inputs(root, target)
    # Preserve reachable points themselves. Reconstructing root + delta
    # can erase a small target next to a very distant root.
    if min_len <= dist <= max_len:
        return target.copy()
    radius = max_len if dist > max_len else min_len
    if radius == 0.0:
        return root.copy()
    if dist == 0.0:
        step = np.array([0.0, -radius])
    else:
        ratio = radius / dist
        # Retain the old arithmetic in its well-conditioned domain; if
        # the ratio under/overflows, normalize first, then scale.
        if math.isfinite(ratio) and ratio >= np.finfo(np.float64).tiny:
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                step = d * ratio
        else:
            step = _unit_displacement(d) * radius
        step_length = math.hypot(*step)
        if (not math.isfinite(step_length) or step_length == 0.0
                or abs(step_length - radius) > max(1e-12 * radius, 8 * math.ulp(radius))):
            step = _unit_displacement(d) * radius
    with np.errstate(over="ignore", invalid="ignore"):
        endpoint = root + step
    if not np.all(np.isfinite(endpoint)):
        raise ValueError("projected target is not representable")
    actual_delta = endpoint - root
    actual = math.hypot(*actual_delta)
    coordinate_ulp = math.ulp(max(float(np.max(np.abs(root))), float(np.max(np.abs(endpoint)))))
    tolerance = max(8 * math.ulp(radius), 8 * math.ulp(actual),
                    min(8 * coordinate_ulp, 1e-10 * radius))
    # Projection onto a positive boundary means that boundary's radius,
    # not merely any point inside the radial interval (including zero).
    if (not math.isfinite(actual) or actual == 0.0 or abs(actual - radius) > tolerance
            or math.hypot(*(actual_delta - step)) > tolerance):
        raise ValueError("projected reach is not representable at this root")
    return endpoint


# ------------------------------------------------------------------------------ gait styles


@dataclass(frozen=True)
class GaitStyle:
    """Biomechanical parameters of a locomotion style."""

    name: str = "walk"
    speed: float = 0.76  # statures per second
    cadence: float = 1.80  # steps per second
    duty: float = 0.62  # share of the cycle each foot spends on the ground
    clearance: float = 0.045  # swing-foot lift
    bob: float = 0.015  # pelvis vertical bob amplitude
    lean: float = 0.035  # torso forward lean, radians
    stance_x: float = 0.0  # shift of the stance window relative to the hip
    knee_lift: float = 0.0
    arm_swing_deg: float = 22.0
    elbow_deg: float = 18.0
    elbow_flex_deg: float = 16.0
    heel_strike_deg: float = 15.0
    toe_off_deg: float = -46.0

    @property
    def stride(self) -> float:
        """Distance covered in one full cycle (two steps)."""
        return 2.0 * self.speed / self.cadence

    @property
    def cycle_hz(self) -> float:
        return self.cadence / 2.0

    def scaled(self, speed: float = 1.0, stride: float = 1.0, lean: float | None = None) -> GaitStyle:
        """Return a copy with speed / stride multipliers and an optional lean override (deg)."""
        return replace(
            self,
            speed=self.speed * speed,
            cadence=self.cadence * speed / max(stride, 1e-3),
            lean=self.lean if lean is None else math.radians(lean),
        )


WALK = GaitStyle()
SPRINT = GaitStyle(
    name="sprint", speed=2.6, cadence=4.1, duty=0.30, clearance=0.13, bob=0.028, lean=0.23,
    stance_x=-0.07, arm_swing_deg=50.0, elbow_deg=85.0, elbow_flex_deg=10.0,
    heel_strike_deg=-6.0, toe_off_deg=-55.0,
)
MARCH = GaitStyle(
    name="march", speed=0.70, cadence=1.90, duty=0.64, clearance=0.06, bob=0.010, lean=0.0,
    knee_lift=0.03, arm_swing_deg=15.0, elbow_deg=12.0, elbow_flex_deg=6.0, heel_strike_deg=10.0,
)
STYLES = {"walk": WALK, "sprint": SPRINT, "march": MARCH}


# ------------------------------------------------------------------------------------- feet


def _swing_progress(u):
    """Swing interpolation that leaves and lands with the (backward) stance velocity."""
    k = 0.30
    return (1 + k) * (3 * u**2 - 2 * u**3) - k * u


def foot_track(psi, style: GaitStyle):
    """Foot reference position relative to the hip's ground projection.

    Returns ``(x, pitch_deg, contact)``. ``pitch_deg > 0`` means toes up (heel strike), ``< 0``
    means heel up (toe-off).
    """
    duty, stride, _v = style.duty, style.stride, style.speed
    xf = style.stance_x + stride * duty / 4.0  # touchdown ahead of the hip
    xb = xf - stride * duty  # toe-off behind the hip
    psi = np.mod(psi, 1.0)
    stance = psi < duty
    s = np.clip(psi / duty, 0.0, 1.0)
    u = np.clip((psi - duty) / (1.0 - duty), 0.0, 1.0)
    x = np.where(stance, xf - stride * psi, xb + (xf - xb) * _swing_progress(u))

    hs, to = style.heel_strike_deg, style.toe_off_deg
    p_st = np.where(
        s < 0.16,
        hs * (1.0 - smoothstep(0.0, 0.16, s)),
        np.where(s < 0.62, 0.0, to * smoothstep(0.62, 1.0, s) ** 1.3),
    )
    cruise = 4.0
    p_sw = to + (cruise - to) * smoothstep(0.0, 0.45, u) + (hs - cruise) * smoothstep(0.60, 1.0, u)
    pitch = np.where(stance, p_st, p_sw)
    return x, pitch, stance


def foot_lift(psi, style: GaitStyle):
    duty = style.duty
    psi = np.mod(psi, 1.0)
    u = np.clip((psi - duty) / (1.0 - duty), 0.0, 1.0)
    lift = style.clearance * np.sin(np.pi * u**0.85) ** 1.2 + style.knee_lift * np.sin(np.pi * u) ** 2
    return np.where(psi < duty, 0.0, lift)


SOLE = 0.015  # sole thickness below the heel / toe reference points


def foot_points(ref_x: float, lift: float, pitch_deg: float, p: Proportions = PROP):
    """Ankle, heel and toe for a foot whose reference point is at ``ref_x`` and lowest sole at ``lift``."""
    th = math.radians(pitch_deg)
    back = 0.028  # ankle is behind the foot reference origin (which sits near the heel)
    heel_l = np.array([-p.heel_len, -p.ankle_h])
    toe_l = np.array([p.foot_len - p.heel_len, -p.ankle_h + 0.006])
    ankle_l = np.array([-back, 0.0])
    org = np.array([0.0, -p.ankle_h])
    heel_r = rot(heel_l - ankle_l, th)
    toe_r = rot(toe_l - ankle_l, th)
    org_r = rot(org - ankle_l, th)
    lowest = min(heel_r[1], toe_r[1] - 0.004, org_r[1]) - SOLE
    ankle = np.array([ref_x - back * 0.3, lift - lowest])
    return ankle, ankle + heel_r, ankle + toe_r


# ------------------------------------------------------------------------------------- poses


@dataclass
class LegPose:
    hip: np.ndarray
    knee: np.ndarray
    ankle: np.ndarray
    heel: np.ndarray
    toe: np.ndarray
    pitch: float
    contact: bool
    sole_y: float
    phase: float


@dataclass
class ArmPose:
    shoulder: np.ndarray
    elbow: np.ndarray
    wrist: np.ndarray
    hand: np.ndarray
    hand_dir: np.ndarray


@dataclass
class Pose:
    """A fully solved figure pose in anatomical coordinates (x forward, y up, stature units)."""

    hip: np.ndarray
    shoulder_mid: np.ndarray
    neck_base: np.ndarray
    head_c: np.ndarray
    head_angle: float
    lean: float
    up: np.ndarray
    fwd: np.ndarray
    legs: dict = field(default_factory=dict)
    arms: dict = field(default_factory=dict)


def leg_pose(hip: np.ndarray, psi: float, style: GaitStyle, p: Proportions = PROP) -> LegPose:
    x, pitch, contact = foot_track(psi, style)
    lift = float(foot_lift(psi, style))
    ankle, heel, toe = foot_points(hip[0] + float(x), lift, float(pitch), p)
    ankle_c = clamp_reach(hip, ankle, (p.thigh + p.shin) * 0.992, abs(p.thigh - p.shin) + 0.01)
    if not np.allclose(ankle_c, ankle):
        shift = ankle_c - ankle
        ankle, heel, toe = ankle_c, heel + shift, toe + shift
    knee = two_bone_ik(hip, ankle, p.thigh, p.shin, bend="forward")
    return LegPose(hip=np.array(hip, float), knee=knee, ankle=ankle, heel=heel, toe=toe,
                   pitch=float(pitch), contact=bool(contact), sole_y=lift, phase=float(psi % 1.0))


def arm_fk(shoulder, angle_deg: float, elbow_deg: float, p: Proportions = PROP) -> ArmPose:
    """Arm from joint angles. ``angle_deg``: upper arm from straight down, positive forward."""
    a = math.radians(angle_deg)
    elbow = shoulder + p.upper_arm * np.array([math.sin(a), -math.cos(a)])
    fa = math.radians(angle_deg + elbow_deg)
    fd = np.array([math.sin(fa), -math.cos(fa)])
    wrist = elbow + p.forearm * fd
    ha = fa + math.radians(10.0)
    hd = np.array([math.sin(ha), -math.cos(ha)])
    return ArmPose(np.array(shoulder, float), elbow, wrist, wrist + 0.050 * hd, hd)


def arm_ik(shoulder, hand_target, p: Proportions = PROP, bend: str = "back",
           hand_angle_deg: float | None = None) -> ArmPose:
    """Arm reaching for a hand position (the wrist target is derived from the hand)."""
    shoulder = np.asarray(shoulder, float)
    hand_target = np.asarray(hand_target, float)
    d = hand_target - shoulder
    n = float(math.hypot(*d)) or 1.0
    wrist_t = hand_target - d / n * 0.045
    wrist = clamp_reach(shoulder, wrist_t, (p.upper_arm + p.forearm) * 0.99)
    elbow = two_bone_ik(shoulder, wrist, p.upper_arm, p.forearm, bend=bend)
    fd = wrist - elbow
    fd = fd / (float(math.hypot(*fd)) or 1.0)
    if hand_angle_deg is not None:
        a = math.radians(hand_angle_deg)
        fd = np.array([math.sin(a), -math.cos(a)])
    hand = wrist + 0.050 * fd
    return ArmPose(shoulder, elbow, wrist, hand, fd)


def pelvis_motion(phi: float, style: GaitStyle) -> tuple[float, float]:
    """Pelvis height offset and forward lean pulse at gait phase ``phi`` (cycles)."""
    # lowest around double support (just after each heel strike), highest at mid-stance
    bob = -style.bob * math.cos(4.0 * math.pi * (phi - 0.06))
    return bob, style.lean


def build_locomotion_pose(phi: float, style: GaitStyle, p: Proportions = PROP,
                         arm_hold: dict | None = None, head_pitch_deg: float = 0.0) -> Pose:
    """Solve a walking / running / marching pose at gait phase ``phi`` in cycles."""
    bob, lean = pelvis_motion(phi, style)
    hip_y = p.ankle_h + (p.thigh + p.shin) * 0.985 + bob - 0.012
    if style.name == "sprint":
        hip_y += 0.004
    hip = np.array([0.0, hip_y])
    up = np.array([math.sin(lean), math.cos(lean)])
    fwd = np.array([math.cos(lean), -math.sin(lean)])
    shoulder_mid = hip + p.shoulder_rise * up
    neck_base = hip + p.neck_rise * up
    head_c = hip + p.head_rise * up + np.array([0.008, 0.0])
    head_angle = lean * 0.55 + math.radians(head_pitch_deg)

    legs = {}
    for side, off in (("near", 0.0), ("far", 0.5)):
        h = hip + np.array([p.hip_half_sep * (1 if side == "near" else -1), 0.0])
        legs[side] = leg_pose(h, phi + off, style, p)

    arms = {}
    swing = math.cos(2.0 * math.pi * phi)  # +1: near leg forward -> near arm back
    for side in ("near", "far"):
        sgn = 1.0 if side == "near" else -1.0
        sh = shoulder_mid + fwd * p.shoulder_half_sep * sgn - up * 0.012
        arm_phase = sgn * swing  # near arm: +swing means leg forward => arm swings back
        ang = -style.arm_swing_deg * arm_phase - math.degrees(lean) * 0.6
        fwd_amt = max(0.0, -arm_phase)
        elb = style.elbow_deg + style.elbow_flex_deg * fwd_amt + math.degrees(lean) * 0.5
        if style.name == "sprint":
            elb = style.elbow_deg + style.elbow_flex_deg * math.sin(2 * math.pi * phi) * sgn
        if arm_hold and side in arm_hold:
            arms[side] = arm_hold[side](sh)
        else:
            arms[side] = arm_fk(sh, ang, elb, p)
    return Pose(hip=hip, shoulder_mid=shoulder_mid, neck_base=neck_base, head_c=head_c,
                head_angle=head_angle, lean=lean, up=up, fwd=fwd, legs=legs, arms=arms)
