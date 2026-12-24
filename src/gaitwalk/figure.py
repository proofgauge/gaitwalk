"""Smooth organic silhouette drawing for the humanoid rig (supersampled, anti-aliased)."""

from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw

from gaitwalk.rig import PROP, ArmPose, LegPose, Pose, Proportions, rot

Color = tuple[int, int, int]


class Canvas:
    """A supersampled mask/colour canvas with an anatomical-to-pixel transform."""

    def __init__(self, width: int, height: int, ss: int, scale: float, origin: tuple[float, float],
                 facing: int = 1):
        self.w, self.h, self.ss = width, height, ss
        self.scale = scale * ss
        self.ox, self.oy = origin[0] * ss, origin[1] * ss
        self.facing = facing
        self.img = Image.new("L", (width * ss, height * ss), 0)
        self.draw = ImageDraw.Draw(self.img)

    def px(self, pt) -> tuple[float, float]:
        return (self.ox + self.facing * float(pt[0]) * self.scale, self.oy - float(pt[1]) * self.scale)

    def r(self, radius: float) -> float:
        return max(0.6, radius * self.scale)


def _catmull_rom(points: np.ndarray, samples: int = 8, closed: bool = False) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64)
    ext = np.vstack([pts[-1], pts, pts[0], pts[1]]) if closed else np.vstack([pts[0], pts, pts[-1]])
    out = []
    t = np.linspace(0.0, 1.0, samples, endpoint=False)[:, None]
    for i in range(1, len(ext) - 2):
        p0, p1, p2, p3 = ext[i - 1], ext[i], ext[i + 1], ext[i + 2]
        out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t**2
                          + (-p0 + 3 * p1 - 3 * p2 + p3) * t**3))
    out.append(pts[:1] if closed else pts[-1:])
    return np.vstack(out)


def capsule_polygon(points, radii, samples: int = 10, cap_steps: int = 10) -> np.ndarray:
    """Outline of a smooth tapered tube through ``points`` with per-point ``radii``.

    The centre line is smoothed with a Catmull-Rom spline; round caps close both ends.
    """
    pts = np.asarray(points, dtype=np.float64)
    rad = np.asarray(radii, dtype=np.float64)
    if len(pts) == 2:
        pts = np.vstack([pts[0], (pts[0] + pts[1]) / 2, pts[1]])
        rad = np.array([rad[0], (rad[0] + rad[1]) / 2, rad[1]])
    centre = _catmull_rom(pts, samples)
    # radii along the spline (linear per segment)
    rr = np.interp(np.linspace(0, len(rad) - 1, len(centre)), np.arange(len(rad)), rad)
    tang = np.gradient(centre, axis=0)
    norm = np.hypot(tang[:, 0], tang[:, 1])
    norm[norm < 1e-12] = 1.0
    tang /= norm[:, None]
    nrm = np.stack([-tang[:, 1], tang[:, 0]], axis=1)
    left = centre + nrm * rr[:, None]
    right = centre - nrm * rr[:, None]

    def cap(c, t, r, sign):
        a0 = math.atan2(sign * nrm_of(t)[1], sign * nrm_of(t)[0])
        ang = a0 - np.linspace(0, math.pi, cap_steps)
        return c + r * np.stack([np.cos(ang), np.sin(ang)], axis=1)

    def nrm_of(t):
        return np.array([-t[1], t[0]])

    end_cap = cap(centre[-1], tang[-1], rr[-1], 1.0)
    start_cap = cap(centre[0], tang[0], rr[0], -1.0)
    return np.vstack([left, end_cap, right[::-1], start_cap])


def fill_poly(cv: Canvas, poly: np.ndarray, value: int = 255) -> None:
    cv.draw.polygon([cv.px(p) for p in poly], fill=value)


def fill_capsule(cv: Canvas, points, radii, value: int = 255) -> None:
    fill_poly(cv, capsule_polygon(points, radii), value)


def fill_ellipse(cv: Canvas, centre, rx: float, ry: float, angle: float = 0.0, value: int = 255,
                 n: int = 40) -> None:
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    pts = np.stack([rx * np.cos(a), ry * np.sin(a)], axis=1)
    c, s = math.cos(angle), math.sin(angle)
    rotm = np.array([[c, -s], [s, c]])
    fill_poly(cv, pts @ rotm.T + np.asarray(centre), value)


# ------------------------------------------------------------------------------------ parts


def draw_leg(cv: Canvas, leg: LegPose, p: Proportions = PROP, value: int = 255,
             shoe: str = "shoe") -> None:
    hip, knee, ankle = leg.hip, leg.knee, leg.ankle
    # thigh: fuller at the hip, narrowing to the knee; slight forward curve of the quadriceps
    mid_t = hip + (knee - hip) * 0.5 + np.array([0.006, 0.0])
    fill_capsule(cv, [hip + np.array([0.0, 0.03]), mid_t, knee],
                 [p.r_thigh_top * 1.08, p.r_thigh_top * 0.86, p.r_thigh_knee], value)
    # shin: knee, calf belly, narrow ankle
    calf = knee + (ankle - knee) * 0.30 + np.array([-0.004, 0.0])
    low = knee + (ankle - knee) * 0.72
    fill_capsule(cv, [knee, calf, low, ankle], [p.r_thigh_knee, p.r_calf, 0.022, p.r_ankle], value)
    draw_foot(cv, leg, p, value, shoe)


def foot_polygons(leg: LegPose, p: Proportions = PROP, shoe: str = "shoe") -> tuple[np.ndarray, np.ndarray]:
    """The exact sampled shoe and ankle-bridge polygons used by the renderer."""
    ankle, heel, toe = leg.ankle, leg.heel, leg.toe
    th = math.radians(leg.pitch)
    axis = rot(np.array([1.0, 0.0]), th)
    up = rot(np.array([0.0, 1.0]), th)
    sole = 0.015 if shoe == "shoe" else 0.008
    if shoe == "sandal":
        sole = 0.009
    heel_b = heel - up * sole
    toe_b = toe - up * (sole * 0.8)
    toe_tip = toe + axis * 0.012 + up * 0.004
    instep = ankle + axis * 0.045 - up * 0.004
    top_ankle = ankle - axis * 0.012 + up * 0.012
    back = heel - axis * 0.012 + up * 0.012
    poly = np.vstack([
        _catmull_rom(np.vstack([top_ankle, instep, toe + up * 0.012, toe_tip]), 6),
        _catmull_rom(np.vstack([toe_tip, toe_b, (heel_b + toe_b) / 2, heel_b, back]), 6),
        _catmull_rom(np.vstack([back, top_ankle]), 4),
    ])
    # ankle bridge so the foot is never detached from the shin
    bridge = capsule_polygon([ankle + up * 0.03, ankle, ankle - up * 0.012],
                             [p.r_ankle, p.r_ankle, 0.02])
    return poly, bridge



def draw_foot(cv: Canvas, leg: LegPose, p: Proportions = PROP, value: int = 255,
              shoe: str = "shoe") -> None:
    for poly in foot_polygons(leg, p, shoe):
        fill_poly(cv, poly, value)

def draw_arm(cv: Canvas, arm: ArmPose, p: Proportions = PROP, value: int = 255,
             sleeve: float = 1.0) -> None:
    sh, el, wr, _hand = arm.shoulder, arm.elbow, arm.wrist, arm.hand
    fill_capsule(cv, [sh + (sh - el) * 0.08, sh + (el - sh) * 0.5, el],
                 [p.r_upper_arm_top * sleeve, p.r_upper_arm_top * 0.82 * sleeve, p.r_elbow * sleeve], value)
    fore_mid = el + (wr - el) * 0.35
    fill_capsule(cv, [el, fore_mid, wr], [p.r_elbow * 1.08 * sleeve, p.r_elbow * sleeve, p.r_wrist], value)
    # hand: a soft mitt aligned with the hand direction
    hd = arm.hand_dir
    ang = math.atan2(hd[1], hd[0])
    fill_ellipse(cv, wr + hd * 0.030, 0.036, 0.017, ang, value)
    # thumb bump
    side = np.array([hd[1], -hd[0]])
    fill_ellipse(cv, wr + hd * 0.020 - side * 0.012, 0.016, 0.008, ang + 0.5, value)


def torso_outline(pose: Pose, p: Proportions = PROP, build: str = "average", garment: str = "fitted",
                  belly: float = 0.0) -> np.ndarray:
    """Closed side-view torso outline in anatomical coordinates."""
    up, fwd = pose.up, pose.fwd
    hip = pose.hip

    def loc(f, u):
        return hip + fwd * f + up * u

    chest = 0.012 if build == "athletic" else 0.0
    front = [
        (0.040, -0.070),  # lower abdomen / groin front
        (0.050 + belly, 0.020),  # lower belly
        (0.046 + belly * 0.6, 0.110),  # navel
        (0.060 + chest, 0.190),  # chest
        (0.050 + chest * 0.5, 0.250),  # upper chest
        (0.030, 0.292),  # front of neck base
    ]
    back = [
        (-0.036, 0.305),  # back of neck base
        (-0.058, 0.262),  # upper back / shoulder blade
        (-0.060, 0.190),  # mid back
        (-0.050, 0.105),  # lumbar curve
        (-0.072, 0.020),  # seat
        (-0.066, -0.050),  # lower seat
        (-0.020, -0.086),  # crotch back
    ]
    if garment == "coat":
        front = [(f + 0.010, u) for f, u in front]
        back = [(f - 0.012, u) for f, u in back]
    pts = [loc(f, u) for f, u in front] + [loc(f, u) for f, u in back]
    return _catmull_rom(np.array(pts), 7, closed=True)


def draw_torso(cv: Canvas, pose: Pose, p: Proportions = PROP, value: int = 255,
              build: str = "average", garment: str = "fitted", belly: float = 0.0) -> None:
    fill_poly(cv, torso_outline(pose, p, build, garment, belly), value)
    # neck
    nb = pose.neck_base
    head_back = pose.head_c - pose.up * 0.03
    fill_capsule(cv, [nb - pose.up * 0.03, (nb + head_back) / 2, head_back], [0.034, 0.028, 0.028], value)


def head_outline(pose: Pose, p: Proportions = PROP, style: str = "short", n: int = 72) -> np.ndarray:
    """Side-view head profile (facing +x) with forehead, nose, lips, chin and jaw."""
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    # base cranium
    x = p.head_rx * np.cos(a)
    y = p.head_ry * np.sin(a)
    # angle measured from +x (front) counter-clockwise; y up
    prof = np.stack([x, y], axis=1)
    # facial features on the front side: add nose / lips / chin offsets by angle
    deg = np.degrees(a)

    def bump(center, width, amp):
        d = (deg - center + 180) % 360 - 180
        return amp * np.exp(-(d / width) ** 2)

    radial = np.stack([np.cos(a), np.sin(a)], axis=1)
    off = (
        bump(-8, 7, 0.006)  # brow
        + bump(-22, 6, 0.017)  # nose bridge/tip
        + bump(-34, 4, 0.006)  # lips
        + bump(-50, 8, 0.006)  # chin
    )
    prof = prof + radial * off[:, None]
    # flatten the back of the skull slightly and the jaw underside
    ang = pose.head_angle
    c, s = math.cos(-ang), math.sin(-ang)
    rotm = np.array([[c, -s], [s, c]])
    return prof @ rotm.T + pose.head_c


def draw_head(cv: Canvas, pose: Pose, p: Proportions = PROP, value: int = 255, hair: str = "short") -> None:
    fill_poly(cv, head_outline(pose, p), value)
    hp = hair_polygon(pose, p, hair)
    if hp is not None:
        fill_poly(cv, hp, value)
    if hair == "bun":
        a = -pose.head_angle
        bun = pose.head_c + rot(np.array([-p.head_rx * 0.95, p.head_ry * 0.25]), a)
        fill_ellipse(cv, bun, 0.022, 0.020, a, value)
    # ear
    ear = pose.head_c + rot(np.array([-0.010, -0.006]), -pose.head_angle)
    fill_ellipse(cv, ear, 0.009, 0.013, -pose.head_angle, value)


def hair_polygon(pose: Pose, p: Proportions = PROP, style: str = "short") -> np.ndarray | None:
    if style == "none":
        return None
    a = pose.head_angle
    c, s = math.cos(-a), math.sin(-a)
    rotm = np.array([[c, -s], [s, c]])
    rx, ry = p.head_rx, p.head_ry
    thick = {"short": 0.009, "crop": 0.006, "bun": 0.010, "long": 0.012}.get(style, 0.009)
    # cap from the forehead hairline (front, slightly above centre) over the top to the nape
    t = np.linspace(math.radians(38), math.radians(215), 40)
    outer = np.stack([(rx + thick) * np.cos(t), (ry + thick) * np.sin(t)], axis=1)
    inner_t = t[::-1]
    if style == "crop":
        inner = np.stack([(rx - 0.004) * np.cos(inner_t), (ry - 0.004) * np.sin(inner_t)], axis=1)
    else:
        inner = np.stack([(rx - 0.002) * np.cos(inner_t), (ry - 0.002) * np.sin(inner_t)], axis=1)
    pts = np.vstack([outer, inner])
    if style == "bun":
        pass
    return pts @ rotm.T + pose.head_c
