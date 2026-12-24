"""Costume pieces and props: cloaks, hoods, tunics, togas, helmets, shields, pila, umbrellas."""

from __future__ import annotations

import math

import numpy as np

from gaitwalk.cloth import VerletChain
from gaitwalk.figure import (
    Canvas,
    _catmull_rom,
    capsule_polygon,
    fill_capsule,
    fill_ellipse,
    fill_poly,
)
from gaitwalk.rig import PROP, Pose, Proportions, rot

TAU = 6.283185307179586


def _perp_back(tangent: np.ndarray) -> np.ndarray:
    n = np.array([-tangent[1], tangent[0]])
    return n if n[0] < 0 else -n


class CloakSim:
    """A cloak seen in profile: leading edge follows the back, trailing edge is a verlet chain."""

    def __init__(self, length: float = 0.60, segments: int = 12, damping: float = 0.955):
        self.chain = VerletChain((0.0, 0.8), segments, length, direction=(-0.45, -1.0), damping=damping,
                                 gravity=6.0)
        self.length = length
        self.t = 0.0

    def anchor(self, pose: Pose) -> np.ndarray:
        return pose.shoulder_mid - pose.fwd * 0.052 + pose.up * 0.022

    def step(self, pose: Pose, dt: float, wind: float, body_vx: float = 0.0) -> None:
        # apparent wind = real wind minus the figure's own forward speed (drag streams backward)
        self.t += dt
        w = (wind - 0.55 * body_vx, 0.0)
        self.chain.step(self.anchor(pose), dt, wind=w, floor=0.03)

    def polygon(self, pose: Pose, flare: float = 1.0) -> np.ndarray:
        trail = self.chain.points
        a = trail[0]
        n = len(trail)
        s_arr = np.linspace(0, 1, n)
        # travelling ripple along the cloth, stronger toward the hem
        ripple = 0.018 * flare * s_arr**1.5 * np.sin(TAU * (1.6 * self.t - 1.3 * s_arr))
        lead = []
        for i in range(n):
            s = s_arr[i]
            # leading edge falls from the shoulder along the back, draping over the seat
            p = a + np.array([0.0, -1.0]) * self.length * 0.92 * s
            p = p + pose.fwd * (0.030 * math.sin(math.pi * min(1.0, s * 1.4)))
            lead.append(p)
        lead = np.array(lead)
        width = 0.045 + 0.13 * flare * s_arr**1.1
        trail_adj = trail.copy()
        for i in range(n):
            d = trail_adj[i] - lead[i]
            dist = float(np.hypot(*d))
            dirv = d / dist if dist > 1e-6 else np.array([-1.0, 0.0])
            if dirv[0] > -0.2:
                dirv = np.array([-1.0, dirv[1] * 0.3])
                dirv /= np.hypot(*dirv)
            if dist < width[i]:
                trail_adj[i] = lead[i] + dirv * width[i]
            nrm = np.array([-dirv[1], dirv[0]])
            trail_adj[i] = trail_adj[i] + nrm * ripple[i]
        hem_mid = (lead[-1] + trail_adj[-1]) / 2 + np.array([0.0, -0.020])
        hem_q = lead[-1] * 0.3 + trail_adj[-1] * 0.7 + np.array([0.0, 0.012])
        hem = _catmull_rom(np.vstack([trail_adj[-1], hem_q, hem_mid, lead[-1]]), 6)
        front_top = a + pose.fwd * 0.050 + pose.up * 0.000
        return np.vstack([[front_top], lead, hem[::-1], trail_adj[::-1]])


def draw_cloak(cv: Canvas, sim: CloakSim, pose: Pose, flare: float = 1.0, value: int = 255) -> None:
    fill_poly(cv, sim.polygon(pose, flare), value)
    # shoulder mantle wrapping over the upper back and chest
    a = sim.anchor(pose)
    fill_ellipse(cv, a + pose.fwd * 0.025 - pose.up * 0.012, 0.062, 0.034, -pose.lean, value)


def draw_hood(cv: Canvas, pose: Pose, p: Proportions = PROP, value: int = 255, wind: float = 0.0) -> None:
    c = pose.head_c
    a = -pose.head_angle
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    rx, ry = p.head_rx, p.head_ry
    # outer hood: from the brow, over the crown, to the nape, with a pointed back
    t = np.linspace(math.radians(12), math.radians(200), 40)
    outer = np.stack([(rx + 0.024) * np.cos(t), (ry + 0.024) * np.sin(t)], axis=1)
    outer = outer @ R.T + c
    brow = outer[0]
    nape = outer[-1]
    peak = nape + np.array([-0.050, -0.012 - 0.004 * wind])
    sh_back = pose.shoulder_mid - pose.fwd * 0.080 - pose.up * 0.030
    sh_front = pose.shoulder_mid + pose.fwd * 0.052 - pose.up * 0.035
    throat = pose.neck_base + pose.fwd * 0.040 - pose.up * 0.010
    chin = c + np.array([rx * 0.55, -ry * 0.95])
    face_low = c + np.array([rx * 1.02, -ry * 0.30])
    back = _catmull_rom(np.vstack([nape, peak, peak + np.array([0.012, -0.045]), sh_back]), 6)
    collar = _catmull_rom(np.vstack([sh_back, pose.shoulder_mid - pose.up * 0.07, sh_front]), 5)
    front = _catmull_rom(np.vstack([sh_front, throat, chin, face_low, brow]), 5)
    fill_poly(cv, np.vstack([outer, back, collar, front]), value)


def draw_tunic_skirt(cv: Canvas, pose: Pose, legs: dict, length: float = 0.15, flare: float = 0.02,
                     value: int = 255, sway: float = 0.0) -> None:
    """Short skirt hanging from the hips to mid-thigh, hem following the stride."""
    hip = pose.hip
    hem_y = hip[1] - length
    front_knee = legs["near"].knee
    back_knee = legs["far"].knee
    f_push = max(0.0, front_knee[0] - hip[0]) * 0.35
    b_push = min(0.0, back_knee[0] - hip[0]) * 0.35
    top_f = hip + pose.fwd * 0.052
    top_b = hip - pose.fwd * 0.080
    hem_f = np.array([hip[0] + 0.070 + flare + f_push + sway, hem_y + 0.012 * (f_push > 0.01)])
    hem_b = np.array([hip[0] - 0.092 - flare + b_push + sway, hem_y])
    hem_m = np.array([(hem_f[0] + hem_b[0]) / 2, hem_y - 0.018])
    pts = np.vstack([
        _catmull_rom(np.vstack([top_f + np.array([0, 0.05]), top_f, hem_f]), 5),
        _catmull_rom(np.vstack([hem_f, hem_m, hem_b]), 5),
        _catmull_rom(np.vstack([hem_b, top_b, top_b + np.array([0, 0.05])]), 5),
    ])
    fill_poly(cv, pts, value)


def draw_coat_tails(cv: Canvas, pose: Pose, chain_pts: np.ndarray | None, value: int = 255) -> None:
    hip = pose.hip
    top_b = hip - pose.fwd * 0.070 + pose.up * 0.06
    if chain_pts is None:
        tail_end = hip - pose.fwd * 0.11 + np.array([0, -0.17])
        pts = np.vstack([top_b, tail_end, tail_end + pose.fwd * 0.05, hip - pose.fwd * 0.03 + np.array([0, -0.02])])
        fill_poly(cv, pts, value)
        return
    back = chain_pts
    front = back + pose.fwd * 0.045
    pts = np.vstack([back, front[::-1], [top_b]])
    fill_poly(cv, pts, value)


def draw_toga(cv: Canvas, pose: Pose, value: int = 255) -> None:
    """Long draped robe from the shoulders to the ankles with a sinus fold over the near arm."""
    hip = pose.hip
    feet_y = 0.012
    top_f = pose.shoulder_mid + pose.fwd * 0.045 - pose.up * 0.02
    top_b = pose.shoulder_mid - pose.fwd * 0.060 - pose.up * 0.01
    hem_f = np.array([hip[0] + 0.105, feet_y])
    hem_b = np.array([hip[0] - 0.125, feet_y])
    hem_m = np.array([hip[0] - 0.005, feet_y - 0.004])
    pts = np.vstack([
        _catmull_rom(np.vstack([top_f, hip + pose.fwd * 0.070, hem_f]), 6),
        _catmull_rom(np.vstack([hem_f, hem_m, hem_b]), 5),
        _catmull_rom(np.vstack([hem_b, hip - pose.fwd * 0.085, top_b]), 6),
        _catmull_rom(np.vstack([top_b, pose.shoulder_mid + pose.up * 0.01, top_f]), 4),
    ])
    fill_poly(cv, pts, value)
    # draped fold across the chest (sinus) adds a shoulder mass
    fill_capsule(cv, [top_b + pose.up * 0.005, pose.shoulder_mid - pose.up * 0.05 + pose.fwd * 0.01,
                      hip + pose.fwd * 0.045 + pose.up * 0.02], [0.030, 0.034, 0.026], value)


def draw_helmet(cv: Canvas, pose: Pose, p: Proportions = PROP, value: int = 255, crest: bool = True) -> None:
    """Imperial Gallic helmet in profile: bowl, brow peak, cheek guard, flared neck guard."""
    c = pose.head_c
    a = -pose.head_angle
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    rx, ry = p.head_rx, p.head_ry
    local = [
        (rx * 1.02, ry * 0.10),  # brow front
        (rx * 0.98, ry * 0.62),
        (rx * 0.55, ry * 1.08),
        (-rx * 0.10, ry * 1.20),
        (-rx * 0.72, ry * 1.02),
        (-rx * 1.08, ry * 0.55),
        (-rx * 1.18, -ry * 0.05),
        (-rx * 1.62, -ry * 0.42),  # neck guard flare
        (-rx * 1.70, -ry * 0.70),
        (-rx * 1.20, -ry * 0.66),
        (-rx * 0.92, -ry * 0.40),
        (-rx * 0.62, -ry * 0.52),
        (-rx * 0.30, -ry * 1.02),  # cheek guard bottom
        (rx * 0.12, -ry * 1.00),
        (rx * 0.26, -ry * 0.42),
        (rx * 0.22, ry * 0.02),
        (rx * 0.70, ry * 0.02),
    ]
    pts = _catmull_rom(np.array([[x, y] for x, y in local]), 4, closed=True)
    fill_poly(cv, pts @ R.T + c, value)
    # brow peak projecting forward
    brow = np.array([(rx * 0.70, ry * 0.30), (rx * 1.30, ry * 0.20), (rx * 1.26, ry * 0.06), (rx * 0.72, ry * 0.10)])
    fill_poly(cv, brow @ R.T + c, value)
    if crest:
        # longitudinal horsehair crest on a crest box
        tc = np.linspace(math.radians(175), math.radians(8), 30)
        base = np.stack([(rx * 0.98) * np.cos(tc), ry * 1.12 + (ry * 0.10) * np.sin(tc)], axis=1)
        top = np.stack([(rx * 1.10) * np.cos(tc[::-1]), ry * 1.12 + (ry * 0.62) * np.sin(tc[::-1]) ** 0.8], axis=1)
        fill_poly(cv, np.vstack([base, top]) @ R.T + c, value)
        knob = np.array([-rx * 0.05, ry * 1.12])
        fill_ellipse(cv, knob @ R.T + c, 0.010, 0.012, a, value)


def draw_shield(cv: Canvas, arm, pose: Pose, value: int = 255) -> np.ndarray:
    """Curved rectangular scutum carried on the far arm, in front of the body."""
    cx = arm.wrist[0] + 0.035
    cy = pose.hip[1] + 0.085
    hw, hh = 0.036, 0.215
    ys = np.linspace(-hh, hh, 14)
    bulge = 0.012 * (1 - (ys / hh) ** 2)
    left = np.stack([cx - hw - bulge, cy + ys], axis=1)
    right = np.stack([cx + hw + bulge, cy + ys[::-1]], axis=1)
    poly = np.vstack([left, right])
    fill_poly(cv, poly, value)
    return poly


def draw_pilum(cv: Canvas, arm, value: int = 255) -> None:
    """Javelin held upright in the near hand, slightly tilted back."""
    grip = arm.wrist + arm.hand_dir * 0.028
    tilt = math.radians(-6.0)
    d = np.array([math.sin(tilt), math.cos(tilt)])
    top = grip + d * 0.62
    bot = grip - d * 0.36
    fill_capsule(cv, [bot, top], [0.0055, 0.0050], value)
    tip = top + d * 0.075
    n = np.array([d[1], -d[0]])
    fill_poly(cv, np.vstack([top + n * 0.011, tip, top - n * 0.011, top - d * 0.02]), value)
    fill_capsule(cv, [top - d * 0.01, top + d * 0.03], [0.008, 0.007], value)


def umbrella_geometry(arm, pose: Pose):
    grip = arm.wrist + arm.hand_dir * 0.02
    top = grip + np.array([0.012, 0.50])
    return grip, top


def draw_umbrella(cv: Canvas, arm, pose: Pose, value: int = 255, wind: float = 0.0) -> None:
    grip, top = umbrella_geometry(arm, pose)
    fill_capsule(cv, [grip - np.array([0.0, 0.045]), top + np.array([0.002, 0.035])], [0.0045, 0.004], value)
    # hooked handle
    hook = grip - np.array([0.0, 0.045])
    fill_capsule(cv, [hook, hook + np.array([-0.018, -0.012]), hook + np.array([-0.022, 0.004])],
                 [0.0045, 0.004, 0.0035], value)
    R = 0.27
    tilt = math.radians(-4.0 + 1.5 * wind)
    ang = np.linspace(math.radians(8), math.radians(172), 48)
    dome = np.stack([R * np.cos(ang), R * 0.50 * np.sin(ang)], axis=1)
    # scalloped lower edge between ribs
    # underside: lower rim seen from slightly below, scalloped between the ribs
    scallop = 0.010 * np.abs(np.sin(np.linspace(0, 6 * math.pi, len(ang))))
    edge = np.stack([R * 0.97 * np.cos(ang), 0.20 * R * 0.50 * np.sin(ang) - 0.050 - scallop], axis=1)
    local = np.vstack([dome, edge[::-1]])
    c, s = math.cos(tilt), math.sin(tilt)
    local = local @ np.array([[c, s], [-s, c]]).T
    fill_poly(cv, local + top, value)
    # rib tips
    for k in range(7):
        a = math.radians(8 + (172 - 8) * k / 6)
        tipp = np.array([R * math.cos(a), R * 0.50 * math.sin(a) - 0.012])
        tipp = tipp @ np.array([[c, s], [-s, c]]).T + top
        fill_capsule(cv, [tipp, tipp - np.array([0, 0.012])], [0.003, 0.002], value)


def draw_bag(cv: Canvas, pose: Pose, swing: float, value: int = 255) -> None:
    """Messenger bag on the far hip with a strap across the chest."""
    hip = pose.hip
    c = hip - pose.fwd * 0.085 + np.array([swing * 0.01, -0.075])
    fill_poly(cv, np.array([c + [-0.045, 0.035], c + [0.045, 0.035], c + [0.050, -0.040], c + [-0.050, -0.040]]),
              value)
    strap_top = pose.shoulder_mid + pose.fwd * 0.035
    fill_capsule(cv, [strap_top, (strap_top + c) / 2 + pose.fwd * 0.02, c + np.array([0.03, 0.03])],
                 [0.006, 0.006, 0.006], value)


def scarf_polygon(chain_pts: np.ndarray, width: float = 0.016) -> np.ndarray:
    pts = chain_pts
    tang = np.gradient(pts, axis=0)
    n = np.hypot(tang[:, 0], tang[:, 1])
    n[n < 1e-9] = 1
    tang = tang / n[:, None]
    nrm = np.stack([-tang[:, 1], tang[:, 0]], axis=1)
    w = np.linspace(width, width * 0.6, len(pts))[:, None]
    return np.vstack([pts + nrm * w, (pts - nrm * w)[::-1]])


__all__ = ["CloakSim", "draw_cloak", "draw_hood", "draw_tunic_skirt", "draw_coat_tails", "draw_toga",
           "draw_helmet", "draw_shield", "draw_pilum", "draw_umbrella", "draw_bag", "scarf_polygon",
           "capsule_polygon", "rot"]
