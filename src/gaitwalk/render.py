"""Scene assembly: backgrounds, figure masks, rim lighting, shadows, weather and crowds."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
from PIL import Image, ImageFilter

from gaitwalk import wardrobe as wd
from gaitwalk.cloth import VerletChain
from gaitwalk.figure import (
    Canvas,
    draw_arm,
    draw_head,
    draw_leg,
    draw_torso,
    fill_capsule,
    fill_ellipse,
    fill_poly,
)
from gaitwalk.presets import FigureLook, Preset, get_preset
from gaitwalk.rig import PROP, Pose, arm_fk, arm_ik, build_locomotion_pose, leg_pose

TAU = 2.0 * math.pi


@dataclass
class RenderOptions:
    speed: float = 1.0
    stride: float = 1.0
    lean: float | None = None  # degrees
    crowd: int | None = None
    cloak: float = 1.0  # cloak fullness / flutter multiplier
    ss: int | None = None
    seed: int = 7
    grounded_walk: bool = False  # experimental civilian walking contact path


# ------------------------------------------------------------------------------- utilities


def _blur(mask: np.ndarray, radius: float) -> np.ndarray:
    if radius <= 0:
        return mask
    img = Image.fromarray(np.clip(mask * 255.0, 0, 255).astype(np.uint8), "L")
    return np.asarray(img.filter(ImageFilter.GaussianBlur(radius)), dtype=np.float32) / 255.0


def _shift(mask: np.ndarray, dx: int, dy: int) -> np.ndarray:
    out = np.zeros_like(mask)
    h, w = mask.shape
    xs0, xs1 = max(0, dx), min(w, w + dx)
    ys0, ys1 = max(0, dy), min(h, h + dy)
    if xs0 >= xs1 or ys0 >= ys1:
        return out
    out[ys0:ys1, xs0:xs1] = mask[ys0 - dy:ys1 - dy, xs0 - dx:xs1 - dx]
    return out


def _hash(i: np.ndarray, seed: int) -> np.ndarray:
    x = np.sin(i * 12.9898 + seed * 78.233) * 43758.5453
    return x - np.floor(x)


def _rgb(c) -> np.ndarray:
    return np.asarray(c, dtype=np.float32) / 255.0


# ------------------------------------------------------------------------------ background


def background(preset: Preset, w: int, h: int, t: float, distance: float, seed: int) -> np.ndarray:
    sc = preset.scene
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    horizon = sc.horizon
    k = np.clip(yy / horizon, 0, 1) ** 1.35
    img = _rgb(sc.sky_top)[None, None, :] * (1 - k[..., None]) + _rgb(sc.sky_horizon)[None, None, :] * k[..., None]
    img = np.broadcast_to(img, (h, w, 3)).copy()

    aspect = w / h
    gx, gy = sc.glow_pos
    d2 = ((xx - gx) * aspect) ** 2 + (yy - gy) ** 2
    glow = np.exp(-d2 / (2 * sc.glow_radius**2))
    img += glow[..., None] * _rgb(sc.glow)[None, None, :] * (0.55 if not sc.stage else 0.42)
    if sc.glow_radius > 0.3 and preset.slug in ("casual-stroll",):
        sun = np.exp(-d2 / (2 * 0.045**2))
        img += sun[..., None] * np.array([1.0, 0.92, 0.75], np.float32) * 0.9

    if sc.stage:
        # spotlight cone from above
        cone_c = 0.52 + 0.0 * xx
        half = 0.10 + 0.30 * yy
        cone = np.clip(1.0 - np.abs(xx - cone_c) * aspect / half, 0, 1) ** 0.8
        img += cone[..., None] * np.array([0.30, 0.20, 0.11], np.float32) * np.clip(yy * 1.3, 0, 1)[..., None]
        # curtain folds
        folds = 0.5 + 0.5 * np.sin(xx * TAU * 14.0)
        curtain = (yy < horizon) * (0.06 * folds)
        img *= (1.0 - curtain[..., None] * 0.6)

    if sc.hills is not None:
        for j, (amp, base, shade) in enumerate(
            [(0.055, 0.045, 0.55), (0.035, 0.012, 0.8)]
        ):
            ridge = (horizon - base - amp * (0.55 + 0.45 * np.sin(xx * aspect * 3.1 + j * 2.0))
                     - amp * 0.35 * np.sin(xx * aspect * 7.3 + j))
            m = smoothstep_np(ridge - 0.003, ridge + 0.003, yy)
            hill_col = _rgb(sc.hills) * (1.0 - 0.25 * j) + _rgb(sc.sky_horizon) * (0.25 * (1 - j))
            img = img * (1 - m[..., None] * shade) + hill_col[None, None, :] * m[..., None] * shade

    # ground
    g = smoothstep_np(horizon - 0.002, horizon + 0.002, yy)
    depth = np.clip((yy - horizon) / max(1e-3, 1 - horizon), 0, 1)
    gcol = _rgb(sc.ground_far)[None, None, :] * (1 - depth[..., None] ** 0.7) + _rgb(sc.ground)[None, None, :] * depth[..., None] ** 0.7
    img = img * (1 - g[..., None]) + gcol * g[..., None]

    if preset.slug == "sprint-dash":
        # track lanes receding toward the horizon, scrolling with the run
        for lane in (0.25, 0.55, 0.85):
            ly = horizon + (1 - horizon) * lane
            line = np.exp(-((yy - ly) / (0.004 + 0.006 * lane)) ** 2)
            img += line[..., None] * np.array([0.35, 0.55, 0.65], np.float32) * 0.35
        ph = (xx * 9.0 + distance * 3.0) % 1.0
        marks = np.exp(-((ph - 0.5) / 0.06) ** 2) * (yy > horizon + 0.01)
        img += marks[..., None] * np.array([0.25, 0.4, 0.5], np.float32) * 0.18

    if sc.wet:
        # glossy wet pavement: vertical smeared reflections and subtle streaks
        streak = 0.5 + 0.5 * np.sin(xx * 140.0 + _hash(np.floor(xx * 60.0), seed) * 6.0)
        refl = (yy > horizon) * np.exp(-(yy - horizon) / 0.12) * (0.10 + 0.10 * streak)
        img += refl[..., None] * _rgb(sc.glow)[None, None, :]
        band = np.exp(-((yy - horizon) / 0.004) ** 2)
        img += band[..., None] * np.array([0.10, 0.12, 0.15], np.float32)

    # vignette
    vx = (xx - 0.5) * 2
    vy = (yy - 0.5) * 2
    vig = 1.0 - sc.vignette * np.clip((vx**2 * 0.8 + vy**2) - 0.25, 0, 2) * 0.6
    img *= vig[..., None]
    return np.clip(img, 0, 1)


def smoothstep_np(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


# ---------------------------------------------------------------------------------- orator


def _keys(t: float, keys: list[tuple[float, float]], period: float) -> float:
    """Smooth cyclic interpolation through (time, value) keys."""
    tt = t % period
    ks = keys + [(keys[0][0] + period, keys[0][1])]
    for (t0, v0), (t1, v1) in zip(ks[:-1], ks[1:], strict=True):
        if t0 <= tt <= t1:
            u = 0.0 if t1 == t0 else (tt - t0) / (t1 - t0)
            u = u * u * (3 - 2 * u)
            return v0 + (v1 - v0) * u
    return ks[-1][1]


ORATOR_PERIOD = 8.0


def build_orator_pose(t: float) -> Pose:
    p = PROP
    sway = 0.012 * math.sin(TAU * t / ORATOR_PERIOD)
    hip = np.array([sway, p.ankle_h + (p.thigh + p.shin) * 0.975])
    lean = math.radians(_keys(t, [(0, 1.5), (2.0, 4.0), (3.5, -1.0), (5.5, 3.0), (7.0, 0.5)], ORATOR_PERIOD))
    up = np.array([math.sin(lean), math.cos(lean)])
    fwd = np.array([math.cos(lean), -math.sin(lean)])
    shoulder_mid = hip + p.shoulder_rise * up
    neck_base = hip + p.neck_rise * up
    nod = _keys(t, [(0, 0), (1.2, 4), (2.6, -6), (4.2, 2), (5.8, -4), (7.0, 0)], ORATOR_PERIOD)
    head_angle = lean * 0.5 + math.radians(nod)
    head_c = hip + p.head_rise * up + np.array([0.008, 0.0])
    pose = Pose(hip=hip, shoulder_mid=shoulder_mid, neck_base=neck_base, head_c=head_c,
                head_angle=head_angle, lean=lean, up=up, fwd=fwd)
    # standing legs: near foot slightly forward, far foot slightly back, weight shifting
    for side, fx in (("near", 0.055), ("far", -0.050)):
        h = hip + np.array([p.hip_half_sep * (1 if side == "near" else -1), 0])
        ankle = np.array([fx + h[0] * 0.5 - 0.0, p.ankle_h])
        from gaitwalk.rig import foot_points, two_bone_ik

        ankle, heel, toe = foot_points(fx, 0.0, 0.0, p)
        from gaitwalk.rig import LegPose

        knee = two_bone_ik(h, ankle, p.thigh, p.shin, bend="forward")
        pose.legs[side] = LegPose(h, knee, ankle, heel, toe, 0.0, True, 0.0, 0.0)
    sh_n = shoulder_mid + fwd * p.shoulder_half_sep - up * 0.012
    sh_f = shoulder_mid - fwd * p.shoulder_half_sep - up * 0.012
    P = ORATOR_PERIOD
    # near hand: open-palm appeal -> raised point -> sweeping gesture -> rest
    nx = _keys(t, [(0, 0.17), (1.5, 0.27), (3.0, 0.20), (4.5, 0.31), (6.0, 0.14), (7.2, 0.12)], P)
    ny = _keys(t, [(0, 0.60), (1.5, 0.70), (3.0, 0.86), (4.5, 0.66), (6.0, 0.52), (7.2, 0.50)], P)
    fx_ = _keys(t, [(0, 0.10), (2.0, 0.15), (3.6, 0.06), (5.2, 0.19), (7.0, 0.09)], P)
    fy = _keys(t, [(0, 0.52), (2.0, 0.63), (3.6, 0.50), (5.2, 0.58), (7.0, 0.51)], P)
    pose.arms["near"] = arm_ik(sh_n, np.array([nx + sway, ny]), bend="back")
    pose.arms["far"] = arm_ik(sh_f, np.array([fx_ + sway, fy]), bend="back")
    return pose


def orator_pointing(t: float) -> bool:
    return 2.4 < (t % ORATOR_PERIOD) < 3.8


# ----------------------------------------------------------------------------- figure sims


class FigureSim:
    """Per-figure secondary dynamics (cloak, coat tails, scarf) advanced at a fixed step."""

    def __init__(self, look: FigureLook):
        self.look = look
        self.cloak = wd.CloakSim() if look.cloak else None
        self.tail = VerletChain((0, 0.5), 5, 0.20, direction=(-0.3, -1), damping=0.93, gravity=8.0) if look.coat_tail else None
        self.scarf = VerletChain((0, 0.8), 7, 0.24, direction=(-1.0, -0.2), damping=0.90, gravity=3.0) if look.scarf else None

    def step(self, pose: Pose, dt: float, wind: float, speed: float, flutter: float = 1.0, t: float = 0.0) -> None:
        gust = 1.0 + 0.35 * math.sin(TAU * 0.37 * t) + 0.18 * math.sin(TAU * 0.91 * t + 1.3)
        if self.cloak is not None:
            self.cloak.step(pose, dt, wind * gust * flutter, body_vx=speed)
        if self.tail is not None:
            a = pose.hip - pose.fwd * 0.070 + pose.up * 0.02
            self.tail.step(a, dt, wind=(wind * 0.5 * gust - 0.9 * speed, 0.0), floor=0.05)
        if self.scarf is not None:
            a = pose.neck_base - pose.fwd * 0.03 + pose.up * 0.005
            self.scarf.step(a, dt, wind=(wind * 0.8 * gust - 1.4 * speed - 0.6, 0.6 + 0.5 * math.sin(TAU * 1.3 * t)))


# ------------------------------------------------------------------------ figure rendering


def figure_masks(pose: Pose, look: FigureLook, sim: FigureSim | None, w: int, h: int, ss: int,
                 scale: float, origin: tuple[float, float], facing: int = 1, cloak_flare: float = 1.0,
                 wind: float = 0.0, t: float = 0.0, point: bool = False):
    """Rasterise a figure into (near, far, back) supersampled masks in [0, 1]."""
    near = Canvas(w, h, ss, scale, origin, facing)
    far = Canvas(w, h, ss, scale, origin, facing)
    back = Canvas(w, h, ss, scale, origin, facing)

    if sim is not None and sim.cloak is not None:
        wd.draw_cloak(back, sim.cloak, pose, cloak_flare)
    if look.shield:
        wd.draw_shield(back, pose.arms["far"], pose)
    if look.pilum:
        wd.draw_pilum(back, pose.arms["near"])

    # far side limbs
    draw_leg(far, pose.legs["far"], shoe=look.shoe)
    if not look.shield:
        draw_arm(far, pose.arms["far"])
    else:
        draw_arm(far, pose.arms["far"], sleeve=1.1)

    # torso and garments
    sleeve = 1.18 if look.garment in ("coat", "tunic", "toga") else 1.0
    draw_torso(near, pose, build=look.build, garment="coat" if look.garment == "coat" else "fitted",
               belly=look.belly)
    if look.bag:
        wd.draw_bag(far, pose, math.sin(TAU * t))
    if look.garment == "tunic":
        wd.draw_tunic_skirt(near, pose, pose.legs)
        # pteruges / shoulder cape hint
    if look.garment == "toga":
        wd.draw_toga(near, pose)
    if sim is not None and sim.tail is not None:
        wd.draw_coat_tails(near, pose, sim.tail.points)

    draw_leg(near, pose.legs["near"], shoe=look.shoe)
    if look.umbrella:
        wd.draw_umbrella(back, pose.arms["near"], pose, wind=wind)
    draw_arm(near, pose.arms["near"], sleeve=sleeve)
    if point:
        a = pose.arms["near"]
        fill_capsule(near, [a.hand, a.hand + a.hand_dir * 0.035], [0.006, 0.004])

    if look.helmet:
        draw_head(near, pose, hair="none")
        wd.draw_helmet(near, pose)
    elif look.hood:
        draw_head(near, pose, hair="none")
        wd.draw_hood(near, pose, wind=wind)
    else:
        draw_head(near, pose, hair=look.hair)
    if sim is not None and sim.scarf is not None:
        fill_poly(near, wd.scarf_polygon(sim.scarf.points))
        fill_ellipse(near, pose.neck_base + pose.up * 0.0, 0.036, 0.024)

    def arr(cv: Canvas) -> np.ndarray:
        m = np.asarray(cv.img, dtype=np.float32) / 255.0
        return m

    return arr(near), arr(far), arr(back)


def _down(mask: np.ndarray, w: int, h: int, ss: int) -> np.ndarray:
    if ss == 1:
        return mask
    img = Image.fromarray(np.clip(mask * 255, 0, 255).astype(np.uint8), "L")
    return np.asarray(img.resize((w, h), Image.LANCZOS), dtype=np.float32) / 255.0


def composite_figure(img: np.ndarray, masks, preset: Preset, depth: float, rim_scale: float = 1.0,
                     alpha: float = 1.0) -> np.ndarray:
    """Composite near/far/back masks with two-tone depth shading and directional rim light."""
    near, far, back = masks
    sc = preset.scene
    body = _rgb(sc.body)
    far_col = body * 0.86 + _rgb(sc.far_body) * 0.14 if depth >= 0.99 else _rgb(sc.far_body)
    if depth < 0.99:
        body = body * (0.35 + 0.65 * depth) + _rgb(sc.far_body) * (0.65 * (1 - depth))
        back_col = body
    else:
        back_col = body * 0.94 + _rgb(sc.far_body) * 0.06
    sil = np.maximum(np.maximum(near, far), back)
    img = img * (1 - (back * alpha)[..., None]) + back_col * (back * alpha)[..., None]
    img = img * (1 - (far * alpha)[..., None]) + far_col * (far * alpha)[..., None]
    img = img * (1 - (near * alpha)[..., None]) + body * (near * alpha)[..., None]

    h, w = sil.shape
    rpx = max(1, int(round(h / 360 * 2.2 * (0.6 + 0.4 * depth))))
    lx, ly = sc.rim_dir
    n = math.hypot(lx, ly) or 1
    dx, dy = int(round(-lx / n * rpx * 1.4)), int(round(-ly / n * rpx * 1.4))
    if dx == 0 and dy == 0:
        dy = 1
    shifted = _shift(sil, dx, dy)
    edge = np.clip(sil - shifted, 0, 1)
    # internal edges between near and far layers give subtle separation
    inner = np.clip(near - _shift(near, dx, dy), 0, 1) * far
    rim = np.clip(edge + inner * 0.35, 0, 1)
    rim = _blur(rim, 0.6)
    strength = sc.rim_strength * rim_scale * (0.45 + 0.55 * depth) * alpha
    img = img + rim[..., None] * _rgb(sc.rim)[None, None, :] * strength
    return img


def contact_shadow(img: np.ndarray, w: int, h: int, ground_y: float, cx: float, fig_h: float,
                   feet: list[tuple[float, float, bool]], strength: float, depth: float) -> np.ndarray:
    yy = np.arange(h, dtype=np.float32)[:, None]
    xx = np.arange(w, dtype=np.float32)[None, :]
    sh = np.zeros((h, w), np.float32)
    # broad soft shadow under the body
    rx, ry = fig_h * 0.20, fig_h * 0.022
    sh += np.exp(-(((xx - cx) / rx) ** 2 + ((yy - ground_y) / ry) ** 2)) * 0.55
    for fx, lift, contact in feet:
        tight = 1.0 if contact else max(0.15, 1.0 - lift * 6.0)
        r_x = fig_h * (0.075 if contact else 0.06)
        r_y = fig_h * (0.010 + 0.012 * (1 - tight))
        sh += np.exp(-(((xx - fx) / r_x) ** 2 + ((yy - ground_y - fig_h * 0.004) / r_y) ** 2)) * 0.75 * tight
    sh = np.clip(sh, 0, 1)
    sh = _blur(sh, max(1.0, fig_h * 0.006))
    img *= 1.0 - sh[..., None] * strength * (0.5 + 0.5 * depth)
    return img


# ------------------------------------------------------------------------------- animation


class ClipRenderer:
    """Stateful renderer that advances secondary dynamics frame by frame."""

    FPS_SIM = 120.0

    def __init__(self, preset: str | Preset, width: int, height: int, opts: RenderOptions | None = None):
        self.preset = get_preset(preset) if isinstance(preset, str) else preset
        self.w, self.h = int(width), int(height)
        self.opts = opts or RenderOptions()
        pr = self.preset
        self.ss = self.opts.ss or (3 if max(self.w, self.h) <= 720 else 2)
        style = pr.style
        if pr.motion == "locomotion":
            style = style.scaled(self.opts.speed, self.opts.stride, self.opts.lean)
        elif self.opts.lean is not None:
            pass
        self.style = style
        self.grounded = None
        if type(self.opts.grounded_walk) is not bool:
            raise ValueError("grounded_walk must be a strict boolean")
        if self.opts.grounded_walk:
            if pr != get_preset("casual-stroll"):
                raise ValueError("grounded_walk is currently available only for casual-stroll")
            from gaitwalk.grounded import GroundedWalk
            self.grounded = GroundedWalk(style, shoe=pr.look.shoe)
        self.crowd = max(1, min(8, self.opts.crowd if self.opts.crowd is not None else pr.crowd))
        self.t = 0.0
        self.figs: list[dict] = []
        rng = np.random.default_rng(self.opts.seed)
        n = self.crowd
        for i in range(n):
            if pr.slug == "roman-march":
                depth = 1.0 - 0.11 * i
                x = 0.62 - 0.15 * i * (w_aspect(self.w, self.h))
                phase = 0.0
                y_off = 0.012 * i
            elif i == 0:
                depth, x, phase, y_off = 1.0, 0.50, 0.0, 0.0
            else:
                depth = 0.62 - 0.12 * (i - 1)
                x = [0.20, 0.80, 0.36, 0.66, 0.10, 0.90, 0.5][(i - 1) % 7]
                phase = float(rng.uniform(0, 1))
                y_off = 0.05 + 0.03 * (i - 1)
            self.figs.append({"depth": depth, "x": x, "phase": phase, "y_off": y_off,
                              "sim": FigureSim(pr.look), "facing": 1})
        self.trail: list[tuple[float, tuple]] = []
        self._warm = False

    # ---- timing
    def pose_at(self, t: float, fig: dict) -> Pose:
        pr = self.preset
        if pr.motion == "orator":
            return build_orator_pose(t * self.opts.speed + fig["phase"] * 3.0)
        phi = t * self.style.cycle_hz + fig["phase"]
        if self.grounded is not None:
            return self.grounded.pose(phi)
        hold = None
        if pr.look.umbrella:
            def hold_near(sh):
                return arm_ik(sh, sh + np.array([0.135, -0.150]), bend="back", hand_angle_deg=-70)
            hold = {"near": hold_near}
        if pr.look.shield or pr.look.pilum:
            def hold_far(sh):
                return arm_ik(sh, sh + np.array([0.13, -0.20]), bend="back")

            def hold_pilum(sh):
                return arm_fk(sh, -4.0 + 3.0 * math.cos(TAU * phi), 78.0)
            hold = {"far": hold_far, "near": hold_pilum}
        pose = build_locomotion_pose(phi, self.style, arm_hold=hold)
        if pr.look.cloak:
            pose.head_angle += math.radians(6.0)  # chin tucked into the wind
        if pr.look.umbrella:
            pose.head_angle += math.radians(5.0)
        return pose

    def advance(self, dt: float) -> None:
        steps = max(1, int(math.ceil(dt * self.FPS_SIM)))
        sub = dt / steps
        pr = self.preset
        for _ in range(steps):
            self.t += sub
            for fig in self.figs:
                pose = self.pose_at(self.t, fig)
                fig["sim"].step(pose, sub, pr.wind * self.opts.cloak, self.style.speed if pr.motion == "locomotion" else 0.0,
                                flutter=self.opts.cloak, t=self.t)

    def warm_up(self, seconds: float = 2.5) -> None:
        if self._warm:
            return
        n = int(seconds * 60)
        for _ in range(n):
            self.advance(1 / 60)
        self._warm = True

    # ---- drawing
    def frame(self) -> np.ndarray:
        self.warm_up()
        pr = self.preset
        w, h, ss = self.w, self.h, self.ss
        speed = self.style.speed if pr.motion == "locomotion" else 0.0
        fig_h = pr.figure_scale * h
        distance = self.t * speed * fig_h / h
        img = background(pr, w, h, self.t, distance, self.opts.seed)
        horizon = pr.scene.horizon * h

        order = sorted(range(len(self.figs)), key=lambda i: self.figs[i]["depth"])
        for i in order:
            fig = self.figs[i]
            depth = fig["depth"]
            fh = fig_h * depth
            ground = horizon - fig["y_off"] * h
            cx = fig["x"] * w
            if pr.slug == "casual-stroll" and i == 0:
                cx = 0.50 * w
            pose = self.pose_at(self.t, fig)
            masks = figure_masks(pose, pr.look, fig["sim"], w, h, ss, fh, (cx, ground), fig["facing"],
                                 cloak_flare=self.opts.cloak, wind=pr.wind, t=self.t,
                                 point=pr.motion == "orator" and orator_pointing(self.t * self.opts.speed))
            m = tuple(_down(x, w, h, ss) for x in masks)
            feet = []
            for side in ("far", "near"):
                lg = pose.legs[side]
                fx = cx + (lg.heel[0] + lg.toe[0]) / 2 * fh
                feet.append((fx, lg.sole_y, lg.contact))
            img = contact_shadow(img, w, h, ground, cx, fh, feet, pr.scene.shadow, depth)
            if pr.scene.trail and depth >= 0.99:
                img = self._draw_trail(img, fig, fh, (cx, ground), w, h, ss)
            img = composite_figure(img, m, pr, depth, rim_scale=1.0)
            if depth < 0.99:
                sil = np.maximum.reduce(m)
                haze = (1 - depth) * 0.35
                img = img * (1 - sil[..., None] * haze) + background_haze(pr) * sil[..., None] * haze

        if pr.scene.rain:
            img = draw_rain(img, w, h, self.t, self.opts.seed)
        if pr.scene.dust:
            img = draw_dust(img, w, h, self.t, distance, self.opts.seed, pr)
        return (np.clip(img, 0, 1) * 255.0 + 0.5).astype(np.uint8)

    def _draw_trail(self, img, fig, fh, origin, w, h, ss):
        """Faded echoes of the runner's silhouette from the previous fraction of a second."""
        pr = self.preset
        col = _rgb(pr.scene.body) * 0.35 + _rgb(pr.scene.rim) * 0.25
        saved = self.t
        for _k, dt in enumerate((0.15, 0.11, 0.075, 0.045, 0.022)):
            self.t = saved - dt
            pose = self.pose_at(self.t, fig)
            masks = figure_masks(pose, pr.look, None, w, h, ss, fh, origin, fig["facing"], t=self.t)
            sil = np.maximum.reduce([_down(x, w, h, ss) for x in masks])
            shift = int(round(fh * 0.55 * dt * self.style.speed / 2.6))
            sil = _shift(sil, -shift, 0)
            a = 0.30 * (1.0 - dt / 0.17) ** 1.2 + 0.04
            img = img * (1 - sil[..., None] * a) + col * sil[..., None] * a
        self.t = saved
        return img


def w_aspect(w, h):
    return max(0.6, min(1.6, (w / h) / (16 / 9)))


def background_haze(pr: Preset) -> np.ndarray:
    return _rgb(pr.scene.sky_horizon) * 0.8 + _rgb(pr.scene.glow) * 0.2


def draw_rain(img: np.ndarray, w: int, h: int, t: float, seed: int) -> np.ndarray:
    over = Image.new("L", (w, h), 0)
    from PIL import ImageDraw

    d = ImageDraw.Draw(over)
    n = int(w * h / 1400)
    idx = np.arange(n)
    x0 = _hash(idx, seed) * (w + 200)
    y0 = _hash(idx, seed + 11)
    spd = 1.6 + 0.8 * _hash(idx, seed + 5)
    slant = 0.32
    for k in range(n):
        y = ((y0[k] + t * spd[k]) % 1.15) * h - 0.05 * h
        x = (x0[k] - t * spd[k] * slant * h) % (w + 200) - 100
        L = h * (0.035 + 0.03 * spd[k] / 2.4)
        d.line([(x, y), (x - L * slant, y - L)], fill=int(90 + 80 * _hash(np.array([k]), seed + 3)[0]), width=1 if h < 600 else 2)
    m = np.asarray(over, dtype=np.float32) / 255.0
    m = np.maximum(m, _blur(m, 1.2) * 0.6)
    img = img + m[..., None] * np.array([0.70, 0.80, 0.95], np.float32) * 0.75
    return img


def draw_dust(img: np.ndarray, w: int, h: int, t: float, distance: float, seed: int, pr: Preset) -> np.ndarray:
    yy = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    xx = np.linspace(0, 1, w, dtype=np.float32)[None, :]
    acc = np.zeros((h, w), np.float32)
    for k in range(5):
        cx = (_hash(np.array([k]), seed)[0] + t * (0.05 + 0.03 * k)) % 1.3 - 0.15
        if pr.wind < 0:
            cx = 1.0 - cx
        cy = pr.scene.horizon + 0.02 + 0.05 * _hash(np.array([k]), seed + 2)[0]
        acc += np.exp(-(((xx - cx) * w / h / 0.25) ** 2 + ((yy - cy) / 0.035) ** 2)) * 0.10
    img = img + acc[..., None] * _rgb(pr.scene.glow) * 0.6
    return img


def render_frames(preset: str | Preset, width: int, height: int, n_frames: int, fps: float = 30.0,
                  opts: RenderOptions | None = None, start: float = 0.0):
    """Yield ``n_frames`` RGB uint8 frames."""
    cr = ClipRenderer(preset, width, height, opts)
    cr.warm_up()
    if start > 0:
        steps = int(round(start * fps))
        for _ in range(steps):
            cr.advance(1 / fps)
    for i in range(n_frames):
        if i > 0:
            cr.advance(1 / fps)
        yield cr.frame()


def render_still(preset: str | Preset, width: int, height: int, phase: float | None = None,
                 opts: RenderOptions | None = None) -> np.ndarray:
    pr = get_preset(preset) if isinstance(preset, str) else preset
    ph = pr.sheet_phase if phase is None else phase
    if pr.motion == "orator":
        t = ph * ORATOR_PERIOD if ph <= 1.0 else ph
    else:
        style = pr.style.scaled((opts or RenderOptions()).speed, (opts or RenderOptions()).stride)
        t = ph / style.cycle_hz
    cr = ClipRenderer(pr, width, height, opts)
    cr.warm_up()
    steps = int(round(t * 60))
    for _ in range(steps):
        cr.advance(1 / 60)
    return cr.frame()


__all__ = ["RenderOptions", "ClipRenderer", "render_frames", "render_still", "build_orator_pose",
           "leg_pose", "replace"]
