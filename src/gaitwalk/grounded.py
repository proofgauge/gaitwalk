"""Experimental ground-constrained civilian side-view walking, opt-in.

The historical renderer is unchanged by default. A rigid sampled shoe
rolls on a level plane in a constant-speed world reference, not a
dynamic 3-D skeleton or force/COM simulation. GroundedWalk keeps the
original limb lengths, gait timing, pitch profile, torso and arms.
"""

from __future__ import annotations

import bisect
import math
from dataclasses import replace

import numpy as np

from gaitwalk.figure import foot_polygons
from gaitwalk.rig import (
    PROP, GaitStyle, LegPose, Proportions, build_locomotion_pose,
    foot_points, foot_track, pelvis_motion, rot, smoothstep, two_bone_ik,
)


def _convex_hull(points: np.ndarray) -> np.ndarray:
    """Convex support hull of the exact sampled shoe/bridge outline."""
    pts = sorted(set(map(tuple, np.asarray(points, float))))
    if len(pts) < 3:
        raise ValueError("shoe outline must have at least three distinct points")

    def cross(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    low = []
    for pt in pts:
        while len(low) >= 2 and cross(low[-2], low[-1], pt) <= 0:
            low.pop()
        low.append(pt)
    high = []
    for pt in reversed(pts):
        while len(high) >= 2 and cross(high[-2], high[-1], pt) <= 0:
            high.pop()
        high.append(pt)
    return np.array(low[:-1] + high[:-1], dtype=float)


class ShoeSupport:
    """Rigid sole support function and exact piecewise rolling integral.

    For an ankle-local material point c and foot pitch theta,
    ground-facing support is h(theta) = min((R(theta)c).y). Setting ankle
    world dy = -h and integrating dx/dtheta = h gives zero instantaneous
    tangential velocity of the material contact point (no prescribed
    heel/toe translation masquerading as rolling).
    """

    def __init__(self, heel_strike: float, toe_off: float, p: Proportions = PROP,
                 shoe: str = "shoe"):
        if (not all(math.isfinite(v) for v in (heel_strike, toe_off, p.foot_len, p.heel_len, p.ankle_h, p.r_ankle))
                or not -90.0 < toe_off < 0.0 < heel_strike < 90.0
                or not p.foot_len > p.heel_len > 0.0 or min(p.ankle_h, p.r_ankle) <= 0.0
                or shoe != "shoe"):
            raise ValueError("grounded support requires finite positive canonical walking shoe geometry and pitch")
        a, h, t = foot_points(0.0, 0.0, 0.0, p)
        self.heel, self.toe = h - a, t - a
        z = np.zeros(2)
        reference = LegPose(z.copy(), z.copy(), z.copy(), self.heel.copy(), self.toe.copy(),
                            0.0, True, 0.0, 0.0)
        self.outline = np.concatenate(foot_polygons(reference, p, shoe))
        self.hull = _convex_hull(self.outline)
        self.start = math.radians(heel_strike)
        self.end = math.radians(toe_off)
        lo, hi = sorted((self.start, self.end))
        # Each adjacent hull edge can switch the support vertex when
        # both endpoints share rotated y. On every resulting interval
        # the minimum is one smooth sinusoid; integrate analytically.
        cuts = [lo, hi]
        for a0, b0 in zip(self.hull, np.roll(self.hull, -1, axis=0), strict=True):
            dx, dy = b0 - a0
            theta = math.atan2(-dy, dx)
            for k in range(-2, 3):
                cut = theta + k * math.pi
                if lo < cut < hi:
                    cuts.append(cut)
        self.cuts = sorted(set(cuts))
        self.active = []
        self.cumulative = [0.0]
        for a0, b0 in zip(self.cuts[:-1], self.cuts[1:], strict=True):
            c = self.material_contact((a0 + b0) / 2.0)
            self.active.append(c)
            self.cumulative.append(self.cumulative[-1] + self._primitive(c, b0) - self._primitive(c, a0))
        self.start_integral = self._integral(self.start)

    def material_contact(self, theta: float) -> np.ndarray:
        if not math.isfinite(theta):
            raise ValueError("support pitch must be finite")
        y = self.hull[:, 0] * math.sin(theta) + self.hull[:, 1] * math.cos(theta)
        return self.hull[int(np.argmin(y))].copy()

    def height(self, theta: float) -> float:
        if not math.isfinite(theta):
            raise ValueError("support pitch must be finite")
        return float(np.min(self.hull[:, 0] * math.sin(theta) + self.hull[:, 1] * math.cos(theta)))

    @staticmethod
    def _primitive(c: np.ndarray, theta: float) -> float:
        return -float(c[0]) * math.cos(theta) + float(c[1]) * math.sin(theta)

    def _integral(self, theta: float) -> float:
        # Pitch within the original stance endpoints; clamp only a
        # machine-rounding excess at the closed endpoint.
        if not math.isfinite(theta) or theta < self.cuts[0] - 1e-12 or theta > self.cuts[-1] + 1e-12:
            raise ValueError("rolling pitch lies outside the stance interval")
        theta = min(self.cuts[-1], max(self.cuts[0], theta))
        i = min(len(self.active) - 1, bisect.bisect_right(self.cuts, theta) - 1)
        c = self.active[i]
        return self.cumulative[i] + self._primitive(c, theta) - self._primitive(c, self.cuts[i])

    def roll(self, theta: float) -> float:
        return self._integral(theta) - self.start_integral



class SupportPitchClock:
    """One exact-contact time trial: zero angular velocity at hull switches.

    The rigid support polygon and rolling integral do not change. Retain
    the original times and angles of genuine support switches and phase
    boundaries; interpolate monotonically between them with zero endpoint
    speed and acceleration. This may be aesthetically poor; not a new
    biomechanics law or a softened/floating contact curve.
    """
    def __init__(self, style: GaitStyle, shoe: ShoeSupport):
        s=style
        switches=[math.degrees(shoe.cuts[i]) for i in range(1,len(shoe.active))
                  if not np.array_equal(shoe.active[i-1],shoe.active[i])]
        self.switch_angles=tuple(switches)
        breaks=[0.,.16*s.duty,.62*s.duty,s.duty,s.duty+.45*(1-s.duty),
                s.duty+.60*(1-s.duty),1.]
        def old(u):
            return float(foot_track(u,s)[1])
        self.knots=[]
        self.interior_switch_phases=[]
        for t0,t1 in zip(breaks[:-1],breaks[1:],strict=True):
            a,b=old(t0),old(t1)
            self.knots.append((t0,a))
            if abs(b-a)<1e-12:continue
            targets=sorted([v for v in switches if min(a,b)+1e-10<v<max(a,b)-1e-10],reverse=b<a)
            for v in targets:
                lo,hi=t0,t1
                for _ in range(52):
                    mid=(lo+hi)/2
                    if (old(mid)<v)==(b>a):lo=mid
                    else:hi=mid
                t=(lo+hi)/2
                self.knots.append((t,v));self.interior_switch_phases.append(t)
        self.knots.append((1.,old(1.)))
        self.times=[t for t,a in self.knots]
        if any(b<=a for a,b in zip(self.times[:-1],self.times[1:],strict=True)):
            raise ValueError("grounded pitch time knots must remain strictly ordered")
        self.stance_rate=0.;self.swing_rate=0.;self.max_accel=0.
        for (t0,a),(t1,b) in zip(self.knots[:-1],self.knots[1:],strict=True):
            amplitude=abs(math.radians(b-a));span=t1-t0
            rate=1.875*amplitude/span
            self.max_accel=max(self.max_accel,10*math.sqrt(3)/3*amplitude/(span*span))
            if t1<=s.duty+1e-12:self.stance_rate=max(self.stance_rate,rate)
            else:self.swing_rate=max(self.swing_rate,rate)

    def pitch(self, psi: float) -> float:
        if not math.isfinite(psi):raise ValueError("grounded pitch phase must be finite")
        psi=psi%1.
        i=max(0,min(len(self.knots)-2,bisect.bisect_right(self.times,psi)-1))
        t0,a=self.knots[i];t1,b=self.knots[i+1]
        u=(psi-t0)/(t1-t0)
        w=u**3*(10+u*(-15+6*u))
        return a+(b-a)*w

class GroundedWalk:
    """One level, civilian walking path. No support-foot position clamp."""

    def __init__(self, style: GaitStyle, p: Proportions = PROP, shoe: str = "shoe"):
        if (style.name != "walk" or not .5 < style.duty < 1.0
                or not all(math.isfinite(v) and v > 0.0 for v in (style.speed, style.cadence))
                or not -90.0 < style.toe_off_deg < 0.0 < style.heel_strike_deg < 90.0
                or not all(math.isfinite(v) for v in (style.stance_x, style.lean, style.bob, style.clearance, style.knee_lift))
                or min(style.bob, style.clearance, style.knee_lift) < 0.0
                or not math.isfinite(style.stride) or style.stride <= 0.0):
            raise ValueError("grounded walking requires a finite civilian double-support walk style")
        self.style, self.p = style, p
        self.shoe = ShoeSupport(style.heel_strike_deg, style.toe_off_deg, p, shoe)
        self.pitch_clock = SupportPitchClock(style, self.shoe)
        self.roll_end = self.shoe.roll(self.shoe.end)
        # Keep stride, cadence, duty, and user stance offset. Balance the
        # nominal ankle travel about the body, allowing actual rolling
        # advance rather than asymmetric old reference placement.
        self.touchdown_offset = style.stance_x + 0.5 * (style.stride * style.duty - self.roll_end)
        self.min_reach = abs(p.thigh - p.shin) + 0.01
        self.max_reach = (p.thigh + p.shin) * 0.992
        if not all(math.isfinite(v) and v > 0.0 for v in (p.thigh, p.shin)) or self.min_reach >= self.max_reach:
            raise ValueError("grounded walk requires a valid two-bone reach interval")
        self.height_offset, self.height_plan = self._plan_height()

    def foot(self, phi: float, side: str):
        s, p = self.style, self.p
        if side not in ("near", "far"):
            raise ValueError("unknown leg side")
        if not math.isfinite(phi):
            raise ValueError("gait phase must be finite")
        offset = 0.0 if side == "near" else 0.5
        hip_x = p.hip_half_sep if side == "near" else -p.hip_half_sep
        full = phi + offset
        cycle = math.floor(full)
        psi = full - cycle
        pitch = self.pitch_clock.pitch(psi)
        contact = psi < s.duty
        theta = math.radians(pitch)
        # Equivalent to world anchor at (cycle - offset) * stride.
        # Compute relative to a moving reference using local phase so
        # long cycle indices cannot cancel small anatomical distances.
        touchdown_relative = hip_x + self.touchdown_offset - psi * s.stride
        if contact:
            x = touchdown_relative + self.shoe.roll(theta)
        else:
            u = (psi - s.duty) / (1.0 - s.duty)
            # World ankle velocity at stance endpoints is zero because
            # the eased pitch derivative is zero. A smoothstep world
            # swing between rolling toe-off and the next touchdown has
            # the same endpoint derivative (local velocity = -speed).
            x = touchdown_relative + self.roll_end + (s.stride - self.roll_end) * float(smoothstep(0.0, 1.0, u))
        # C1 world lift at takeoff and landing; same requested peak
        # clearance, without the old nearly-linear launch exponent.
        lift = 0.0 if contact else (s.clearance + s.knee_lift) * math.sin(math.pi * u) ** 2
        ankle = np.array([x, lift - self.shoe.height(theta)])
        heel = ankle + rot(self.shoe.heel, theta)
        toe = ankle + rot(self.shoe.toe, theta)
        return hip_x, ankle, heel, toe, float(pitch), bool(contact), lift, psi

    def _height_interval(self, feet) -> tuple[float, float]:
        lower, upper = -math.inf, math.inf
        for hx, ankle, *_ in feet.values():
            dx = abs(float(ankle[0] - hx))
            if dx > self.max_reach:
                raise ValueError("grounded support/swing exceeds horizontal leg reach")
            # Choose a pelvis above both actual foot targets.
            low = ankle[1] + math.sqrt(max(0.0, self.min_reach**2 - dx**2))
            high = ankle[1] + math.sqrt(max(0.0, self.max_reach**2 - dx**2))
            lower, upper = max(lower, low), min(upper, high)
        if lower > upper:
            raise ValueError("no common pelvis height for the grounded leg targets")
        return float(lower), float(upper)

    def _wanted_height(self, phi: float) -> float:
        bob, _ = pelvis_motion(phi, self.style)
        p = self.p
        return p.ankle_h + (p.thigh + p.shin) * 0.985 + bob - 0.012

    def _plan_height(self) -> tuple[float, dict]:
        """Conservative whole-cycle constant drop, preserving original bob.

        The support function is Lipschitz in pitch by the largest shoe
        radius. Bound every local ankle x/y derivative and the leg-reach
        upper-height envelope; a uniformly sampled maximum plus its
        half-sample Lipschitz margin is a conservative drop. This avoids
        local pelvis clamps/velocity kinks. The lower height bound is
        independently checked at each actual pose.
        """
        s = self.style
        A, D, td = s.stride - self.roll_end, s.stride * s.duty, self.touchdown_offset
        # The ankle origin lies in the drawn bridge's convex support hull,
        # hence its support height is <=0 and rolling advance monotone.
        h = self.shoe.hull
        edge = np.roll(h, -1, axis=0) - h
        cross = edge[:, 0] * (-h[:, 1]) - edge[:, 1] * (-h[:, 0])
        if np.any(cross < -1e-14) or self.roll_end < 0.0 or A <= 0.0:
            raise ValueError("grounded walk cannot certify these shoe/stride support bounds")
        # Stance x interval by monotone roll. Swing x is a cubic: its
        # horizontal extrema are endpoints or real derivative roots.
        ux = [0.0, 1.0]
        q = s.stride * (1.0 - s.duty) / (6.0 * A)
        if q <= .25:
            r = math.sqrt(max(0.0, 1.0 - 4.0 * q))
            ux.extend([(1.0 - r) / 2.0, (1.0 + r) / 2.0])
        swing_x = [td + self.roll_end - s.stride * (s.duty + (1.0 - s.duty) * u)
                   + A * (3.0*u*u - 2.0*u*u*u) for u in ux]
        dx_bound = max(abs(td - D), abs(td + self.roll_end), *(abs(x) for x in swing_x))
        if dx_bound >= self.max_reach:
            raise ValueError("stride cannot be certified within grounded horizontal leg reach")
        radius = float(np.max(np.linalg.norm(h, axis=1)))
        stance_rate,swing_rate=self.pitch_clock.stance_rate,self.pitch_clock.swing_rate
        x_rate = max(s.stride + radius*stance_rate, s.stride + 1.5*A/(1.0-s.duty))
        y_rate = radius*max(stance_rate, swing_rate) + math.pi*(s.clearance+s.knee_lift)/(1.0-s.duty)
        upper_rate = y_rate + dx_bound / math.sqrt(self.max_reach**2 - dx_bound**2) * x_rate
        drop_rate = 4.0*math.pi*abs(s.bob) + upper_rate
        count = 2048
        required, allowed = [], []
        for phi in np.arange(count) / count:
            feet = {side: self.foot(float(phi), side) for side in ("near", "far")}
            low, high = self._height_interval(feet);wanted = self._wanted_height(float(phi))
            required.append(wanted - high)
            allowed.append(wanted - low)
        # Sample-to-nearest phase <= half one grid step; exact pose
        # feasibility still checked below, never a support-foot clamp.
        margin = drop_rate / (2.0 * count) + 1e-10
        drop = max(0.0, max(required) + margin)
        if drop > min(allowed):
            raise ValueError("no constant smooth pelvis height can maintain the sampled grounded targets")
        return drop, dict(samples=count, horizontal_bound=dx_bound, phase_drop_lipschitz_bound=drop_rate,
                          sampled_required_drop=max(0.0, max(required)), half_sample_margin=margin,
                          constant_drop=drop, sampled_lower_margin=min(allowed)-drop)

    def pose(self, phi: float):
        if not math.isfinite(phi):
            raise ValueError("gait phase must be finite")
        old = build_locomotion_pose(phi, self.style, self.p)
        feet = {side: self.foot(phi, side) for side in ("near", "far")}
        lower, upper = self._height_interval(feet)
        py = float(old.hip[1] - self.height_offset)
        if not lower <= py <= upper:
            raise ValueError("grounded cycle pose fell outside the planned reach interval")
        move = np.array([0.0, py - old.hip[1]])
        legs = {}
        for side, (hx, ankle, heel, toe, pitch, contact, lift, psi) in feet.items():
            hip = np.array([hx, py])
            knee = two_bone_ik(hip, ankle, self.p.thigh, self.p.shin, bend="forward")
            legs[side] = LegPose(hip, knee, ankle, heel, toe, pitch, contact, lift, psi)
        arms = {side: replace(arm, shoulder=arm.shoulder + move, elbow=arm.elbow + move,
                              wrist=arm.wrist + move, hand=arm.hand + move)
                for side, arm in old.arms.items()}
        return replace(old, hip=old.hip + move, shoulder_mid=old.shoulder_mid + move,
                       neck_base=old.neck_base + move, head_c=old.head_c + move,
                       legs=legs, arms=arms)
