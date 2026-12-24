"""Only the opt-in civilian casual-stroll rigid-foot contact path."""
import math

import numpy as np
import pytest

from gaitwalk.figure import foot_polygons
from gaitwalk.grounded import GroundedWalk
from gaitwalk.presets import get_preset
from gaitwalk.render import ClipRenderer, RenderOptions
from gaitwalk.rig import PROP, build_locomotion_pose, rot


@pytest.fixture(scope="module")
def grounded():
    return GroundedWalk(get_preset("casual-stroll").style)


def test_opt_in_scope_and_default_pose_retained(grounded):
    default = ClipRenderer("casual-stroll", 160, 90, RenderOptions(crowd=1))
    assert default.grounded is None and not RenderOptions().grounded_walk
    phi = 0.37
    old = build_locomotion_pose((phi / default.style.cycle_hz) * default.style.cycle_hz, grounded.style)
    actual = default.pose_at(phi / default.style.cycle_hz, default.figs[0])
    for side in ("near", "far"):
        assert np.array_equal(old.legs[side].ankle, actual.legs[side].ankle)
    opt = ClipRenderer("casual-stroll", 160, 90, RenderOptions(crowd=1, grounded_walk=True))
    assert opt.grounded is not None
    for slug in ("sprint-dash", "cloak-wanderer"):
        with pytest.raises(ValueError, match="casual-stroll"):
            ClipRenderer(slug, 160, 90, RenderOptions(grounded_walk=True))


def test_support_integral_derivative_and_complete_actual_shoe_bounds(grounded):
    support = grounded.shoe
    for theta in np.linspace(support.end + 1e-5, support.start - 1e-5, 100):
        d = (support.roll(theta + 1e-7) - support.roll(theta - 1e-7)) / 2e-7
        assert d == pytest.approx(support.height(theta), abs=1e-8)
    for phi in np.arange(240) / 240:
        pose = grounded.pose(float(phi))
        for leg in pose.legs.values():
            actual_sole_y = float(np.min(np.concatenate(foot_polygons(leg))[:,1]))
            assert actual_sole_y == pytest.approx(leg.sole_y, abs=1e-12)
            assert actual_sole_y >= -1e-12
            assert np.linalg.norm(leg.knee - leg.hip) == pytest.approx(PROP.thigh, abs=1e-12)
            assert np.linalg.norm(leg.ankle - leg.knee) == pytest.approx(PROP.shin, abs=1e-12)


def test_same_material_point_has_zero_world_tangential_speed_in_stance(grounded):
    s = grounded.style
    eps = 1e-6

    def material_world(phi, side, contact):
        leg = grounded.pose(float(phi)).legs[side]
        return leg.ankle + np.array([phi*s.stride, 0.0]) + rot(contact, math.radians(leg.pitch))

    for phi in np.arange(240) / 240:
        center = grounded.pose(float(phi))
        minus = grounded.pose(float(phi-eps))
        plus = grounded.pose(float(phi+eps))
        for side, leg in center.legs.items():
            if leg.contact and minus.legs[side].contact and plus.legs[side].contact:
                c = grounded.shoe.material_contact(math.radians(leg.pitch))
                v = (material_world(phi+eps, side, c) - material_world(phi-eps, side, c))/(2*eps/s.cycle_hz)
                assert abs(v[0]) < 1e-7


def test_world_ankle_is_continuous_at_takeoff_and_touchdown(grounded):
    s = grounded.style
    eps = 1e-6
    for side, offset in (("near", 0.0), ("far", 0.5)):
        def world(phi):
            return grounded.pose(phi).legs[side].ankle + np.array([phi*s.stride, 0.0])
        for phase in (0.0, s.duty):
            a = phase - offset
            zero = world(a)
            left = (zero - world(a-eps))/(eps/s.cycle_hz)
            right = (world(a+eps) - zero)/(eps/s.cycle_hz)
            assert np.linalg.norm(left - right) < 5e-5


def test_constant_pelvis_drop_preserves_old_bob_and_relative_upper_body(grounded):
    s = grounded.style
    for phi in np.arange(240) / 240:
        old = build_locomotion_pose(float(phi), s)
        new = grounded.pose(float(phi))
        d = np.array([0.0, -grounded.height_offset])
        assert np.array_equal(new.hip, old.hip + d)
        assert np.array_equal(new.shoulder_mid, old.shoulder_mid + d)
        assert new.lean == old.lean
        for side in ("near", "far"):
            assert np.allclose(new.arms[side].wrist - new.hip, old.arms[side].wrist - old.hip, atol=1e-14, rtol=0)


def test_periodic_local_pose_and_world_stride(grounded):
    s = grounded.style
    for phi in (-.27, .02, .33, .61, .84, 1.12):
        a, b = grounded.pose(phi), grounded.pose(phi+1.0)
        for side in ("near", "far"):
            assert np.allclose(a.legs[side].ankle, b.legs[side].ankle, atol=1e-12, rtol=0)
            assert (b.legs[side].ankle[0]+(phi+1)*s.stride) - (a.legs[side].ankle[0]+phi*s.stride) == pytest.approx(s.stride, abs=1e-12)


def test_stride_reach_plan_limits_are_explicit(grounded):
    for multiplier in (.8, 1.15, 1.5):
        walk = GroundedWalk(grounded.style.scaled(stride=multiplier))
        for phi in np.arange(60)/60:
            walk.pose(float(phi))
    for multiplier in (2.0, 4.0):
        with pytest.raises(ValueError, match="reach"):
            GroundedWalk(grounded.style.scaled(stride=multiplier))
