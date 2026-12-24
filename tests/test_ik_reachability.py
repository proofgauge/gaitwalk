"""Reachability regressions for the procedural civilian two-bone rig."""

import math

import numpy as np
import pytest

from gaitwalk.rig import clamp_reach, two_bone_ik


def _assert_lengths(root, target, middle, l1, l2):
    assert np.all(np.isfinite(middle))
    assert math.hypot(*(middle - root)) == pytest.approx(l1, rel=2e-11, abs=0.0)
    assert math.hypot(*(target - middle)) == pytest.approx(l2, rel=2e-11, abs=0.0)


def test_public_ik_rejects_unreachable_and_invalid_geometry():
    root = np.array([0.0, 0.0])
    target = np.array([0.0, -0.3])
    cases = [
        (root, root, 0.245, 0.236, "forward"),
        (root, root, 0.25, 0.25, "forward"),
        (root, [0.0, -0.001], 0.245, 0.236, "forward"),
        (root, [0.0, -0.5], 0.245, 0.236, "forward"),
        (root, target, 0.0, 0.236, "forward"),
        (root, target, 0.245, -0.236, "forward"),
        (root, target, math.inf, 0.236, "forward"),
        (root, target, 0.245, math.nan, "forward"),
        (root, target, [0.245], 0.236, "forward"),
        (root, target, 0.245 + 0.1j, 0.236, "forward"),
        ([math.nan, 0.0], target, 0.245, 0.236, "forward"),
        (root, [0.0, math.inf], 0.245, 0.236, "forward"),
        ([0.0], target, 0.245, 0.236, "forward"),
        (root, [[0.0, -0.3]], 0.245, 0.236, "forward"),
        (root, [0.0 + 1j, -0.3], 0.245, 0.236, "forward"),
        (root, target, 0.245, 0.236, "unknown"),
        ([1e308, 0.0], [-1e308, 0.0], 0.245, 0.236, "forward"),
        (root, target, 1e308, 1e308, "forward"),
    ]
    for args in cases:
        with pytest.raises(ValueError):
            two_bone_ik(*args)


def test_reachable_bone_lengths_and_bend_side_dense():
    rng = np.random.default_rng(20261225)
    for _ in range(512):
        l1, l2 = rng.uniform(0.08, 0.48, 2)
        root = rng.uniform(-0.6, 0.6, 2)
        direction = rng.uniform(-math.pi, math.pi)
        distance = rng.uniform(abs(l1 - l2) + 1e-4, l1 + l2 - 1e-4)
        target = root + distance * np.array([math.cos(direction), math.sin(direction)])
        for side, sign in (("forward", 1), ("back", -1)):
            middle = two_bone_ik(root, target, l1, l2, side)
            _assert_lengths(root, target, middle, l1, l2)
            d, v = target - root, middle - root
            assert sign * (d[0] * v[1] - d[1] * v[0]) > 0


def test_true_reach_limits_not_artificially_shortened():
    root = np.array([0.13, -0.4])
    direction = np.array([0.6, -0.8])
    for l1, l2 in ((0.245, 0.236), (0.18, 0.31), (0.31, 0.18)):
        for distance in (abs(l1 - l2), l1 + l2):
            target = root + distance * direction
            fwd = two_bone_ik(root, target, l1, l2, "forward")
            back = two_bone_ik(root, target, l1, l2, "back")
            _assert_lengths(root, target, fwd, l1, l2)
            _assert_lengths(root, target, back, l1, l2)
            assert np.linalg.norm(fwd - back) < 2e-8


def test_limiting_joint_position_is_continuous_from_reachable_side():
    root = np.array([0.13, -0.4])
    direction = np.array([0.6, -0.8])
    for first, second in ((0.245, 0.236), (0.18, 0.31), (0.31, 0.18)):
        lo, hi = abs(first - second), first + second
        for limit, sign in ((lo, 1.0), (hi, -1.0)):
            for bend in ("forward", "back"):
                terminal = two_bone_ik(root, root + limit * direction, first, second, bend)
                errors = []
                for fraction in (1e-3, 1e-5, 1e-7, 1e-9, 1e-11, 1e-13):
                    target = root + (limit + sign * (hi - lo) * fraction) * direction
                    middle = two_bone_ik(root, target, first, second, bend)
                    _assert_lengths(root, target, middle, first, second)
                    errors.append(np.linalg.norm(middle - terminal))
                assert all(a > b for a, b in zip(errors[:-1], errors[1:], strict=True))
                assert errors[-1] < 5e-6


def test_scaled_finite_lengths_and_small_nonzero_equal_bone_reach():
    for scale in (1e-160, 1e-120, 1.0, 1e120, 1e160):
        a, b = 0.245 * scale, 0.236 * scale
        root = np.array([0.1, -0.2]) * scale
        target = root + np.array([0.2, -0.15]) * scale
        _assert_lengths(root, target, two_bone_ik(root, target, a, b), a, b)
    root = np.zeros(2)
    for distance in (1e-14, 1e-10, 1e-7):
        target = np.array([distance, 0.0])
        _assert_lengths(root, target, two_bone_ik(root, target, 0.245, 0.245), 0.245, 0.245)


def test_radial_projection_has_valid_zero_direction_and_validates_bounds():
    root = np.array([0.2, 0.5])
    assert np.array_equal(clamp_reach(root, root, 0.5), root)
    projected = clamp_reach(root, root, 0.5, min_len=0.125)
    assert np.array_equal(projected, root + [0.0, -0.125])
    tiny_nonzero = np.array([np.nextafter(0.0, 1.0), 0.0])
    assert np.allclose(clamp_reach(np.zeros(2), tiny_nonzero, 0.5, 0.1), [0.1, 0.0])
    assert np.allclose(clamp_reach(root, root + [1.0, 0.0], 0.3), root + [0.3, 0.0])
    for maximum, minimum in ((-1.0, 0.0), (math.inf, 0.0), (0.1, 0.2), (0.4, -0.1), (0.4, math.nan)):
        with pytest.raises(ValueError):
            clamp_reach(root, root, maximum, minimum)

def test_large_coordinate_rounding_cannot_hide_unreachable_or_wrong_bone_lengths():
    root = np.array([1e100, 0.0])
    unit = math.ulp(root[0])
    target = root + [2 * unit, 0.0]
    # Exactly representable collinear geometry at this coordinate scale.
    _assert_lengths(root, target, two_bone_ik(root, target, unit, unit), unit, unit)
    # Rounding one step could otherwise make two grossly incorrect bones.
    with pytest.raises(ValueError):
        two_bone_ik(root, target, 0.51 * unit, 0.51 * unit)
    with pytest.raises(ValueError):
        clamp_reach(root, target, 0.51 * unit)

def test_radial_projection_extreme_ratios_and_interior_target_identity():
    origin = np.zeros(2)
    target = clamp_reach(origin, [1e308, 0.0], 1e-100)
    assert math.hypot(*target) == pytest.approx(1e-100, rel=2e-11, abs=0.0)
    assert target[0] > 0.0 and target[1] == 0.0
    with pytest.raises(ValueError):
        clamp_reach([1e100, 0.0], [1.1e100, 0.0], 1e-6)
    intended = np.array([1.0, 0.0])
    assert np.array_equal(clamp_reach([1e16, 0.0], intended, 2e16), intended)
    tiny = np.nextafter(0.0, 1.0)
    point = clamp_reach(origin, [tiny, tiny], 0.2, 0.1)
    assert math.hypot(*point) == pytest.approx(0.1, rel=2e-11)
    assert point[0] == pytest.approx(point[1], rel=2e-11)
    _assert_lengths(origin, np.array([tiny, tiny]),
                    two_bone_ik(origin, [tiny, tiny], 0.245, 0.245), 0.245, 0.245)
