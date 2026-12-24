"""Test suite for gaitwalk."""

from __future__ import annotations

import json
import math
import shutil
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import pytest
from PIL import Image

import gaitwalk
from gaitwalk import cli, studio
from gaitwalk.cloth import VerletChain
from gaitwalk.presets import PRESETS, get_preset, list_presets
from gaitwalk.render import RenderOptions, build_orator_pose, render_frames, render_still
from gaitwalk.rig import (
    MARCH,
    PROP,
    SPRINT,
    WALK,
    arm_ik,
    build_locomotion_pose,
    foot_track,
    leg_pose,
    two_bone_ik,
)

EXPECTED = ["casual-stroll", "sprint-dash", "cloak-wanderer", "roman-march", "orator-gesture", "rain-commuter"]


def dist(a, b) -> float:
    return float(math.hypot(a[0] - b[0], a[1] - b[1]))


# ------------------------------------------------------------------------------------------ IK


def test_two_bone_ik_preserves_bone_lengths():
    root = np.array([0.0, 0.5])
    for tx in np.linspace(-0.2, 0.2, 7):
        tgt = np.array([tx, 0.10])
        knee = two_bone_ik(root, tgt, PROP.thigh, PROP.shin)
        assert dist(root, knee) == pytest.approx(PROP.thigh, abs=1e-6)
        assert dist(knee, tgt) == pytest.approx(PROP.shin, abs=1e-3)


def test_knee_bends_forward_and_elbow_bends_back():
    hip = np.array([0.0, 0.52])
    ankle = np.array([0.0, 0.05])
    assert two_bone_ik(hip, ankle, PROP.thigh, PROP.shin, bend="forward")[0] > 0
    sh = np.array([0.0, 0.8])
    hand = np.array([0.0, 0.5])
    assert two_bone_ik(sh, hand, PROP.upper_arm, PROP.forearm, bend="back")[0] < 0


def test_ik_handles_coincident_target():
    root = np.array([0.0, 0.5])
    with pytest.raises(ValueError, match="coincident"):
        two_bone_ik(root, root, PROP.thigh, PROP.shin)


def test_arm_ik_reaches_target_within_limits():
    sh = np.array([0.0, 0.8])
    arm = arm_ik(sh, np.array([0.25, 0.75]))
    assert dist(sh, arm.elbow) == pytest.approx(PROP.upper_arm, abs=1e-6)
    assert dist(arm.elbow, arm.wrist) == pytest.approx(PROP.forearm, abs=1e-6)
    far = arm_ik(sh, np.array([3.0, 0.8]))
    assert dist(sh, far.wrist) <= (PROP.upper_arm + PROP.forearm)


# ---------------------------------------------------------------------------------------- gait


@pytest.mark.parametrize("style", [WALK, SPRINT, MARCH])
def test_leg_bones_keep_length_through_cycle(style):
    for phi in np.linspace(0, 1, 24, endpoint=False):
        pose = build_locomotion_pose(phi, style)
        for leg in pose.legs.values():
            assert dist(leg.hip, leg.knee) == pytest.approx(PROP.thigh, abs=1e-6)
            assert dist(leg.knee, leg.ankle) == pytest.approx(PROP.shin, abs=1e-6)
            assert leg.knee[0] >= min(leg.hip[0], leg.ankle[0]) - 1e-6


@pytest.mark.parametrize("style", [WALK, SPRINT, MARCH])
def test_stance_foot_stays_on_ground(style):
    for psi in np.linspace(0, style.duty * 0.98, 12):
        leg = leg_pose(np.array([0.0, 0.5]), psi, style)
        assert leg.contact
        lowest = min(leg.heel[1], leg.toe[1])
        assert -0.03 < lowest < 0.06


def test_swing_foot_lifts_off_ground():
    mid_swing = WALK.duty + (1 - WALK.duty) * 0.5
    leg = leg_pose(np.array([0.0, 0.5]), mid_swing, WALK)
    assert not leg.contact
    assert leg.sole_y > 0.02


def test_heel_strike_and_toe_off_pitch():
    _, p0, _ = foot_track(0.0, WALK)
    _, p_end, _ = foot_track(WALK.duty - 1e-3, WALK)
    assert p0 > 5.0  # toes up at heel strike
    assert p_end < -20.0  # heel up at toe-off


def test_planted_foot_moves_backward_relative_to_hip():
    xs = [foot_track(p, WALK)[0] for p in np.linspace(0, WALK.duty * 0.95, 8)]
    assert all(b < a for a, b in zip(xs[:-1], xs[1:], strict=True))


def test_gait_cycle_is_periodic():
    a = build_locomotion_pose(0.37, WALK)
    b = build_locomotion_pose(1.37, WALK)
    for side in ("near", "far"):
        assert np.allclose(a.legs[side].ankle, b.legs[side].ankle)
        assert np.allclose(a.arms[side].wrist, b.arms[side].wrist)


def test_arms_counter_rotate_against_legs():
    pose = build_locomotion_pose(0.0, WALK)  # near leg forward at heel strike
    near_leg_fwd = pose.legs["near"].ankle[0] > pose.legs["far"].ankle[0]
    near_arm_back = pose.arms["near"].wrist[0] < pose.arms["far"].wrist[0]
    assert near_leg_fwd and near_arm_back


def test_sprint_has_flight_phase_and_walk_does_not():
    phases = np.linspace(0, 1, 100, endpoint=False)

    def both_airborne(style):
        return any(not (foot_track(p, style)[2] or foot_track(p + 0.5, style)[2]) for p in phases)

    assert both_airborne(SPRINT)
    assert not both_airborne(WALK)


def test_style_scaled_changes_tempo_and_lean():
    s = WALK.scaled(speed=2.0, stride=1.0, lean=10.0)
    assert s.cadence == pytest.approx(WALK.cadence * 2)
    assert math.degrees(s.lean) == pytest.approx(10.0)


def test_orator_pose_arms_connected():
    for t in np.linspace(0, 8, 16):
        pose = build_orator_pose(float(t))
        for arm in pose.arms.values():
            assert dist(arm.shoulder, arm.elbow) == pytest.approx(PROP.upper_arm, abs=1e-6)
            assert dist(arm.elbow, arm.wrist) == pytest.approx(PROP.forearm, abs=1e-6)


# --------------------------------------------------------------------------------------- cloth


def test_verlet_chain_keeps_segment_lengths_and_anchor():
    chain = VerletChain((0.0, 1.0), 8, 0.5, damping=0.95)
    anchor = np.array([0.1, 0.9])
    for _ in range(60):
        chain.step(anchor, 1 / 60, wind=(-3.0, 0.0))
    pts = chain.points
    assert np.allclose(pts[0], anchor)
    seg = np.hypot(*np.diff(pts, axis=0).T)
    assert np.all(np.abs(seg - chain.seg) < 0.02)


def test_verlet_chain_is_blown_by_wind():
    left = VerletChain((0.0, 1.0), 6, 0.4)
    right = VerletChain((0.0, 1.0), 6, 0.4)
    for _ in range(90):
        left.step((0.0, 1.0), 1 / 60, wind=(-4.0, 0.0))
        right.step((0.0, 1.0), 1 / 60, wind=(4.0, 0.0))
    assert left.points[-1][0] < right.points[-1][0]


# ------------------------------------------------------------------------------------- presets


def test_six_presets_in_order():
    assert list_presets() == EXPECTED
    assert set(PRESETS) == set(EXPECTED)


def test_unknown_preset_raises():
    with pytest.raises(ValueError):
        get_preset("moonwalk")


def test_version():
    assert gaitwalk.__version__ == "1.0.0"


# -------------------------------------------------------------------------------------- render


@pytest.mark.parametrize("slug", EXPECTED)
def test_render_still_shape_and_content(slug):
    img = render_still(slug, 192, 108, opts=RenderOptions(ss=2))
    assert img.shape == (108, 192, 3) and img.dtype == np.uint8
    assert img.std() > 8.0


def test_render_is_deterministic():
    a = render_still("roman-march", 160, 90)
    b = render_still("roman-march", 160, 90)
    assert np.array_equal(a, b)


def test_phase_changes_pose():
    a = render_still("casual-stroll", 160, 90, phase=0.0)
    b = render_still("casual-stroll", 160, 90, phase=0.3)
    assert not np.array_equal(a, b)


def test_crowd_option_changes_frame():
    a = render_still("casual-stroll", 192, 108, opts=RenderOptions(crowd=1))
    b = render_still("casual-stroll", 192, 108, opts=RenderOptions(crowd=4))
    assert not np.array_equal(a, b)


def test_render_frames_count():
    frames = list(render_frames("sprint-dash", 128, 72, 4, 24))
    assert len(frames) == 4
    assert all(f.shape == (72, 128, 3) for f in frames)


# ----------------------------------------------------------------------------------------- CLI


def test_cli_render_png(tmp_path):
    out = tmp_path / "still.png"
    assert cli.main(["render", "-p", "rain-commuter", "-o", str(out), "--width", "160", "--height", "90"]) == 0
    assert Image.open(out).size == (160, 90)


def test_cli_render_mp4_and_gif(tmp_path):
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not installed")
    mp4 = tmp_path / "clip.mp4"
    gif = tmp_path / "clip.gif"
    args = ["--width", "128", "--height", "72", "--duration", "0.2", "--fps", "10"]
    assert cli.main(["render", "-p", "cloak-wanderer", "-o", str(mp4), *args]) == 0
    assert cli.main(["render", "-p", "orator-gesture", "-o", str(gif), *args]) == 0
    assert mp4.stat().st_size > 500
    assert Image.open(gif).n_frames == 2


def test_cli_render_with_options(tmp_path):
    out = tmp_path / "opts.png"
    rc = cli.main(["render", "-o", str(out), "--width", "128", "--height", "72", "--speed", "1.3",
                   "--stride", "0.9", "--lean", "6", "--crowd", "2", "--cloak", "1.5", "--phase", "0.4"])
    assert rc == 0 and out.exists()


@pytest.mark.parametrize("bad", [
    ["render", "-o", "x.bmp"],
    ["render", "-o", "x.png", "--width", "8"],
    ["render", "-o", "x.mp4", "--duration", "-1"],
    ["render", "-o", "x.png", "--crowd", "0"],
    ["render", "-o", "x.png", "--speed", "0"],
])
def test_cli_rejects_bad_arguments(bad, tmp_path):
    bad = [str(tmp_path / b) if b.startswith("x.") else b for b in bad]
    assert cli.main(bad) == 2


def test_cli_presets(capsys):
    assert cli.main(["presets"]) == 0
    out = capsys.readouterr().out
    assert all(slug in out for slug in EXPECTED)


def test_cli_sheet(tmp_path):
    out = tmp_path / "sheet.png"
    assert cli.main(["sheet", "-o", str(out), "--panel-width", "160"]) == 0
    w, h = Image.open(out).size
    assert w > h


def test_cli_version(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["--version"])
    assert exc.value.code == 0
    assert "1.0.0" in capsys.readouterr().out


# -------------------------------------------------------------------------------------- studio


def test_studio_parse_request_validation():
    preset, opts = studio.parse_request({"preset": "sprint-dash", "speed": 1.5, "crowd": 2})
    assert preset == "sprint-dash" and opts.speed == 1.5 and opts.crowd == 2
    for bad in ({"preset": "nope"}, {"speed": 9}, {"lean": 90}, {"crowd": 20}, {"cloak": -1}):
        with pytest.raises(ValueError):
            studio.parse_request(bad)


def test_studio_presets_payload():
    payload = studio.presets_payload()
    assert [p["slug"] for p in payload] == EXPECTED


def test_studio_html_has_controls():
    html = studio.INDEX_HTML
    for token in ("id=\"speed\"", "id=\"stride\"", "id=\"lean\"", "id=\"cloak\"", "data-fmt=\"mp4\""):
        assert token in html


@pytest.fixture
def server():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), studio.Handler)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


def _post(url, payload):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    return urllib.request.urlopen(req, timeout=120)


def test_studio_http_endpoints(server):
    assert b"gaitwalk studio" in urllib.request.urlopen(server + "/").read()
    presets = json.loads(urllib.request.urlopen(server + "/api/presets").read())
    assert len(presets) == 6
    res = _post(server + "/api/preview", {"preset": "casual-stroll", "width": 128, "height": 72, "frames": 6})
    assert res.headers["Content-Type"] == "image/gif" and res.read(6)[:3] == b"GIF"
    res = _post(server + "/api/export", {"preset": "roman-march", "format": "png", "width": 128, "height": 72})
    assert res.read(8) == b"\x89PNG\r\n\x1a\n"
    with pytest.raises(urllib.error.HTTPError) as exc:
        _post(server + "/api/export", {"preset": "bad"})
    assert exc.value.code == 400
    with pytest.raises(urllib.error.HTTPError):
        urllib.request.urlopen(server + "/missing")
