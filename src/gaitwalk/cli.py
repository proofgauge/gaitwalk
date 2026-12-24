"""Command-line interface for gaitwalk."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from gaitwalk import __version__
from gaitwalk.media import IMAGE_EXTS, VIDEO_EXTS, save_image, write_clip
from gaitwalk.presets import PRESETS, list_presets
from gaitwalk.render import RenderOptions, render_frames, render_still


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="gaitwalk",
        description="Procedural 2D articulated human walk, run, march and gesture animation.",
    )
    p.add_argument("--version", action="version", version=f"gaitwalk {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("render", help="render a preset to PNG, GIF or MP4")
    r.add_argument("-p", "--preset", default="casual-stroll", choices=list_presets())
    r.add_argument("-o", "--output", default="gaitwalk.mp4", help="output path (.png .jpg .gif .mp4)")
    r.add_argument("--seed", type=int, default=7)
    r.add_argument("--duration", type=float, default=4.0, help="clip length in seconds")
    r.add_argument("--fps", type=int, default=30)
    r.add_argument("--width", type=int, default=960)
    r.add_argument("--height", type=int, default=540)
    r.add_argument("--speed", type=float, default=1.0, help="tempo multiplier")
    r.add_argument("--stride", type=float, default=1.0, help="stride length multiplier")
    r.add_argument("--lean", type=float, default=None, help="torso forward lean in degrees")
    r.add_argument("--crowd", type=int, default=None, help="number of figures (1-8)")
    r.add_argument("--cloak", type=float, default=1.0, help="cloak fullness / flutter multiplier")
    r.add_argument("--phase", type=float, default=None, help="for PNG: gait phase (0-1) to save")
    r.add_argument("--supersample", type=int, default=None, choices=(1, 2, 3), help="anti-aliasing factor")

    s = sub.add_parser("sheet", help="render the 3x2 six-preset proof sheet")
    s.add_argument("-o", "--output", default="proof-sheet.png")
    s.add_argument("--panel-width", type=int, default=560)
    s.add_argument("--seed", type=int, default=7)

    st = sub.add_parser("studio", help="launch the local dark-mode web studio")
    st.add_argument("--host", default="127.0.0.1")
    st.add_argument("--port", type=int, default=8765)
    st.add_argument("--no-browser", action="store_true")

    sub.add_parser("presets", help="list the six human-motion presets")
    return p


def options_from_args(ns: argparse.Namespace) -> RenderOptions:
    if ns.speed <= 0 or ns.stride <= 0:
        raise ValueError("speed and stride must be positive")
    if ns.cloak < 0:
        raise ValueError("cloak must be non-negative")
    if ns.crowd is not None and not 1 <= ns.crowd <= 8:
        raise ValueError("crowd must be between 1 and 8")
    return RenderOptions(speed=ns.speed, stride=ns.stride, lean=ns.lean, crowd=ns.crowd,
                         cloak=ns.cloak, ss=ns.supersample, seed=ns.seed)


def cmd_render(ns: argparse.Namespace) -> int:
    out = Path(ns.output)
    ext = out.suffix.lower()
    if ext not in IMAGE_EXTS | VIDEO_EXTS:
        raise ValueError(f"unsupported output type '{ext}'; use .png, .jpg, .gif or .mp4")
    if not (32 <= ns.width <= 4096 and 32 <= ns.height <= 4096):
        raise ValueError("width and height must be between 32 and 4096")
    opts = options_from_args(ns)
    if ext in IMAGE_EXTS:
        save_image(render_still(ns.preset, ns.width, ns.height, ns.phase, opts), out)
        print(f"wrote {out} ({ns.width}x{ns.height}, {ns.preset})")
        return 0
    if ns.duration <= 0 or ns.fps <= 0:
        raise ValueError("duration and fps must be positive")
    n = max(1, int(round(ns.duration * ns.fps)))
    count = write_clip(render_frames(ns.preset, ns.width, ns.height, n, ns.fps, opts), out, ns.fps)
    print(f"wrote {out} ({count} frames, {ns.preset})")
    return 0


def cmd_sheet(ns: argparse.Namespace) -> int:
    from gaitwalk.sheet import proof_sheet

    if ns.panel_width < 160:
        raise ValueError("panel width must be at least 160")
    sheet = proof_sheet(panel_w=ns.panel_width, seed=ns.seed)
    out = Path(ns.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    print(f"wrote {out} ({sheet.width}x{sheet.height})")
    return 0


def cmd_presets() -> int:
    for slug in list_presets():
        p = PRESETS[slug]
        print(f"{slug:<18} {p.name:<18} {p.tagline}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ns = build_parser().parse_args(argv)
    try:
        if ns.cmd == "render":
            return cmd_render(ns)
        if ns.cmd == "sheet":
            return cmd_sheet(ns)
        if ns.cmd == "presets":
            return cmd_presets()
        if ns.cmd == "studio":
            from gaitwalk.studio import serve

            serve(ns.host, ns.port, open_browser=not ns.no_browser)
            return 0
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
