"""Proof sheet: a labelled 3x2 showcase of the six human-motion presets."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from gaitwalk.presets import PRESETS, list_presets
from gaitwalk.render import RenderOptions, render_still

BG = (11, 11, 14)
INK = (240, 234, 226)
MUTED = (150, 142, 136)
ACCENT = (232, 164, 96)

_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
)
_BOLD_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
)


def _font(size: int, bold: bool = False):
    for path in (_BOLD_CANDIDATES if bold else _FONT_CANDIDATES):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def _shadow(canvas: Image.Image, box: tuple[int, int, int, int], blur: int, alpha: int) -> None:
    x0, y0, x1, y1 = box
    pad = blur * 3
    sh = Image.new("L", (x1 - x0 + pad * 2, y1 - y0 + pad * 2), 0)
    ImageDraw.Draw(sh).rectangle([pad, pad, pad + x1 - x0, pad + y1 - y0], fill=alpha)
    sh = sh.filter(ImageFilter.GaussianBlur(blur))
    canvas.paste(Image.new("RGB", sh.size, (0, 0, 0)), (x0 - pad, y0 - pad + blur // 2), sh)


def proof_sheet(panel_w: int = 560, seed: int = 7) -> Image.Image:
    """Render all six presets at their showcase pose and lay them out as a labelled 3x2 sheet."""
    slugs = list_presets()
    cols, rows = 3, 2
    pw = int(panel_w)
    ph = int(round(pw * 9 / 16))
    gap_x, gap_y = int(pw * 0.06), int(pw * 0.07)
    side = int(pw * 0.09)
    head_h = int(pw * 0.30)
    label_h = int(pw * 0.15)
    W = side * 2 + cols * pw + (cols - 1) * gap_x
    H = head_h + rows * (ph + label_h) + (rows - 1) * gap_y + int(pw * 0.08)

    yy = np.linspace(0, 1, H, dtype=np.float32)[:, None]
    xx = np.linspace(-1, 1, W, dtype=np.float32)[None, :]
    glow = np.exp(-((xx / 0.9) ** 2 + (yy / 0.35) ** 2))
    bg = np.zeros((H, W, 3), np.float32)
    bg[...] = np.array(BG, np.float32) / 255.0
    bg += glow[..., None] * np.array([0.05, 0.035, 0.025], np.float32)
    canvas = Image.fromarray((np.clip(bg, 0, 1) * 255).astype(np.uint8), "RGB")
    d = ImageDraw.Draw(canvas)

    f_title = _font(int(pw * 0.085), bold=True)
    f_sub = _font(int(pw * 0.032))
    f_name = _font(int(pw * 0.042), bold=True)
    f_tag = _font(int(pw * 0.026))
    d.text((side, int(head_h * 0.26)), "gaitwalk", font=f_title, fill=INK)
    d.text((side, int(head_h * 0.64)),
           "Procedural 2D human walk, run, march and gesture animation  ·  analytic 2-bone IK  ·  six presets",
           font=f_sub, fill=MUTED)
    d.line([(side, head_h - int(pw * 0.035)), (W - side, head_h - int(pw * 0.035))], fill=(52, 46, 44), width=2)

    for i, slug in enumerate(slugs):
        p = PRESETS[slug]
        r, c = divmod(i, cols)
        x = side + c * (pw + gap_x)
        y = head_h + r * (ph + label_h + gap_y)
        panel = Image.fromarray(render_still(slug, pw, ph, opts=RenderOptions(seed=seed)), "RGB")
        _shadow(canvas, (x, y, x + pw, y + ph), blur=max(6, pw // 30), alpha=170)
        canvas.paste(panel, (x, y))
        d.rectangle([x - 1, y - 1, x + pw, y + ph], outline=(60, 54, 52))
        ty = y + ph + int(pw * 0.025)
        d.text((x, ty), p.name, font=f_name, fill=INK)
        d.text((x + pw, ty + int(pw * 0.010)), slug, font=f_tag, fill=ACCENT, anchor="ra")
        d.text((x, ty + int(pw * 0.062)), p.tagline, font=f_tag, fill=MUTED)
    return canvas
