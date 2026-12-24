"""Frame export: PNG stills, palette-optimised GIF loops and H.264 MP4 via FFmpeg."""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Iterable
from pathlib import Path

import numpy as np
from PIL import Image

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
VIDEO_EXTS = {".gif", ".mp4"}


def ffmpeg_exe() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("ffmpeg was not found on PATH; it is required for GIF and MP4 output")
    return exe


def save_image(arr: np.ndarray, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray(arr, "RGB")
    if p.suffix.lower() in (".jpg", ".jpeg"):
        img.save(p, quality=95, subsampling=0)
    else:
        img.save(p)


class ClipWriter:
    """Pipe RGB frames into FFmpeg (MP4) or collect them for a high-quality GIF."""

    def __init__(self, path: str | Path, width: int, height: int, fps: float, crf: int = 15):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.gif = self.path.suffix.lower() == ".gif"
        self.w, self.h = width - width % 2, height - height % 2
        self.fps = fps
        self.frames: list[Image.Image] = []
        self.count = 0
        self.proc = None
        if not self.gif:
            cmd = [ffmpeg_exe(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                   "-s", f"{self.w}x{self.h}", "-r", f"{fps:.4f}", "-i", "-",
                   "-c:v", "libx264", "-preset", "slow", "-crf", str(crf),
                   "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(self.path)]
            self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    def write(self, arr: np.ndarray) -> None:
        img = Image.fromarray(arr, "RGB")
        if img.size != (self.w, self.h):
            img = img.crop((0, 0, self.w, self.h))
        if self.gif:
            self.frames.append(img)
        else:
            assert self.proc is not None and self.proc.stdin is not None
            self.proc.stdin.write(np.asarray(img, np.uint8).tobytes())
        self.count += 1

    def close(self) -> None:
        if self.gif:
            if not self.frames:
                raise RuntimeError("no frames to write")
            # global palette sampled across the clip keeps fire gradients and ember trails stable
            step = max(1, len(self.frames) // 24)
            sample = self.frames[::step]
            strip = Image.new("RGB", (self.w, self.h * len(sample)))
            for i, f in enumerate(sample):
                strip.paste(f, (0, i * self.h))
            pal = strip.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
            q = [f.quantize(palette=pal, dither=Image.Dither.FLOYDSTEINBERG) for f in self.frames]
            q[0].save(self.path, save_all=True, append_images=q[1:], loop=0,
                      duration=int(round(1000.0 / self.fps)), disposal=1, optimize=False)
            return
        assert self.proc is not None
        if self.proc.stdin:
            self.proc.stdin.close()
        err = self.proc.stderr.read() if self.proc.stderr else b""
        if self.proc.wait() != 0:
            raise RuntimeError(f"ffmpeg failed: {err.decode(errors='replace')}")

    def __enter__(self) -> ClipWriter:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def write_clip(frames: Iterable[np.ndarray], path: str | Path, fps: float) -> int:
    it = iter(frames)
    first = next(it)
    h, w = first.shape[:2]
    n = 0
    with ClipWriter(path, w, h, fps) as cw:
        cw.write(first)
        n += 1
        for f in it:
            cw.write(f)
            n += 1
    return n
