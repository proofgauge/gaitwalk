"""gaitwalk: procedural 2D articulated human walk, run, march and gesture animation."""

from gaitwalk.presets import PRESETS, Preset, get_preset, list_presets
from gaitwalk.render import ClipRenderer, RenderOptions, render_frames, render_still
from gaitwalk.rig import PROP, two_bone_ik

__version__ = "1.0.0"

__all__ = [
    "PRESETS",
    "PROP",
    "ClipRenderer",
    "Preset",
    "RenderOptions",
    "__version__",
    "get_preset",
    "list_presets",
    "render_frames",
    "render_still",
    "two_bone_ik",
]
