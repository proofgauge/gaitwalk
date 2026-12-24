<div align="center">

# gaitwalk

**Procedural 2D articulated human walk, run, march and gesture animation.**

An analytic two-bone IK rig driven by a biomechanically grounded gait cycle: pelvis bob, torso lean, counter-rotating arms, heel-strike and toe-off foot roll, and spring-damped cloaks, coat tails and scarves. Figures are drawn as smooth, supersampled organic silhouettes with directional rim light and soft contact shadows. Six curated presets, PNG / GIF / MP4 export and a local dark-mode studio. NumPy + Pillow + FFmpeg, CPU only.

![gaitwalk demo](docs/demo.gif)

</div>

## Proof sheet

![Six human-motion presets](docs/proof-sheet.png)

| Preset | Look |
|---|---|
| `casual-stroll` | Relaxed golden-hour walk with natural arm swing and a parallax crowd |
| `sprint-dash` | Forward-leaning athletic sprint with a long stride and fading motion trail |
| `cloak-wanderer` | Hooded traveller walking into the wind with a spring-simulated cloak |
| `roman-march` | Legionary column with helmets, shields and pila marching in cadence |
| `orator-gesture` | Speaker on a lit stage delivering expressive hand and head gestures |
| `rain-commuter` | Commuter under an umbrella walking through slanting rain, scarf trailing |

## Install

```bash
pip install git+https://github.com/proofgauge/gaitwalk
# FFmpeg is only needed for GIF and MP4 output
```

## Quickstart

```bash
# 4-second golden-hour walk
gaitwalk render -p casual-stroll -o stroll.mp4 --duration 4

# Looping GIF of the cloak wanderer
gaitwalk render -p cloak-wanderer -o cloak.gif --width 640 --height 360 --fps 24 --duration 2.41

# A single still at a chosen gait phase
gaitwalk render -p sprint-dash -o sprint.png --phase 0.8

# Faster tempo, longer stride, deeper lean, five figures
gaitwalk render -p roman-march -o march.mp4 --speed 1.2 --stride 1.1 --lean 3 --crowd 5

# 3x2 proof sheet of all six presets
gaitwalk sheet -o proof-sheet.png

# Local dark-mode studio
gaitwalk studio
```

## CLI reference

```
gaitwalk render [-p PRESET] [-o OUTPUT] [options]
    --seed N              random seed for crowd placement (default 7)
    --duration S          clip length in seconds (default 4)
    --fps N               frames per second (default 30)
    --width W --height H  output resolution (default 960x540)
    --speed F             tempo multiplier (default 1)
    --stride F            stride length multiplier (default 1)
    --lean DEG            torso forward lean in degrees (default: preset)
    --crowd N             number of figures, 1-8 (default: preset)
    --cloak F             cloak fullness / flutter multiplier (default 1)
    --phase P             PNG only: gait phase 0-1 to save (default: preset showcase pose)
    --supersample {1,2,3} anti-aliasing factor (default 3 up to 720 px, else 2)
gaitwalk sheet [-o OUTPUT] [--panel-width PX] [--seed N]
gaitwalk studio [--host HOST] [--port PORT] [--no-browser]
gaitwalk presets
```

## Python API

```python
from PIL import Image

from gaitwalk import RenderOptions, list_presets, render_frames, render_still, two_bone_ik

print(list_presets())

# One still frame (RGB uint8 array) at the preset's showcase pose
Image.fromarray(render_still("rain-commuter", 960, 540)).save("rain.png")

# A clip with a longer stride and a fuller cloak
opts = RenderOptions(stride=1.15, cloak=1.4, crowd=1)
frames = list(render_frames("cloak-wanderer", 640, 360, n_frames=58, fps=24, opts=opts))

# The IK solver on its own: knee position for a hip and ankle target
knee = two_bone_ik(root=(0.0, 0.52), target=(0.1, 0.05), l1=0.245, l2=0.236, bend="forward")
```

`RenderOptions` accepts `speed`, `stride`, `lean` (degrees), `crowd`, `cloak`, `ss` (supersampling) and `seed`.

## Studio

`gaitwalk studio` serves a local dark-mode web UI at `http://127.0.0.1:8765/` (standard-library `http.server`; nothing leaves your machine). Pick one of the six presets, move the speed, stride, lean, crowd and cloak sliders, and render a looping live preview. Export the result as PNG, GIF or MP4 from 640x360 up to 1920x1080, including vertical 540x960.

## How it works

1. **Gait cycle.** Each foot follows a stance track that moves backward at the walking speed (so planted feet never slide) and a swing arc that lifts and lands with matching velocity. Foot pitch rolls from heel strike (toes up) through flat stance to toe-off (heel up).
2. **Inverse kinematics.** Hips and ankles are known, and the knee is solved in closed form with the law of cosines; the bend direction is chosen so knees always point forward and elbows backward. Arms swing in counter-rotation to the legs, or are solved by IK when holding an umbrella, shield or gesturing.
3. **Body motion.** The pelvis bobs twice per cycle, lowest just after heel strike, and the torso leans forward with the pace.
4. **Secondary motion.** Cloaks, coat tails and scarves are Verlet chains with distance constraints, damping, gravity and gusting wind, so cloth follows through and settles naturally.
5. **Silhouette drawing.** Limbs are smooth tapered capsules along Catmull-Rom splines, with profiled torso, head, hands and feet, rasterised at 2-3x and downsampled with Lanczos for clean anti-aliased edges.
6. **Lighting.** Each figure gets a directional rim light on the side facing the key light, two-tone separation of far-side limbs, and soft contact shadows that tighten under planted feet.

## License

MIT
