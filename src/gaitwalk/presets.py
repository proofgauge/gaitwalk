"""The six curated human-motion presets and their scene styling."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from gaitwalk.rig import MARCH, SPRINT, WALK, GaitStyle

Color = tuple[int, int, int]


@dataclass(frozen=True)
class FigureLook:
    hair: str = "short"
    build: str = "average"
    garment: str = "fitted"  # fitted | coat | tunic | toga
    shoe: str = "shoe"
    cloak: bool = False
    hood: bool = False
    helmet: bool = False
    shield: bool = False
    pilum: bool = False
    coat_tail: bool = False
    scarf: bool = False
    umbrella: bool = False
    bag: bool = False
    belly: float = 0.0


@dataclass(frozen=True)
class SceneLook:
    sky_top: Color
    sky_horizon: Color
    glow: Color
    glow_pos: tuple[float, float]  # fractions of width / height
    glow_radius: float
    ground: Color
    ground_far: Color
    body: Color
    far_body: Color
    rim: Color
    rim_strength: float = 0.8
    rim_dir: tuple[float, float] = (1.0, -0.35)  # image space, direction toward the light
    shadow: float = 0.45
    hills: Color | None = None
    stage: bool = False
    rain: bool = False
    dust: bool = False
    trail: bool = False
    wet: bool = False
    horizon: float = 0.80  # ground line as fraction of height
    vignette: float = 0.35


@dataclass(frozen=True)
class Preset:
    slug: str
    name: str
    tagline: str
    motion: str  # locomotion | orator
    style: GaitStyle
    look: FigureLook
    scene: SceneLook
    crowd: int = 1
    figure_scale: float = 0.66  # figure height as fraction of frame height
    sheet_phase: float = 0.0
    wind: float = 0.0
    extras: dict = field(default_factory=dict)


PRESETS: dict[str, Preset] = {
    "casual-stroll": Preset(
        slug="casual-stroll",
        name="Casual Stroll",
        tagline="Golden-hour walk with natural arm swing",
        motion="locomotion",
        style=WALK,
        look=FigureLook(hair="short"),
        scene=SceneLook(
            sky_top=(58, 44, 92), sky_horizon=(252, 168, 92), glow=(255, 214, 140),
            glow_pos=(0.74, 0.70), glow_radius=0.42, ground=(46, 28, 36), ground_far=(120, 66, 62),
            body=(24, 14, 24), far_body=(112, 62, 78), rim=(255, 196, 120), rim_strength=0.85,
            rim_dir=(1.0, -0.3), hills=(150, 84, 84),
        ),
        crowd=3,
        sheet_phase=0.02,
    ),
    "sprint-dash": Preset(
        slug="sprint-dash",
        name="Sprint Dash",
        tagline="Athletic sprint with stride and motion trail",
        motion="locomotion",
        style=SPRINT,
        look=FigureLook(hair="crop", build="athletic"),
        scene=SceneLook(
            sky_top=(14, 30, 58), sky_horizon=(64, 150, 190), glow=(170, 236, 255),
            glow_pos=(0.25, 0.30), glow_radius=0.55, ground=(16, 26, 40), ground_far=(30, 62, 86),
            body=(6, 10, 20), far_body=(40, 80, 110), rim=(120, 226, 255), rim_strength=0.95,
            rim_dir=(0.9, -0.45), trail=True, horizon=0.82,
        ),
        figure_scale=0.62,
        sheet_phase=0.80,
    ),
    "cloak-wanderer": Preset(
        slug="cloak-wanderer",
        name="Cloak Wanderer",
        tagline="Hooded traveller, wind-blown spring cloak",
        motion="locomotion",
        style=replace(WALK, speed=0.66, cadence=1.66, lean=0.10, arm_swing_deg=10.0, bob=0.013),
        look=FigureLook(garment="coat", cloak=True, hood=True, hair="none"),
        scene=SceneLook(
            sky_top=(70, 84, 104), sky_horizon=(196, 190, 176), glow=(236, 222, 196),
            glow_pos=(0.80, 0.42), glow_radius=0.5, ground=(52, 54, 52), ground_far=(112, 112, 104),
            body=(22, 22, 26), far_body=(120, 122, 120), rim=(240, 226, 200), rim_strength=0.8,
            rim_dir=(1.0, -0.25), hills=(128, 132, 132), dust=True,
        ),
        figure_scale=0.64,
        sheet_phase=0.05,
        wind=-2.6,
    ),
    "roman-march": Preset(
        slug="roman-march",
        name="Roman March",
        tagline="Legionary column marching in cadence",
        motion="locomotion",
        style=MARCH,
        look=FigureLook(garment="tunic", helmet=True, shield=True, pilum=True, shoe="sandal",
                        hair="none", build="athletic"),
        scene=SceneLook(
            sky_top=(92, 132, 176), sky_horizon=(236, 206, 156), glow=(255, 236, 190),
            glow_pos=(0.30, 0.25), glow_radius=0.5, ground=(112, 82, 52), ground_far=(170, 132, 86),
            body=(40, 22, 16), far_body=(120, 84, 60), rim=(255, 214, 150), rim_strength=0.75,
            rim_dir=(-0.8, -0.5), hills=(176, 150, 112), dust=True, horizon=0.80,
        ),
        crowd=4,
        figure_scale=0.60,
        sheet_phase=0.90,
    ),
    "orator-gesture": Preset(
        slug="orator-gesture",
        name="Orator Gesture",
        tagline="Stage speaker with expressive gestures",
        motion="orator",
        style=WALK,
        look=FigureLook(garment="toga", hair="short"),
        scene=SceneLook(
            sky_top=(16, 10, 22), sky_horizon=(62, 30, 40), glow=(255, 206, 140),
            glow_pos=(0.52, 0.36), glow_radius=0.48, ground=(30, 18, 20), ground_far=(70, 36, 34),
            body=(10, 6, 10), far_body=(60, 36, 40), rim=(255, 190, 110), rim_strength=0.95,
            rim_dir=(0.3, -1.0), stage=True, horizon=0.84,
        ),
        figure_scale=0.66,
        sheet_phase=0.30,
    ),
    "rain-commuter": Preset(
        slug="rain-commuter",
        name="Rain Commuter",
        tagline="Umbrella commuter in slanting rain",
        motion="locomotion",
        style=replace(WALK, speed=0.82, cadence=1.95, lean=0.08, arm_swing_deg=18.0),
        look=FigureLook(garment="coat", coat_tail=True, scarf=True, umbrella=True, bag=True,
                        hair="short"),
        scene=SceneLook(
            sky_top=(26, 36, 58), sky_horizon=(96, 116, 140), glow=(170, 196, 220),
            glow_pos=(0.62, 0.40), glow_radius=0.6, ground=(24, 30, 42), ground_far=(58, 72, 92),
            body=(8, 10, 18), far_body=(60, 74, 96), rim=(176, 210, 240), rim_strength=0.85,
            rim_dir=(-0.7, -0.6), rain=True, wet=True, hills=(52, 64, 84),
        ),
        crowd=2,
        figure_scale=0.62,
        sheet_phase=0.04,
        wind=-1.6,
    ),
}


def list_presets() -> list[str]:
    return list(PRESETS)


def get_preset(slug: str) -> Preset:
    try:
        return PRESETS[slug]
    except KeyError:
        raise ValueError(f"unknown preset '{slug}'; choose from {', '.join(PRESETS)}") from None
