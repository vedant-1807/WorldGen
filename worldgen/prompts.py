"""The twelve scene categories, prompt templates and the prompt-optimization variants.

The "base" style is a plain description. The "optimized" style is the template that
won the prompt search in `worldgen.benchmark` (quality tokens, camera, lighting and a
tuned negative prompt). Both are kept so the gain can be re-measured at any time.
"""
from __future__ import annotations

from dataclasses import dataclass

SCENE_CATEGORIES: dict[str, str] = {
    "medieval_castle": "a medieval stone castle courtyard with towers and banners",
    "enchanted_forest": "an enchanted forest clearing with glowing mushrooms and ancient trees",
    "desert_ruins": "sun-bleached desert ruins with broken columns and drifting sand",
    "snowy_mountain_village": "a snowy mountain village with wooden cabins and smoke from chimneys",
    "cyberpunk_street": "a rain-soaked cyberpunk street with neon signs and holographic billboards",
    "sci_fi_space_station": "the interior corridor of a sci-fi space station with glowing panels",
    "underwater_city": "a sunken underwater city with coral-covered domes and shafts of light",
    "volcanic_wasteland": "a volcanic wasteland with lava rivers and black basalt rock",
    "floating_sky_islands": "floating sky islands connected by rope bridges above the clouds",
    "haunted_graveyard": "a fog-covered haunted graveyard with crooked tombstones and a dead tree",
    "tropical_beach_cove": "a hidden tropical beach cove with palm trees and turquoise water",
    "dwarven_mine": "a torch-lit dwarven mine with wooden supports and veins of glowing ore",
}

PROMPT_STYLES: dict[str, str] = {
    "base": "{scene}, game environment",
    "optimized": (
        "{scene}, game environment concept art, wide establishing shot, "
        "volumetric lighting, highly detailed, sharp focus, 8k, trending on artstation"
    ),
}

NEGATIVE_PROMPTS: dict[str, str] = {
    "base": "",
    "optimized": (
        "blurry, low quality, lowres, jpeg artifacts, text, watermark, signature, "
        "deformed, duplicate, cropped, out of frame, people, characters"
    ),
}


@dataclass(frozen=True)
class Prompt:
    category: str
    style: str
    text: str
    negative: str


def build_prompt(category: str, style: str = "optimized") -> Prompt:
    """Render the prompt and negative prompt for a scene category in a given style."""
    if category not in SCENE_CATEGORIES:
        raise KeyError(f"unknown scene category {category!r}; choose from {sorted(SCENE_CATEGORIES)}")
    if style not in PROMPT_STYLES:
        raise KeyError(f"unknown prompt style {style!r}; choose from {sorted(PROMPT_STYLES)}")
    text = PROMPT_STYLES[style].format(scene=SCENE_CATEGORIES[category])
    return Prompt(category=category, style=style, text=text, negative=NEGATIVE_PROMPTS[style])


def all_prompts(style: str = "optimized") -> list[Prompt]:
    return [build_prompt(c, style) for c in SCENE_CATEGORIES]


def caption_for(category: str) -> str:
    """Training caption: the plain scene description, which is what the LoRA learns to render."""
    return f"{SCENE_CATEGORIES[category]}, game environment"
