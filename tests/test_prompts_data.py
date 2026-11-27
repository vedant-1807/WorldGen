import json

import pytest

from worldgen.data import ImageCaptionDataset, make_layouts, make_synthetic_dataset, procedural_layout, read_captions
from worldgen.prompts import NEGATIVE_PROMPTS, PROMPT_STYLES, SCENE_CATEGORIES, all_prompts, build_prompt, caption_for


def test_twelve_categories_and_two_styles():
    assert len(SCENE_CATEGORIES) == 12
    assert set(PROMPT_STYLES) == {"base", "optimized"} == set(NEGATIVE_PROMPTS)


def test_build_prompt_includes_scene_and_style_tokens():
    p = build_prompt("medieval_castle", "optimized")
    assert SCENE_CATEGORIES["medieval_castle"] in p.text
    assert "volumetric lighting" in p.text and p.negative
    base = build_prompt("medieval_castle", "base")
    assert base.negative == "" and len(base.text) < len(p.text)
    with pytest.raises(KeyError):
        build_prompt("moon_base")
    assert len(all_prompts()) == 12
    assert caption_for("dwarven_mine").endswith("game environment")


def test_procedural_layout_is_deterministic_and_square():
    a = procedural_layout("desert_ruins", size=64, seed=3)
    b = procedural_layout("desert_ruins", size=64, seed=3)
    c = procedural_layout("desert_ruins", size=64, seed=4)
    assert a.size == (64, 64) and a.tobytes() == b.tobytes() and a.tobytes() != c.tobytes()


def test_synthetic_dataset_round_trip(tmp_path):
    captions_path = make_synthetic_dataset(tmp_path, per_category=2, size=32)
    rows = [json.loads(l) for l in captions_path.read_text().splitlines()]
    assert len(rows) == 24
    caps = read_captions(tmp_path)
    assert len(caps) == 24
    ds = ImageCaptionDataset(tmp_path, resolution=16, random_flip=False)
    item = ds[0]
    assert item["pixel_values"].shape == (3, 16, 16)
    assert -1.0 <= item["pixel_values"].min() and item["pixel_values"].max() <= 1.0
    assert item["caption"] == caps[item["file"]]
    assert len(make_layouts(tmp_path / "l", per_category=1, size=32)) == 12
