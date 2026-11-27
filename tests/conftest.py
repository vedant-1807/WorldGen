"""Tiny, randomly initialised diffusion components so the suite runs on CPU in seconds with no downloads."""
from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image


@pytest.fixture
def tiny_unet():
    from diffusers import UNet2DConditionModel

    torch.manual_seed(0)
    return UNet2DConditionModel(
        sample_size=16,
        in_channels=4,
        out_channels=4,
        layers_per_block=1,
        block_out_channels=(32, 64),
        down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"),
        up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"),
        cross_attention_dim=32,
        attention_head_dim=8,
        norm_num_groups=32,
    )


@pytest.fixture(scope="session")
def tiny_vae():
    from diffusers import AutoencoderKL

    torch.manual_seed(0)
    return AutoencoderKL(
        in_channels=3,
        out_channels=3,
        down_block_types=("DownEncoderBlock2D",),
        up_block_types=("UpDecoderBlock2D",),
        block_out_channels=(32,),
        layers_per_block=1,
        latent_channels=4,
        norm_num_groups=32,
        sample_size=16,
    )


@pytest.fixture(scope="session")
def noise_scheduler():
    from diffusers import DDPMScheduler

    return DDPMScheduler(num_train_timesteps=1000, beta_schedule="scaled_linear")


@pytest.fixture
def rgb_image():
    rng = np.random.default_rng(0)
    arr = np.zeros((64, 64, 3), np.uint8)
    arr[:, :, :] = 40
    arr[16:48, 16:48] = 220  # a bright square gives clean edges
    arr += rng.integers(0, 5, arr.shape, dtype=np.uint8)
    return Image.fromarray(arr)


class FakeEmbedder:
    """Deterministic stand-in for CLIP: hashes images/texts into unit vectors."""

    def __init__(self, dim: int = 16):
        self.dim = dim

    def _vec(self, seed: int) -> torch.Tensor:
        g = torch.Generator().manual_seed(seed)
        v = torch.randn(self.dim, generator=g)
        return v / v.norm()

    def images(self, images):
        return torch.stack([self._vec(hash(im.tobytes()) % (2**31)) for im in images])

    def texts(self, texts):
        return torch.stack([self._vec(abs(hash(t)) % (2**31)) for t in texts])


@pytest.fixture
def fake_embedder():
    return FakeEmbedder()
