import torch

from worldgen.config import LoRAConfig, TrainConfig
from worldgen.data import make_synthetic_dataset
from worldgen.lora import add_lora
from worldgen.train import Components, lr_at, min_snr_weights, train_lora, train_step


def test_min_snr_weights_bounded(noise_scheduler):
    t = torch.tensor([0, 500, 999])
    w = min_snr_weights(noise_scheduler, t, gamma=5.0)
    assert w.shape == (3,) and (w > 0).all() and (w <= 1.0 + 1e-6).all()
    assert w[0] < w[-1]  # low-noise timesteps are down-weighted


def test_lr_schedule_warmup_then_cosine():
    cfg = TrainConfig(max_steps=100, lr_warmup_steps=10, learning_rate=1e-3)
    assert lr_at(0, cfg) < lr_at(9, cfg) <= 1e-3
    assert lr_at(10, cfg) > lr_at(60, cfg) > lr_at(99, cfg) >= 0.0


def test_train_step_only_updates_lora(tiny_unet, tiny_vae, noise_scheduler):
    add_lora(tiny_unet, LoRAConfig(rank=4))
    pixels = torch.rand(2, 3, 16, 16) * 2 - 1
    hidden = torch.randn(2, 4, 32)
    loss = train_step(tiny_unet, tiny_vae, noise_scheduler, pixels, hidden, snr_gamma=5.0, generator=torch.Generator().manual_seed(0))
    assert torch.isfinite(loss) and loss.item() > 0
    loss.backward()
    grads = [(n, p.grad) for n, p in tiny_unet.named_parameters() if p.grad is not None]
    assert grads and all("lora_" in n for n, _ in grads)
    assert all(p.grad is None for n, p in tiny_vae.named_parameters())


def test_train_lora_end_to_end_saves_adapter(tmp_path, tiny_unet, tiny_vae, noise_scheduler):
    make_synthetic_dataset(tmp_path / "data", per_category=1, size=16)
    cfg = TrainConfig(
        data_dir=str(tmp_path / "data"), output_dir=str(tmp_path / "lora"), resolution=16, batch_size=2,
        gradient_accumulation=1, max_steps=4, lr_warmup_steps=1, log_every=2, save_every=2, gradient_checkpointing=False,
        lora=LoRAConfig(rank=4),
    )
    hidden = torch.randn(2, 4, 32)
    result = train_lora(cfg, components=Components(tiny_unet, tiny_vae, None, None, noise_scheduler), device=torch.device("cpu"),
                        log_mlflow=False, precomputed_hidden_states=hidden)
    assert result["summary"]["steps"] == 4
    assert (tmp_path / "lora" / "pytorch_lora_weights.safetensors").exists()
    assert (tmp_path / "lora" / "step-2" / "pytorch_lora_weights.safetensors").exists()
    assert len(result["history"]) == 2 and all(torch.isfinite(torch.tensor(h["loss"])) for h in result["history"])
    assert result["summary"]["reduction_vs_full_finetune"] > 0.9
