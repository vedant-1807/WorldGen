import torch

from worldgen.config import LoRAConfig
from worldgen.lora import add_lora, count_parameters, load_lora_into_unet, lora_state_dict


def test_lora_freezes_base_and_cuts_trainable_params(tiny_unet):
    before = count_parameters(tiny_unet)
    assert before.trainable == before.total
    add_lora(tiny_unet, LoRAConfig(rank=4, alpha=8))
    after = count_parameters(tiny_unet)
    assert after.trainable > 0
    assert after.trainable_fraction < 0.1
    assert after.reduction_vs_full_finetune > 0.9
    names = {n for n, p in tiny_unet.named_parameters() if p.requires_grad}
    assert names and all("lora_" in n for n in names)
    assert all(p.dtype == torch.float32 for n, p in tiny_unet.named_parameters() if p.requires_grad)


def test_lora_forward_and_state_dict_round_trip(tiny_unet):
    add_lora(tiny_unet, LoRAConfig(rank=4))
    sd = lora_state_dict(tiny_unet)
    assert sd and all(k.startswith("unet.") or "lora" in k for k in sd)
    x = torch.randn(1, 4, 16, 16)
    t = torch.tensor([10])
    ctx = torch.randn(1, 4, 32)
    out = tiny_unet(x, t, encoder_hidden_states=ctx).sample
    assert out.shape == x.shape and torch.isfinite(out).all()
    # perturb, reload, and check the weights are restored
    from peft.utils import get_peft_model_state_dict

    original = {k: v.clone() for k, v in get_peft_model_state_dict(tiny_unet).items()}
    with torch.no_grad():
        for n, p in tiny_unet.named_parameters():
            if p.requires_grad:
                p.add_(1.0)
    load_lora_into_unet(tiny_unet, original)
    restored = get_peft_model_state_dict(tiny_unet)
    assert all(torch.equal(restored[k], original[k]) for k in original)


def test_attention_ff_preset_targets_more_modules():
    assert len(LoRAConfig(preset="attention+ff").target_modules) > len(LoRAConfig().target_modules)
