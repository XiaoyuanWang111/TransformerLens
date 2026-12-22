"""Thread 1 evidence for one checkpoint: the float64 sublayer-write and end-to-end logit maxima.

Usage: python ci_scripts/measure64.py <checkpoint>

Checks that boot_transformers honours float64 end to end, prints each layer's largest
difference between the float64 bridge's hook_attn_out / hook_mlp_out and the layer-scaled
outputs computed from the unfolded float32 HF weights upcast to float64 (the slow test's
comparison, bound 1e-9), and the largest logit differences: float64 bridge against a float64
copy of the HF model, and float32 bridge against the float32 HF model (the slow test's ATOL 1e-4).
"""

import copy
import sys

import torch
import torch.nn.functional as F
from transformers import BeitForImageClassification

import transformer_lens
from transformer_lens.model_bridge.bridge import TransformerBridge

WRITE_BOUND = 1e-9
LOGIT_ATOL = 1e-4


def main(checkpoint):
    print("transformer_lens:", transformer_lens.__file__)
    print("checkpoint:", checkpoint)
    hf_model = BeitForImageClassification.from_pretrained(
        checkpoint, attn_implementation="eager", dtype=torch.float32
    ).eval()
    bridge64 = TransformerBridge.boot_transformers(checkpoint, device="cpu", dtype=torch.float64)
    print("bridge64 parameter dtypes:", sorted({str(p.dtype) for p in bridge64.parameters()}))
    layer0 = bridge64.original_model.beit.layers[0]
    print(
        "folded lambda_1 dtype:",
        layer0.lambda_1.dtype,
        "all ones:",
        bool((layer0.lambda_1 == 1).all()),
    )
    hf_layer0 = hf_model.beit.layers[0]
    fold64 = hf_layer0.attention.o_proj.weight.double() * hf_layer0.lambda_1.double()[:, None]
    w = layer0.attention.o_proj.weight
    print(
        "o_proj weight dtype:", w.dtype, "equals the float64 product:", bool(torch.equal(w, fold64))
    )

    pixel_values = torch.randn(2, 3, 224, 224, generator=torch.Generator().manual_seed(0))
    hooks = ("attn.hook_z", "hook_attn_out", "mlp.out.hook_in", "hook_mlp_out")
    worst_attn = worst_mlp = largest = 0.0
    with torch.no_grad():
        logits64, cache = bridge64.run_with_cache(
            pixel_values.double(), names_filter=lambda name: name.endswith(hooks)
        )
        print("cache hook_attn_out dtype:", cache["blocks.0.hook_attn_out"].dtype)
        for i, layer in enumerate(hf_model.beit.layers):
            o_proj, fc2 = layer.attention.o_proj, layer.mlp.fc2
            z = cache[f"blocks.{i}.attn.hook_z"].flatten(-2)
            attn = layer.lambda_1.double() * F.linear(
                z, o_proj.weight.double(), o_proj.bias.double()
            )
            mlp_in = cache[f"blocks.{i}.mlp.out.hook_in"]
            mlp = layer.lambda_2.double() * F.linear(mlp_in, fc2.weight.double(), fc2.bias.double())
            d_attn = (cache[f"blocks.{i}.hook_attn_out"] - attn).abs().max().item()
            d_mlp = (cache[f"blocks.{i}.hook_mlp_out"] - mlp).abs().max().item()
            largest = max(largest, attn.abs().max().item(), mlp.abs().max().item())
            worst_attn, worst_mlp = max(worst_attn, d_attn), max(worst_mlp, d_mlp)
            print(f"layer {i:2d}: hook_attn_out {d_attn:.3e}  hook_mlp_out {d_mlp:.3e}")
        del cache
        hf64 = copy.deepcopy(hf_model).double()
        expected64 = hf64(pixel_values=pixel_values.double()).logits
        logit64 = (logits64 - expected64).abs().max().item()
        del hf64, bridge64
        bridge32 = TransformerBridge.boot_transformers(
            checkpoint, device="cpu", dtype=torch.float32
        )
        expected32 = hf_model(pixel_values=pixel_values).logits
        logit32 = (bridge32(pixel_values) - expected32).abs().max().item()
        top = expected32.abs().max().item()
    worst = max(worst_attn, worst_mlp)
    print(f"{checkpoint}: float64 write maxima: hook_attn_out {worst_attn:.3e}, ")
    print(f"  hook_mlp_out {worst_mlp:.3e}; largest |write| {largest:.4g}")
    print(f"  bound {WRITE_BOUND:.0e}: {'within' if worst <= WRITE_BOUND else 'EXCEEDED'}")
    print(f"{checkpoint}: logits, float64 bridge vs float64 HF: {logit64:.3e}")
    print(
        f"{checkpoint}: logits, float32 bridge vs float32 HF: {logit32:.3e} (|logit| <= {top:.4g})"
    )
    print(f"  ATOL {LOGIT_ATOL:.0e}: {'within' if logit32 <= LOGIT_ATOL else 'EXCEEDED'}")
    return 0 if worst <= WRITE_BOUND and logit32 <= LOGIT_ATOL else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
