"""Thread 2 evidence: apply_ln decompositions on a mean-pooled tiny BEiT, per batch and pos_slice.

Run once with d9a885ba's transformer_lens/ActivationCache.py and once with the branch's. Each
row prints "raises ..." or the largest error against the per-image division, and at batch 2 or
more which image's scale image 0 was divided by. With --expect-fixed the script exits 1 unless
every final-norm row and every block-norm row matches.
"""

import argparse
import copy
import sys

import torch
from transformers import BeitConfig, BeitForImageClassification

import transformer_lens
from transformer_lens.model_bridge.sources import build_bridge_from_module

POS_SLICES = {"None": None, "slice(1, None)": slice(1, None), "[0, 2]": [0, 2], "-1": -1}
TOL = 1e-5


def tiny_bridge():
    config = BeitConfig(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=48,
        image_size=32,
        patch_size=8,
        num_labels=3,
        layer_scale_init_value=0.1,
        use_relative_position_bias=True,
    )
    torch.manual_seed(0)
    reference = BeitForImageClassification(config).eval()
    reference.config._attn_implementation = "eager"
    with torch.no_grad():
        for name, param in reference.named_parameters():
            if name.endswith(("lambda_1", "lambda_2", "bias", "bias_table", "position_embeddings")):
                param.uniform_(-0.5, 0.5)
    bridge = build_bridge_from_module(
        copy.deepcopy(reference),
        "BeitForImageClassification",
        hf_config=copy.deepcopy(reference.config),
        tokenizer=None,
        dtype=torch.float32,
        device="cpu",
    )
    return reference, bridge


def final_norm_rows(bridge, failures):
    for batch in (1, 2, 3):
        pixel_values = torch.randn(batch, 3, 32, 32, generator=torch.Generator().manual_seed(2))
        with torch.no_grad():
            _, cache = bridge.run_with_cache(pixel_values)
        scale = cache["ln_final.hook_scale"]  # [batch, 1]: one scale per image
        for label, pos_slice in POS_SLICES.items():
            row = f"final norm, batch {batch}, pos_slice {label}"
            raw = cache.decompose_resid(pos_slice=pos_slice)
            centred = raw - raw.mean(-1, keepdim=True)
            want = centred / (scale if pos_slice == -1 else scale[:, None])
            try:
                got = cache.decompose_resid(apply_ln=True, pos_slice=pos_slice)
            except Exception as error:  # noqa: BLE001 - recorded, not hidden
                print(f"{row}: raises {type(error).__name__}: {str(error).splitlines()[0][:110]}")
                failures.append(row)
                continue
            if got.shape != want.shape:
                print(f"{row}: shape {tuple(got.shape)}, expected {tuple(want.shape)}")
                failures.append(row)
                continue
            err = (got - want).abs().max().item()
            note = ""
            if batch >= 2:
                per_image = [
                    (got[:, 0] - centred[:, 0] / s).abs().max().item() for s in scale[:, 0]
                ]
                best = min(range(batch), key=lambda j: per_image[j])
                note = f"; image 0 was divided by image {best}'s scale"
            print(f"{row}: shape {tuple(got.shape)}, max error {err:.3e}{note}")
            if err > TOL:
                failures.append(row)


def block_norm_rows(reference, bridge, failures):
    """A block norm keeps its position axis: each position divided by its own scale."""
    layer = 1
    block = reference.beit.layers[layer]
    for batch in (1, 2):
        pixel_values = torch.randn(batch, 3, 32, 32, generator=torch.Generator().manual_seed(2))
        with torch.no_grad():
            _, cache = bridge.run_with_cache(pixel_values)
        for mlp_input in (False, True):
            norm = block.layernorm_after if mlp_input else block.layernorm_before
            resid = cache[f"blocks.{layer}.hook_resid_{'mid' if mlp_input else 'pre'}"]
            for label, pos_slice in POS_SLICES.items():
                row = f"block {layer} {'ln2' if mlp_input else 'ln1'}, batch {batch}, pos_slice {label}"
                x = resid[:, slice(None) if pos_slice is None else pos_slice]
                scale = (x.var(-1, unbiased=False, keepdim=True) + norm.eps).sqrt()
                kwargs = dict(layer=layer, mlp_input=mlp_input, pos_slice=pos_slice)
                stack = cache.decompose_resid(**kwargs)
                try:
                    got = cache.decompose_resid(apply_ln=True, **kwargs)
                except Exception as error:  # noqa: BLE001 - recorded, not hidden
                    print(f"{row}: raises {type(error).__name__}")
                    failures.append(row)
                    continue
                want = (stack - stack.mean(-1, keepdim=True)) / scale
                err = (got - want).abs().max().item() if got.shape == want.shape else float("inf")
                print(f"{row}: shape {tuple(got.shape)}, max error {err:.3e}")
                if err > TOL:
                    failures.append(row)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--expect-fixed", action="store_true")
    args = parser.parse_args()
    print("transformer_lens:", transformer_lens.__file__)
    reference, bridge = tiny_bridge()
    failures: list = []
    final_norm_rows(bridge, failures)
    block_norm_rows(reference, bridge, failures)

    # Side observation: run_with_cache(pos_slice=...) slices dim 1 of every hook, which on the
    # pooled hooks is d_model (ln_final in/out), the size-1 scale axis or the label axis.
    pixel_values = torch.randn(2, 3, 32, 32, generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        _, sliced = bridge.run_with_cache(pixel_values, pos_slice=slice(1, None))
    for name in ("blocks.1.hook_resid_post", "ln_final.hook_in", "ln_final.hook_scale"):
        print(f"run_with_cache(pos_slice=slice(1, None)): {name} {tuple(sliced[name].shape)}")

    print(f"rows off the per-image division or raising: {len(failures)}")
    if args.expect_fixed and failures:
        print("FAILED:", *failures, sep="\n  ")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
