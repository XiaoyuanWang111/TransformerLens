"""The reviewer's two observations, on whatever source is checked out. repro.py beit|glm [--expect-fixed]"""
import importlib.util
import sys

import torch

which, fixed = sys.argv[1], "--expect-fixed" in sys.argv


def load(path):
    spec = importlib.util.spec_from_file_location("t", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bad = 0
if which == "beit":
    from transformers import BeitConfig, BeitForImageClassification

    t = load("tests/integration/model_bridge/test_beit_tiny.py")
    config = BeitConfig(hidden_size=32, num_hidden_layers=2, num_attention_heads=4, intermediate_size=48, image_size=32,
                        patch_size=8, num_labels=3, layer_scale_init_value=0.1, use_relative_position_bias=True)
    torch.manual_seed(0)
    model = BeitForImageClassification(config).eval()
    model.config._attn_implementation = "eager"
    bridge = t._bridge(model)
    for batch in (1, 2, 3, 4):
        pixels = torch.randn(batch, 3, 32, 32, generator=torch.Generator().manual_seed(2))
        with torch.no_grad():
            cache = bridge.run_with_cache(pixels)[1]
        pooled = cache.accumulated_resid()[:, :, 1:].mean(2)
        expected = (pooled - pooled.mean(-1, keepdim=True)) / cache["ln_final.hook_scale"]
        try:
            result = f"max error {(cache.apply_ln_to_stack(pooled) - expected).abs().max().item():.2e}"
            wrong = not torch.allclose(cache.apply_ln_to_stack(pooled), expected, atol=1e-6)
        except RuntimeError as error:
            result, wrong = f"raises: {error}", True
        bad += wrong
        print(f"batch {batch}, {len(pooled)} rows: {result}")
else:
    t = load("tests/integration/model_bridge/test_glm_moe_dsa_adapter.py")
    bridge = t.tiny_glm_moe_dsa_bridge()[0]
    with torch.no_grad():
        _, cache = bridge.run_with_cache(torch.arange(1, 9)[None])
    for layer in range(3):
        scores = cache[f"blocks.{layer}.attn.hook_attn_scores"]
        low = torch.finfo(scores.dtype).min
        infinite, minimum = torch.isneginf(scores).sum().item(), (scores == low).sum().item()
        bad += infinite > 0
        print(f"layer {layer}: {infinite + minimum} masked scores, {infinite} hold -inf, {minimum} hold finfo.min")
if fixed and bad:
    sys.exit(f"{bad} cases are still wrong")
