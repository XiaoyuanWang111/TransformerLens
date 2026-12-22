"""State dict evidence for the relative position bias tables (thread 3 and the session's question).

For each tiny BEiT variant, builds the bridge with the branch's mapping ("new") and with the
bias components left out, as at d9a885ba ("old"), and prints:

- the state_dict() keys only one mapping has, and every bias-table key either one has;
- whether, after a round trip and process_weights() (fold_ln only), both mappings give the
  same keys and bit-identical logits (the first builder's comparison);
- whether load_state_dict(state_dict()) passes strict and leaves the tables, the CLS token
  and the logits bit-identical;
- whether loading one bridge's state_dict() into a second bridge, whose tables and CLS token
  were zeroed, carries them over (they are expected not to be: state_dict() keeps only the
  weight/bias leaves of mapped components, as for ViT's embeddings below);
- whether enable_compatibility_mode() (default processing) leaves the tables bit-identical.

Then the same carry-over check for a tiny ViT classifier's CLS token, to show the behaviour
is the bridge's, not BEiT's. Exits 1 if any expectation printed as
"UNEXPECTED" fails.
"""

import copy
import sys

import torch
from transformers import (
    BeitConfig,
    BeitForImageClassification,
    ViTConfig,
    ViTForImageClassification,
)

import transformer_lens
from transformer_lens.model_bridge.sources import build_bridge_from_module
from transformer_lens.model_bridge.supported_architectures.beit import (
    BeitArchitectureAdapter,
)

VARIANTS = {
    "relative_bias": dict(use_relative_position_bias=True),
    "shared_relative_bias": dict(use_shared_relative_position_bias=True),
    "absolute_positions": dict(use_absolute_position_embeddings=True),
    "cls_pooling": dict(use_relative_position_bias=True, use_mean_pooling=False),
}
NEW_BUILD = BeitArchitectureAdapter._build_beit_mapping
unexpected: list = []


def old_build(self, mean_pooling, layer_bias=False, shared_bias=False):
    return NEW_BUILD(self, mean_pooling)


def expect(label, ok):
    print(f"  {label}: {ok}" + ("" if ok else "  UNEXPECTED"))
    if not ok:
        unexpected.append(label)


def beit_reference(overrides):
    config = BeitConfig(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=48,
        image_size=32,
        patch_size=8,
        num_labels=3,
        layer_scale_init_value=0.1,
        **overrides,
    )
    torch.manual_seed(0)
    reference = BeitForImageClassification(config).eval()
    reference.config._attn_implementation = "eager"
    with torch.no_grad():
        for name, param in reference.named_parameters():
            if name.endswith(("lambda_1", "lambda_2", "bias", "bias_table", "position_embeddings")):
                param.uniform_(-0.5, 0.5)
    return reference


def build(reference, architecture, old=False):
    BeitArchitectureAdapter._build_beit_mapping = old_build if old else NEW_BUILD
    try:
        return build_bridge_from_module(
            copy.deepcopy(reference),
            architecture,
            hf_config=copy.deepcopy(reference.config),
            tokenizer=None,
            dtype=torch.float32,
            device="cpu",
        )
    finally:
        BeitArchitectureAdapter._build_beit_mapping = NEW_BUILD


def tables(model):
    """Every relative position bias table, by its path in the HF model, as a copy."""
    return {
        name.replace("._original_component", ""): param.detach().clone()
        for name, param in model.named_parameters(remove_duplicate=False)
        if name.endswith("relative_position_bias_table")
    }


def same(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def check_beit(variant, overrides, pixel_values):
    print(f"[{variant}]")
    reference = beit_reference(overrides)
    keys, processed = {}, {}
    for label, old in (("old", True), ("new", False)):
        bridge = build(reference, "BeitForImageClassification", old=old)
        state = bridge.state_dict()
        keys[label] = set(state)
        bridge.load_state_dict(state)
        bridge.process_weights(
            center_writing_weights=False, fold_value_biases=False, center_unembed=False
        )
        with torch.no_grad():
            processed[label] = (set(bridge.state_dict()), bridge(pixel_values))
    print(f"  state_dict keys: old {len(keys['old'])}, new {len(keys['new'])}")
    print(f"  only old: {sorted(keys['old'] - keys['new'])}")
    print(f"  only new: {sorted(keys['new'] - keys['old'])}")
    for label in ("old", "new"):
        print(f"  bias-table keys ({label}): {sorted(k for k in keys[label] if 'bias_table' in k)}")
    expect(
        "no bias-table key in the new state_dict()", not any("bias_table" in k for k in keys["new"])
    )
    print(f"  processed keys equal: {processed['old'][0] == processed['new'][0]}")
    expect(
        "logits after process_weights() equal, old and new mapping",
        torch.equal(processed["old"][1], processed["new"][1]),
    )

    bridge = build(reference, "BeitForImageClassification")
    model = bridge.original_model
    before = tables(model)
    print(f"  tables in the model: {sorted(before)}")
    cls_before = model.beit.embeddings.cls_token.detach().clone()
    with torch.no_grad():
        logits_before = bridge(pixel_values)
    result = bridge.load_state_dict(bridge.state_dict(), strict=True)
    print(f"  round trip: missing {result.missing_keys}, unexpected {result.unexpected_keys}")
    with torch.no_grad():
        logits_after = bridge(pixel_values)
    expect("round trip keeps the tables bit-identical", same(before, tables(model)))
    expect(
        "round trip keeps the CLS token bit-identical",
        torch.equal(cls_before, model.beit.embeddings.cls_token),
    )
    expect("round trip keeps the logits bit-identical", torch.equal(logits_before, logits_after))

    zeroed = copy.deepcopy(reference)
    with torch.no_grad():
        for name, param in zeroed.named_parameters():
            if name.endswith(("relative_position_bias_table", "cls_token")):
                param.zero_()
    target = build(zeroed, "BeitForImageClassification")
    result = target.load_state_dict(bridge.state_dict(), strict=True)
    print(f"  transfer: missing {result.missing_keys}, unexpected {result.unexpected_keys}")
    carried = tables(target.original_model)
    if before:
        print(f"  transfer carries the tables: {same(before, carried)}")
        expect(
            "transfer leaves the target's (zeroed) tables",
            all(not t.any() for t in carried.values()),
        )
    cls_carried = torch.equal(target.original_model.beit.embeddings.cls_token, cls_before)
    print(f"  transfer carries the CLS token: {cls_carried}")
    expect("transfer leaves the target's (zeroed) CLS token", not cls_carried)

    compat = build(reference, "BeitForImageClassification")
    compat.enable_compatibility_mode(disable_warnings=True)
    expect(
        "enable_compatibility_mode() keeps the tables bit-identical",
        same(before, tables(compat.original_model)),
    )


def check_vit(pixel_values):
    print("[vit_classifier]")
    config = ViTConfig(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=48,
        image_size=32,
        patch_size=8,
        num_labels=3,
        attn_implementation="eager",
    )
    torch.manual_seed(0)
    reference = ViTForImageClassification(config).eval()
    with torch.no_grad():
        reference.vit.embeddings.cls_token.uniform_(-0.5, 0.5)
    keys = set(build(reference, "ViTForImageClassification").state_dict())
    embedding_keys = sorted(k for k in keys if "embed" in k)
    print(f"  state_dict keys with 'embed': {embedding_keys}")
    expect("no cls_token key in ViT's state_dict()", not any("cls_token" in k for k in keys))
    zeroed = copy.deepcopy(reference)
    with torch.no_grad():
        zeroed.vit.embeddings.cls_token.zero_()
    source = build(reference, "ViTForImageClassification")
    target = build(zeroed, "ViTForImageClassification")
    target.load_state_dict(source.state_dict(), strict=True)
    carried = torch.equal(
        target.original_model.vit.embeddings.cls_token,
        source.original_model.vit.embeddings.cls_token,
    )
    print(f"  transfer carries the CLS token: {carried}")
    expect("ViT transfer leaves the target's (zeroed) CLS token", not carried)


def main():
    print("transformer_lens:", transformer_lens.__file__)
    pixel_values = torch.randn(2, 3, 32, 32, generator=torch.Generator().manual_seed(1))
    for variant, overrides in VARIANTS.items():
        check_beit(variant, overrides, pixel_values)
    check_vit(pixel_values)
    print(f"unexpected: {unexpected}")
    return 1 if unexpected else 0


if __name__ == "__main__":
    sys.exit(main())
