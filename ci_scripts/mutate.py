"""Seed one defect at a time into the two review fixes; each should fail a test. mutate.py beit|glm"""
import pathlib
import subprocess
import sys

CACHE = "transformer_lens/ActivationCache.py"
GLM = "transformer_lens/model_bridge/generalized_components/glm_moe_dsa_attention.py"
BEIT_TEST = "tests/integration/model_bridge/test_beit_tiny.py"
GLM_TEST = "tests/integration/model_bridge/test_glm_moe_dsa_adapter.py"
OUTSIDE = "attn_scores_mask = attn_scores_mask.masked_fill(outside, masked)"
MUTANTS = {
    "beit": (CACHE, BEIT_TEST, [
        ("always add an axis", "            if has_pos_dim:\n", "            if True:\n"),
        ("never add an axis", "            if has_pos_dim:\n", "            if False:\n"),
        ("read the axis from pos_slice", "has_pos_dim = residual_stack.ndim == (4 if has_batch_dim else 3)", 'has_pos_dim = pos_slice.mode != "int"'),
        ("wrong rank", "has_pos_dim = residual_stack.ndim == (4 if has_batch_dim else 3)", "has_pos_dim = residual_stack.ndim == 3"),
        ("neurons always have positions", 'has_pos_dim=pos_slice.mode != "int"', "has_pos_dim=True"),
        ("neurons never have positions", 'has_pos_dim=pos_slice.mode != "int"', "has_pos_dim=False"),
    ]),
    "glm": (GLM, GLM_TEST, [
        ("-inf outside (c756839)", OUTSIDE, OUTSIDE.replace("masked)", 'float("-inf"))')),
        ("outside left open", OUTSIDE, "pass"),
        ("emptied query spreads", 'attn_scores_mask.masked_fill(outside & emptied, float("-inf"))', "attn_scores_mask"),
        ("-inf in padding rows", "outside & emptied, ", "~selectable & emptied, "),
        ("any key empties", "(attn_scores_mask == masked).all(dim=-1", "(attn_scores_mask == masked).any(dim=-1"),
        ("no compat sentinel", "            attn_scores_mask = self._normalize_compatibility_mask_sentinel(attn_scores_mask)\n", ""),
    ]),
}
path, test, mutants = MUTANTS[sys.argv[1]]
source, survived = pathlib.Path(path).read_text(encoding="utf-8"), []
if "--check" in sys.argv:
    sys.exit(print([(name, source.count(old)) for name, old, _ in mutants]))
for name, old, new in mutants:
    assert source.count(old) == 1, (name, source.count(old))
    pathlib.Path(path).write_text(source.replace(old, new), encoding="utf-8")
    try:
        run = subprocess.run([sys.executable, "-m", "pytest", "-o", "addopts=", "-q", "--tb=no", "-rf", test], capture_output=True, text=True)
    finally:
        pathlib.Path(path).write_text(source, encoding="utf-8")
    failed = [line.split("::", 1)[1].split(" - ")[0] for line in run.stdout.splitlines() if line.startswith("FAILED")]
    if not failed:
        survived.append(name)
    print(f"{name}: {len(failed)} failed" + (f", e.g. {failed[0]}" if failed else "  SURVIVED\n" + run.stdout[-600:]), flush=True)
sys.exit(f"SURVIVED: {survived}" if survived else 0)
