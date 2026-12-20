# Vendored verbatim from andrevp/Qwen3.8-27B-EXL3-3.5bpw-heretic (Apache-2.0),
# the runtime half of that repo's Heretic sidecar build. See the exl3 stage
# in the Dockerfile, which patches TabbyAPI to call apply() when a model
# directory carries abliteration.safetensors.
"""
Runtime abliteration for stock exllamav3 (no rebuild needed).

The quantized EXL3 weights are left untouched. Each ablated sublayer output y (attention /
linear-attention output projection, or MLP down projection) is modified exactly, in place:

    y <- y * s - b * <y, a>

which equals the output of Heretic's (norm-preserving) abliterated projection. Vectors are read
from abliteration.safetensors in the model directory.

Usage:
    from exllamav3 import Config, Model
    import exl3_ablation
    config = Config.from_directory(model_dir)
    model = Model.from_config(config)
    model.load()
    exl3_ablation.apply(model, model_dir)      # after loading
    exl3_ablation.remove(model)                # back to the original model, bit-identical
"""
import os
import torch
from safetensors.torch import load_file

SIDECAR = "abliteration.safetensors"


def _ablate(y: torch.Tensor, a, b, s) -> torch.Tensor:
    yf = y if y.dtype == torch.float else y.float()
    t = (yf * a).sum(-1, keepdim = True)   # elementwise reduce: deterministic, unlike BLAS gemv on some backends
    if s is not None:
        yf.mul_(s)
    yf.sub_(t * b)
    if yf is not y:
        y.copy_(yf)
    return y


def _wrap(module, vecs):
    orig = module.forward
    def forward(x, params, *args, **kwargs):
        y = orig(x, params, *args, **kwargs)
        # Prefill of the last layers may return the unchanged input; only ablate real outputs
        return _ablate(y, *vecs) if y is not x else y
    module._abl_orig_forward = orig
    module.forward = forward


def apply(model, model_dir: str):
    from exllamav3.modules.transformer import TransformerBlock
    tensors = load_file(os.path.join(model_dir, SIDECAR))
    n = 0
    for block in model.modules:
        if not isinstance(block, TransformerBlock):
            continue
        for sub, module in (("abl_attn", block.attn), ("abl_mlp", block.mlp)):
            a = tensors.get(f"{block.key}.{sub}.a")
            if a is None or module is None:
                continue
            dev = block.device
            f = lambda k: None if k not in tensors else tensors[k].to(dev, torch.float).contiguous()
            _wrap(module, (f(f"{block.key}.{sub}.a"), f(f"{block.key}.{sub}.b"), f(f"{block.key}.{sub}.s")))
            n += 1
    return n


def remove(model):
    for m in model.modules:
        for sub in (getattr(m, "attn", None), getattr(m, "mlp", None)):
            if sub is not None and hasattr(sub, "_abl_orig_forward"):
                sub.forward = sub._abl_orig_forward
                del sub._abl_orig_forward
