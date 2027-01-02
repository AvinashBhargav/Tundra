# SPDX-License-Identifier: MIT
"""Collect Qwen4 expert statistics for tundra_quantize_frost.py.

Use one visible GPU and a Transformers build with qwen4_moe. Input is a
JSON list of equally long token sequences, or records with prompt_ids and
continuation_ids (the final continuation token is a label). Select a clean
corpus disjoint from evaluation, for example 128 sequences of 384 tokens.
For FROST4, --margin adds an unquantized pass for the top-two logit gaps
and weights each observation by the gap sensitivity and router probability.
By default the down fit uses FP32 SwiGLU on the decode K32 activation
path with reference weights. To use actual quantized gate/up projections,
pass --gu-activations DIR containing gu{layer}-{batch}.pt (zero-based,
16 sequences per batch). Each file is a dict with router ids [tokens, topk]
and FP32 gu [tokens, topk, 1024] in the same order, gate then up, before
folding the per-channel scale into up. The reference forward stays unchanged.
The FP8 ngram table is cached in host memory. Budget 165 GiB of system RAM.
"""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
import types
import torch as t
import torch.nn.functional as F

hf = None
MODEL_IS_AGNES = False


def _load_model_module(model_dir: Path, raw_cfg: dict):
    global hf, MODEL_IS_AGNES
    model_type = str(raw_cfg.get("model_type") or "")
    text_type = str(raw_cfg.get("text_config", {}).get("model_type") or "")
    if model_type == "agnes_moe" or text_type == "agnes_moe_text":
        MODEL_IS_AGNES = True
        root = model_dir.resolve()
        pkg_name = "_agnes_hf_pkg"
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(root)]
        pkg.__package__ = pkg_name
        sys.modules[pkg_name] = pkg
        for mod_name in ("configuration_agnes_moe", "modeling_agnes_moe"):
            py_path = root / f"{mod_name}.py"
            full_name = f"{pkg_name}.{mod_name}"
            spec = importlib.util.spec_from_file_location(full_name, py_path)
            if spec is None or spec.loader is None:
                raise ImportError(f"Cannot load {py_path}")
            mod = importlib.util.module_from_spec(spec)
            mod.__package__ = pkg_name
            sys.modules[full_name] = mod
            spec.loader.exec_module(mod)
        hf = sys.modules[f"{pkg_name}.modeling_agnes_moe"]
        return
    MODEL_IS_AGNES = False
    from transformers.models.qwen4_moe import modeling_qwen4_moe as mod
    hf = mod


def seq(r):
    return r if isinstance(r, list) else r["prompt_ids"] + r["continuation_ids"][:-1]


def get(k):
    return files[idx[k]].get_tensor(k)


def load(k):
    return get(prefix + k)


def clock(*x):
    print(time.strftime("%T"), *x, flush=True)


class Table(t.nn.Module):
    def __init__(self):
        super().__init__()
        p = "layers.1.ple.ple_embedding.ngram_embedding."
        n_shards = int(getattr(cfg, "split_ngram_parts", 128) or 128)
        self.has_scale = (prefix + p + "weight_scale") in idx
        self.weight = t.empty(0)
        if self.has_scale:
            self.scale = load(p + "weight_scale").item()
            self.data = t.cat(
                [load(p + f"shard_{i}.weight").view(t.uint8) for i in range(n_shards)]
            )
        else:
            self.scale = 1.0
            self.data = t.cat(
                [load(p + f"shard_{i}.weight") for i in range(n_shards)]
            )
        self.pre = {}

    def forward(self, x):
        a = x.cpu().contiguous()
        key = a.numpy().tobytes()
        if key not in self.pre:
            if self.has_scale:
                self.pre[key] = (
                    self.data[a].cuda().view(t.float8_e4m3fn).float() * self.scale
                ).bfloat16()
            else:
                self.pre[key] = self.data[a].cuda().bfloat16()
        return self.pre[key]


def collect(l):
    p = f"layers.{l}."
    d = {
        k[len(prefix + p) :]: get(k)
        for k in idx
        if k.startswith(prefix + p)
        and ".experts." not in k
        and "ngram_embedding." not in k
    }
    if (prefix + p + "mlp.experts.gate_up_proj") in idx:
        d["mlp.experts.gate_up_proj"] = load(p + "mlp.experts.gate_up_proj")
        d["mlp.experts.down_proj"] = load(p + "mlp.experts.down_proj")
        return d
    for proj, n, k in [("gate", 512, 2048), ("up", 512, 2048), ("down", 2048, 512)]:
        key = p + "mlp.experts."
        for suf in ["weight", "weight_scale_inv"]:
            vs = [load(key + f"{i}.{proj}_proj.{suf}") for i in range(256)]
            d[proj + suf] = t.stack(
                [v.view(t.uint8) if suf == "weight" else v for v in vs]
            )
    return d


def dequant(cpu):
    d = {k: x.cuda() for k, x in cpu.items() if "." in k}
    if "mlp.experts.gate_up_proj" in d and "mlp.experts.down_proj" in d:
        d["mlp.experts.gate_up_proj"] = d["mlp.experts.gate_up_proj"].bfloat16()
        d["mlp.experts.down_proj"] = d["mlp.experts.down_proj"].bfloat16()
        return d

    def proj(s):
        x = cpu[s + "weight"].cuda().view(t.float8_e4m3fn)
        scale = cpu[s + "weight_scale_inv"].cuda()
        n, k = x.shape[1:]
        y = x.view(-1, n // 128, 128, k // 128, 128).float()
        return y.mul_(scale[:, :, None, :, None]).view_as(x).bfloat16()

    d["mlp.experts.gate_up_proj"] = t.cat([proj("gate"), proj("up")], 1)
    d["mlp.experts.down_proj"] = proj("down")
    return d


def layer(l, d):
    with t.device("meta"):
        cls = hf.AgnesMoeTextDecoderLayer if MODEL_IS_AGNES else hf.Qwen4MoeTextDecoderLayer
        m = cls(cfg, l)
    if l == 1:
        m.ple.ple_embedding.ngram_embedding = table
    m.load_state_dict(d, assign=True, strict=True)
    return m.eval()


def a8(x):
    u = x.float().reshape(-1, 32)
    a = u.abs().amax(1, True) / 127
    return (
        ((u / a.clamp_min(1.0e-30)).round().clamp_(-127, 127) * a.half().float())
        .view_as(x)
        .bfloat16()
    )


def down_q8(x):
    """CUDA swiglu epilogue: one FP32 scale per 64 values, nearest-even INT8."""
    if x.size(-1) % 64:
        raise ValueError("down width must be a multiple of 64")
    v = x.float().reshape(-1, 64)
    peak = v.abs().amax(1, True)
    # A CUDA scalar divisor can be lowered to multiplication by a rounded
    # reciprocal. Keep the FP32 division used by the kernel.
    d = peak / t.full_like(peak, 127.0)
    inv = t.where(d > 0, d.reciprocal(), 0.0)
    codes = (v * inv).round().clamp_(-127, 127).to(t.int8)
    return d, codes


def down_a8(x):
    d, codes = down_q8(x)
    return (codes * d).view_as(x)


def decode_gu_input(x):
    # Q8_1 stores a half scale, uses roundf for codes and accumulates in FP32.
    v = x.float().reshape(-1, 32)
    d = (v.abs().amax(1, True) / 127.0).clamp_max_(65504)
    y = v / t.where(d > 0, d, 1.0)
    mag = y.abs()
    whole = mag.floor()
    q = y.sign() * (whole + (mag - whole >= 0.5)).clamp_max_(127)
    return (q * d.half().float()).view_as(x)


def swiglu(gu):
    gate, up = gu.chunk(2, -1)
    return gate / (1.0 + t.exp(-gate)) * up


def recorded_down(path, ids, order):
    data = t.load(path, weights_only=True, map_location=ids.device)
    gu = data["gu"]
    if (not t.equal(data["ids"], ids) or gu.shape != (*ids.shape, 1024)
            or gu.dtype != t.float32 or not t.isfinite(gu).all()):
        raise ValueError(f"{path}: expected matching router IDs and finite FP32 gate/up pairs")
    return swiglu(gu).transpose(0, 1).reshape(-1, 512)[order]


def routed(self, x, ids, r):
    # Keep expert-major accumulation order, skip dense one-hot mask.
    y = t.zeros_like(x)
    order = ids.T.contiguous().flatten().argsort(stable=True)
    ns = t.bincount(ids.flatten(), minlength=256).tolist()
    ix = order % x.size(0)
    wt = r.T.contiguous().flatten()[order, None]
    gx = x[ix]
    hh = []
    cuda_down = self.buf is not None and self.cuda_down
    actual = recorded_down(self.gu_path, ids, order) if cuda_down and self.gu_path else None
    projected = []
    if cuda_down and actual is None:
        xq = decode_gu_input(x)[ix]
    start = 0
    for i, n in enumerate(ns):
        if not n:
            continue
        s = slice(start, start + n)
        start += n
        g, u = F.linear(gx[s], self.gate_up_proj[i]).chunk(2, -1)
        h = F.silu(g) * u
        if self.buf is not None:
            hh.append(h)
            if cuda_down and actual is None:
                projected.append(swiglu(F.linear(xq[s], self.gate_up_proj[i].float())))
        v = F.linear(h, self.down_proj[i])
        y.index_add_(0, ix[s], v * wt[s])
    if self.buf is not None:
        if projected:
            actual = t.cat(projected)
        self.buf.append((gx, t.cat(hh), ids.T.contiguous().flatten()[order], wt, ix, actual))
    return y


def prepare(batch):
    ids = t.tensor([seq(r) for r in batch], device="cuda")
    x = F.embedding(ids.cpu(), emb).cuda()
    pos = t.arange(x.shape[1], device="cuda").view(1, 1, -1).expand(3, len(batch), -1)
    mask = hf.create_compression_mask(
        config=cfg, inputs_embeds=x, attention_mask=None, cache=None
    )
    return x.repeat(1, 1, 4), dict(
        position_embeddings=rot(x, pos), attention_mask=mask, ple_input_ids=ids
    )


def _tensor_digest(ten: t.Tensor) -> str:
    raw = ten.contiguous().view(t.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def detect_layer_alias(n_layers: int) -> list[int]:
    """Detect verified byte-identical tied layers so shared blocks aggregate stats across all passes."""
    quick: dict[str, list[int]] = {}
    full_cache: dict[int, str] = {}
    canon = list(range(n_layers))

    def layer_keys(l_idx: int) -> list[str]:
        p = f"{prefix}layers.{l_idx}."
        return sorted(
            k for k in idx
            if k.startswith(p) and "ngram_embedding." not in k
        )

    def full_digest(l_idx: int) -> str:
        h = hashlib.sha256()
        p = f"{prefix}layers.{l_idx}."
        for k in layer_keys(l_idx):
            ten = get(k)
            h.update(f"{k[len(p):]}|{ten.dtype}|{tuple(ten.shape)}\n".encode("utf-8"))
            h.update(ten.contiguous().view(t.uint8).numpy().tobytes())
        return h.hexdigest()

    for l_idx in range(n_layers):
        gate_key = f"{prefix}layers.{l_idx}.mlp.gate.weight"
        if gate_key not in idx or l_idx == 1:
            continue
        qd = _tensor_digest(get(gate_key))
        cands = quick.get(qd)
        if cands:
            fd_l = full_digest(l_idx)
            matched = -1
            for c_idx in cands:
                if c_idx not in full_cache:
                    full_cache[c_idx] = full_digest(c_idx)
                if full_cache[c_idx] == fd_l:
                    matched = c_idx
                    break
            if matched >= 0:
                canon[l_idx] = matched
                continue
            full_cache[l_idx] = fd_l
            cands.append(l_idx)
        else:
            quick[qd] = [l_idx]
    return canon


def moments(x, rho, ids, device=None):
    dim = x.size(1)
    dev = x.device if device is None else device
    u = t.zeros((6, 256, dim), dtype=t.float32, device=dev)
    for a, p, q in zip(x.split(32768), rho.split(32768), ids.split(32768)):
        v = a.to(dev, non_blocking=True).float() if a.device != dev else a.float()
        pc = p.to(dev, non_blocking=True) if p.device != dev else p
        qc = q.to(dev, non_blocking=True) if q.device != dev else q
        for j, f in enumerate([v, v.abs(), v.square()]):
            u[j].index_add_(0, qc, f)
            u[j + 3].index_add_(0, qc, pc * f)
    return u


def gram(x, rho, scale, n, quantize, projected=None):
    # Expert order is stable, no padding across expert boundaries.
    H = []
    C = []
    dev = scale.device
    inputs = projected.split(n) if projected is not None else [None] * len(n)
    for v, p, s, q in zip(x.split(n), rho.split(n), scale, inputs):
        # The correction target is the original reference even with noisy GU.
        vc = v.to(dev, non_blocking=True) if v.device != dev else v
        pc = p.to(dev, non_blocking=True) if p.device != dev else p
        qc = None if q is None else (q.to(dev, non_blocking=True) if q.device != dev else q)
        raw = vc.float() / s
        a = quantize(raw if qc is None else qc / s).float()
        D = a.size(1)
        u = (a * pc).view(-1, D // 8, 8).transpose(0, 1).transpose(1, 2)
        H.append(u @ a.view(-1, D // 8, 8).transpose(0, 1))
        C.append(u @ (raw - a).view(-1, D // 8, 8).transpose(0, 1))
    return t.stack(H), t.stack(C)


def summarize(x, ids, p, n, down, margin, down_act_mode="cuda_k64_fp32", projected=None, device=None):
    dev = x.device if device is None else device
    u = moments(x, p, ids, device=dev)
    a = t.tensor(n, device=dev).float()[:, None]
    ids_c = ids.to(dev, non_blocking=True) if ids.device != dev else ids
    p_c = p.to(dev, non_blocking=True) if p.device != dev else p
    sm = t.zeros((256, 2), device=dev).index_add_(0, ids_c, t.cat([p_c, p_c * p_c], 1))
    eff = sm[:, :1] ** 2 / sm[:, 1:].clamp_min(1.0e-20)
    x0 = (u[:3] + 256 * (u[:3].sum(1, True) / len(x))) / (a + 256)
    eb = eff / (eff + 64)
    v = u[3:] / sm[:, :1].clamp_min(1e-18)
    pooled = u[3:].sum(1, True) / p_c.sum()
    weighted = eb * v + (1 - eb) * pooled
    # Two-level shrinkage, including n0=256 for a rare expert.
    w = (weighted * a + 256 * pooled) / (a + 256)
    if down:
        scale = (
            (w[1] / w[1].mean(1, True).clamp_min(1e-8))
            .clamp_min(0.01)
            .pow(0.45)
            .clamp_(0.25, 4)
        )
    else:
        scale = t.ones_like(w[0])
    if margin:
        return dict(weighted=w.cpu(), eff=eff.cpu(), scale=scale.cpu())
    quantize = down_a8 if down and down_act_mode == "cuda_k64_fp32" else a8
    H, C = gram(x, p, scale, n, quantize, projected)
    beta = (a / (a + 256) * eb)[:, :, None, None]
    H = H / sm[:, :1, None, None].clamp_min(1e-18) * beta
    C = C / sm[:, :1, None, None].clamp_min(1e-18) * beta
    prior = (pooled[2] / scale.square()).view(256, -1, 8)
    H.diagonal(dim1=-2, dim2=-1).add_(
        (1 - beta.squeeze(-1)) * prior + 0.02 * prior.mean(2, True) + 1e-10
    )
    # H^-1=R^T R, C=Xq^T(X-Xq). Store W* shift operator and normalized upper rows.
    H = 0.5 * (H + H.transpose(-2, -1))
    ri = t.linalg.inv_ex(H).inverse
    R = t.linalg.cholesky(ri)
    U = R.transpose(-1, -2).contiguous()
    U /= U.diagonal(dim1=-2, dim2=-1).clone()[..., None]
    corr = (ri @ C).transpose(-2, -1).contiguous()
    assert t.isfinite(U).all() and t.isfinite(corr).all()
    return dict(
        plain=x0.cpu(),
        weighted=w.cpu(),
        eff=eff.cpu(),
        scale=scale.cpu(),
        U=U.cpu(),
        corr=corr.cpu(),
        H=H.cpu(),
    )


def sensitivities(ctx):
    """Replay the unquantized network on the same tokens and in the same order."""
    states = list(ctx)
    n_layers = int(cfg.num_hidden_layers)
    for l in range(n_layers):
        net = layer(l, dequant(collect(l)))
        net.mlp.experts.buf = None
        net.mlp.experts.forward = types.MethodType(routed, net.mlp.experts)
        for j, (x, kw) in enumerate(states):
            states[j] = (net(x, **kw), kw)
        del net.mlp.experts.forward, net
        clock("margin", l)
    mixer_cls = hf.AgnesMoeTextGatedResidual if MODEL_IS_AGNES else hf.Qwen4MoeTextGatedResidual
    mixer = mixer_cls(cfg, use_combine=False)
    mixer.load_state_dict(
        {k: load("hyper_connection_mixer." + k).cuda() for k in mixer.state_dict()},
        assign=True,
    )
    head = get("lm_head.weight").cuda()
    weights = []
    for x, _ in states:
        hidden = mixer(x).reshape(-1, head.shape[1])
        scores = t.cat([F.linear(a, head).topk(2, 1).values.float() for a in hidden.split(64)])
        gap = scores[:, 0] - scores[:, 1]
        weights.append(1 + 3 * t.exp2(-2 * (gap - 1).abs()))
    return weights


@t.inference_mode()
def main():
    global table, rot, emb, idx, files, prefix, cfg, hf
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fp8", "--hf", dest="fp8", type=Path, required=True)
    for key in ("corpus", "stats"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument(
        "--margin", action="store_true", help="Collect margin-weighted FROST4 statistics"
    )
    parser.add_argument("--down-act-mode", choices=("cuda_k64_fp32", "legacy_k32"),
                        default="cuda_k64_fp32", help="Down activation format for GPTAQ")
    parser.add_argument("--gu-activations", type=Path, help="Recorded quantized gate/up projections")
    parser.add_argument(
        "--no-dedup-layers",
        action="store_true",
        help="Disable aggregating calibration stats across byte-identical tied layers",
    )
    args = parser.parse_args()
    cuda_down = not args.margin and args.down_act_mode == "cuda_k64_fp32"
    if args.gu_activations and not cuda_down:
        parser.error("--gu-activations requires cuda_k64_fp32 without --margin")
    from safetensors import safe_open

    inp = json.loads(args.corpus.read_text())
    if (
        not inp
        or len({len(seq(r)) for r in inp}) != 1
        or not 1 <= len(seq(inp[0])) <= 384
    ):
        parser.error("Use nonempty sequences of equal length up to 384 tokens")
    if t.cuda.device_count() != 1:
        parser.error("Select one visible device")
    raw_cfg = json.loads((args.fp8 / "config.json").read_text())
    _load_model_module(args.fp8, raw_cfg)
    cfg_cls = hf.AgnesMoeTextConfig if MODEL_IS_AGNES else hf.Qwen4MoeTextConfig
    cfg = cfg_cls(**raw_cfg["text_config"])
    cfg._attn_implementation = "eager"
    cfg._experts_implementation = "eager"
    prefix = "model.language_model."
    idx = json.loads((args.fp8 / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    files = {
        f: safe_open(args.fp8 / f, framework="pt", device="cpu")
        for f in set(idx.values())
    }
    args.stats.mkdir(parents=True, exist_ok=False)
    t.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    t.backends.cuda.matmul.allow_tf32 = False
    emb = load("embed_tokens.weight")
    rot_cls = hf.AgnesMoeTextRotaryEmbedding if MODEL_IS_AGNES else hf.Qwen4MoeTextRotaryEmbedding
    rot = rot_cls(config=cfg).cuda()
    table = Table()
    ctx = [prepare(inp[i : i + 16]) for i in range(0, len(inp), 16)]
    importance = sensitivities(ctx) if args.margin else None
    out = []
    n_layers = int(cfg.num_hidden_layers)
    canon = list(range(n_layers)) if args.no_dedup_layers else detect_layer_alias(n_layers)
    groups: dict[int, list[int]] = {}
    for l_i, c_i in enumerate(canon):
        groups.setdefault(c_i, []).append(l_i)
    has_alias = any(len(g_list) > 1 for g_list in groups.values())
    if has_alias:
        clock(
            "alias",
            f"{len(groups)}/{n_layers} unique layers;",
            {c: g_list for c, g_list in groups.items() if len(g_list) > 1},
        )
        (args.stats / "alias_map.json").write_text(
            json.dumps(
                {
                    "layer_weight_map": canon,
                    "shared_groups": {str(c): g_list for c, g_list in groups.items() if len(g_list) > 1},
                },
                indent=2,
            )
            + "\n"
        )
    shared_acc: dict[int, list[tuple[t.Tensor, t.Tensor, t.Tensor, t.Tensor, t.Tensor | None]]] = {}
    for l in range(n_layers):
        c = canon[l]
        grp = groups[c]
        d = dequant(collect(l))
        net = layer(l, d)
        e = net.mlp.experts
        e.forward = types.MethodType(routed, e)
        e.buf = []
        e.cuda_down = cuda_down
        for j, (x, kw) in enumerate(ctx):
            e.gu_path = args.gu_activations and args.gu_activations / f"gu{l}-{j}.pt"
            ctx[j] = (net(x, **kw), kw)
        del e.forward
        ids = t.cat([a[2] for a in e.buf])
        prob = t.cat([a[3] for a in e.buf]).float()
        if importance is not None:
            # Gather in routed token order before the global expert sort.
            sharp = t.cat([importance[j][a[4]] for j, a in enumerate(e.buf)])[:, None]
            p = t.exp2(1.5 * t.log2(prob.clamp_min(1e-8)) + t.log2(sharp))
        else:
            p = prob.square()

        if len(grp) > 1:
            # Shared physical layer: stage this pass's routed activations in host RAM and
            # summarize once across all passes when the final logical layer completes.
            gx_cpu = t.cat([a[0] for a in e.buf]).cpu()
            hh_cpu = t.cat([a[1] for a in e.buf]).cpu()
            ids_cpu = ids.cpu()
            p_cpu = p.cpu()
            proj_cpu = t.cat([a[5] for a in e.buf]).cpu() if cuda_down else None
            del e.buf, e, net, d, ids, prob, p
            t.cuda.empty_cache()
            shared_acc.setdefault(c, []).append((gx_cpu, hh_cpu, ids_cpu, p_cpu, proj_cpu))
            if l != grp[-1]:
                clock("accum", l, "->", c, f"pass {len(shared_acc[c])}/{len(grp)}")
                continue
            acc = shared_acc.pop(c)
            ids_all = t.cat([item[2] for item in acc])
            order = ids_all.argsort(stable=True)
            ids_sorted = ids_all[order].long()
            n = t.bincount(ids_sorted, minlength=256).tolist()
            p_sorted = t.cat([item[3] for item in acc])[order]
            rec = {"method": "margin" if args.margin else "gptaq", "merged_layers": grp}
            if not args.margin:
                rec["down_act_mode"] = args.down_act_mode
                rec["recorded_gu"] = bool(args.gu_activations)
            for i, name in enumerate(["down", "gu"]):
                big = t.cat([item[1 - i] for item in acc])[order]
                projected = t.cat([item[4] for item in acc])[order] if cuda_down and i == 0 else None
                rec[name] = summarize(
                    big, ids_sorted, p_sorted, n, i == 0, args.margin,
                    args.down_act_mode, projected, device=t.device("cuda"),
                )
                del big, projected
            del acc, ids_all, order, ids_sorted, p_sorted
            save_layer = c
        else:
            order = ids.argsort(stable=True)
            ids = ids[order].long()
            n = t.bincount(ids, minlength=256).tolist()
            p = p[order]
            rec = {"method": "margin" if args.margin else "gptaq"}
            if not args.margin:
                rec["down_act_mode"] = args.down_act_mode
                rec["recorded_gu"] = bool(args.gu_activations)
            for i, name in enumerate(["down", "gu"]):
                # Concatenate and reorder one matrix at a time.
                big = t.cat([a[1 - i] for a in e.buf])[order]
                projected = t.cat([a[5] for a in e.buf])[order] if cuda_down and i == 0 else None
                rec[name] = summarize(big, ids, p, n, i == 0, args.margin, args.down_act_mode, projected)
                del big, projected
            del e.buf, e, net, d
            save_layer = l
        rec["n"] = n
        t.save(rec, args.stats / f"stat{save_layer}.pt")
        a = rec["down"]["scale"]
        out.append(
            dict(
                layer=save_layer,
                merged_layers=grp,
                counts=n,
                n_eff=rec["gu"]["eff"].flatten().tolist(),
                alpha=[float(a.min()), float(a.mean()), float(a.max())],
                coverage=sum(j > 0 for j in n),
                prior256=sum(j < 256 for j in n),
                peak=t.cuda.max_memory_allocated(),
            )
        )
        (args.stats / "coverage.json").write_text(json.dumps(out))
        clock(
            "stats",
            save_layer,
            min(n),
            max(n),
            out[-1]["coverage"],
            round(out[-1]["peak"] / 2**30, 3),
        )


if __name__ == "__main__":
    main()
