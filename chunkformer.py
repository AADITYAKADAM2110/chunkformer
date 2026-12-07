#!/usr/bin/env python3
"""
Structure-aware soft chunking Transformer vs. vanilla Transformer.
Byte-level LM, time-budgeted training so comparisons are iso-wall-clock.

Examples
  python chunkformer.py --leak_test
  python chunkformer.py --bench --layers 8 --bench_chunk_layers 6 --n_loc 1
  python chunkformer.py --model vanilla --time_budget 1200 --out runs/vanilla
  python chunkformer.py --model chunk   --time_budget 1200 --k 4 --out runs/chunk_k4
  python chunkformer.py --summary runs
"""
import argparse, json, math, os, re, sys, time, urllib.request, zipfile, io
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F


# ----------------------------------------------------------------------------- data
def load_bytes(path):
    if path == "enwik8":
        os.makedirs("data", exist_ok=True)
        fp = "data/enwik8"
        if not os.path.exists(fp):
            print("downloading enwik8 ...")
            raw = urllib.request.urlopen("http://mattmahoney.net/dc/enwik8.zip").read()
            open(fp, "wb").write(zipfile.ZipFile(io.BytesIO(raw)).read("enwik8"))
        path = fp
    return np.fromfile(path, dtype=np.uint8)


class Data:
    def __init__(self, path):
        a = load_bytes(path)
        n = len(a)
        self.train, self.val = a[: int(n * 0.9)], a[int(n * 0.9): int(n * 0.95)]
        self.test = a[int(n * 0.95):]  # held out: only scored once, at the very end of each run

    def batch(self, split, B, L, device, gen=None, offsets=None):
        arr = {"train": self.train, "val": self.val, "test": self.test}[split]
        if offsets is None:
            offsets = torch.randint(0, len(arr) - L - 1, (B,), generator=gen).tolist()
        x = np.stack([arr[o: o + L] for o in offsets]).astype(np.int64)
        y = np.stack([arr[o + 1: o + L + 1] for o in offsets]).astype(np.int64)
        return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


# ----------------------------------------------------------------------------- layers
class RMSNorm(nn.Module):
    def __init__(s, d, eps=1e-6):
        super().__init__(); s.w = nn.Parameter(torch.ones(d)); s.eps = eps

    def forward(s, x):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + s.eps)).to(x.dtype) * s.w


def rope(T, hd, device):
    inv = 1.0 / (10000 ** (torch.arange(0, hd, 2, device=device).float() / hd))
    f = torch.outer(torch.arange(T, device=device).float(), inv)
    return f.cos(), f.sin()


def rope_at(pos, hd):  # rope tables for arbitrary (possibly per-batch) integer positions: pos (...,) -> (..., hd/2)
    inv = 1.0 / (10000 ** (torch.arange(0, hd, 2, device=pos.device).float() / hd))
    f = pos.float()[..., None] * inv
    return f.cos(), f.sin()


def apply_rope(x, cos, sin):
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).flatten(-2)


class Attn(nn.Module):
    def __init__(s, d, h):
        super().__init__(); s.h = h; s.qkv = nn.Linear(d, 3 * d, bias=False); s.o = nn.Linear(d, d, bias=False)

    def forward(s, x):
        B, T, D = x.shape
        q, k, v = s.qkv(x).view(B, T, 3, s.h, D // s.h).permute(2, 0, 3, 1, 4)
        cos, sin = rope(T, D // s.h, x.device)
        q, k = apply_rope(q, cos.to(q.dtype), sin.to(q.dtype)), apply_rope(k, cos.to(k.dtype), sin.to(k.dtype))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return s.o(y.transpose(1, 2).reshape(B, T, D))


class MLP(nn.Module):
    def __init__(s, d):
        super().__init__(); hdn = int(8 * d / 3 / 64 + 1) * 64
        s.a = nn.Linear(d, hdn, bias=False); s.b = nn.Linear(d, hdn, bias=False); s.c = nn.Linear(hdn, d, bias=False)

    def forward(s, x): return s.c(F.silu(s.a(x)) * s.b(x))


class Block(nn.Module):  # attention block
    def __init__(s, d, h):
        super().__init__(); s.n1, s.n2, s.attn, s.mlp = RMSNorm(d), RMSNorm(d), Attn(d, h), MLP(d)

    def forward(s, x):
        x = x + s.attn(s.n1(x)); return x + s.mlp(s.n2(x))


class ConvBlock(nn.Module):  # cheap causal local block (no O(L^2))
    def __init__(s, d, ksz=5):
        super().__init__(); s.k = ksz
        s.n1, s.n2, s.mlp = RMSNorm(d), RMSNorm(d), MLP(d)
        s.dw = nn.Conv1d(d, d, ksz, groups=d); s.g = nn.Linear(d, d, bias=False); s.o = nn.Linear(d, d, bias=False)

    def forward(s, x):
        y = s.n1(x)
        c = s.dw(F.pad(y.transpose(1, 2), (s.k - 1, 0))).transpose(1, 2)
        x = x + s.o(c * F.silu(s.g(y)))
        return x + s.mlp(s.n2(x))


class LocalAttn(nn.Module):
    """
    Causal sliding-window attention: position t attends to positions t-w+1 .. t (w keys, itself included).
    Blocked implementation in plain PyTorch (no Triton): queries are cut into blocks of w; each block attends
    to its own block plus the previous one (2w keys) under a band mask. Cost O(L*w) instead of O(L^2).
    """
    def __init__(s, d, h, w):
        super().__init__(); s.h, s.w = h, w
        s.qkv = nn.Linear(d, 3 * d, bias=False); s.o = nn.Linear(d, d, bias=False)

    def forward(s, x, ref=False):
        B, T, D = x.shape; h, w, hd = s.h, s.w, D // s.h
        q, k, v = s.qkv(x).view(B, T, 3, h, hd).permute(2, 0, 3, 1, 4)          # (B,h,T,hd)
        cos, sin = rope(T, hd, x.device)
        q, k = apply_rope(q, cos.to(q.dtype), sin.to(q.dtype)), apply_rope(k, cos.to(k.dtype), sin.to(k.dtype))
        if ref:  # reference: full attention with a band mask (used only by --leak_test)
            i = torch.arange(T, device=x.device)
            band = (i[:, None] - i[None, :] >= 0) & (i[:, None] - i[None, :] < w)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=band)
            return s.o(y.transpose(1, 2).reshape(B, T, D))
        pad = (-T) % w; Tp = T + pad; nb = Tp // w
        if pad: q, k, v = (F.pad(t, (0, 0, 0, pad)) for t in (q, k, v))       # right pad: only padded queries see it
        k, v = (F.pad(t, (0, 0, w, 0)) for t in (k, v))                         # w zero keys in front of block 0
        kb = k.unfold(2, 2 * w, w).transpose(-1, -2)                             # (B,h,nb,2w,hd)
        vb = v.unfold(2, 2 * w, w).transpose(-1, -2)
        qb = q.view(B, h, nb, w, hd)
        j = torch.arange(w, device=x.device)[:, None]; m = torch.arange(2 * w, device=x.device)[None, :]
        mask = ((m > j) & (m <= j + w)).expand(nb, w, 2 * w).clone()             # key m is at pos q-(j+w-m)
        mask[0, :, :w] = False                                                   # block 0: the front padding
        mask = mask.repeat(h, 1, 1)[None]                                        # (1, h*nb, w, 2w)
        y = F.scaled_dot_product_attention(qb.reshape(B, h * nb, w, hd), kb.reshape(B, h * nb, 2 * w, hd),
                                           vb.reshape(B, h * nb, 2 * w, hd), attn_mask=mask)
        y = y.reshape(B, h, Tp, hd)[:, :, :T]
        return s.o(y.transpose(1, 2).reshape(B, T, D))


class LocalBlock(nn.Module):  # transformer block with sliding-window attention (local path, v2)
    def __init__(s, d, h, w):
        super().__init__(); s.n1, s.n2, s.attn, s.mlp = RMSNorm(d), RMSNorm(d), LocalAttn(d, h, w), MLP(d)

    def forward(s, x):
        x = x + s.attn(s.n1(x)); return x + s.mlp(s.n2(x))


class SlotXAttn(nn.Module):
    """
    v3 chunk -> byte interface. Byte t cross-attends to the CLOSED slots m in (mstar_t - R, mstar_t]
    (R = 0: all closed slots), plus a learned always-visible "null" slot so bytes before the first closed
    slot have something to attend to. Replaces the v1/v2 interface (concat of the last 2 closed slots).
    Rope in slot units: query at position mstar_t + 1, slot m at position m. Dense masked attention over
    all slots (L x M scores, M ~ L/4), so the compute is the same for every R.
    """
    def __init__(s, d, h, R):
        super().__init__(); s.h, s.R, s.leak = h, R, 0         # s.leak: only set by --leak_test (mutation)
        s.q = nn.Linear(d, d, bias=False); s.kv = nn.Linear(d, 2 * d, bias=False); s.o = nn.Linear(d, d, bias=False)
        s.null = nn.Parameter(torch.zeros(1, 1, d))

    def forward(s, x, z, mstar):
        B, L, D = x.shape; M = z.shape[1]; h, hd = s.h, D // s.h
        q = s.q(x).view(B, L, h, hd).transpose(1, 2)                                     # (B,h,L,hd)
        k, v = s.kv(torch.cat([s.null.to(z.dtype).expand(B, 1, D), z], 1)).view(B, M + 1, 2, h, hd).permute(2, 0, 3, 1, 4)
        cq, sq = rope_at(mstar + 1, hd)                                                  # (B,L,hd/2)
        q = apply_rope(q, cq[:, None].to(q.dtype), sq[:, None].to(q.dtype))
        ck, sk = rope_at(torch.arange(M, device=x.device), hd)
        k = torch.cat([k[:, :, :1], apply_rope(k[:, :, 1:], ck.to(k.dtype), sk.to(k.dtype))], 2)  # null slot: no rope
        m = torch.arange(M, device=x.device)[None, None, :]; top = mstar[..., None] + s.leak
        ok = m <= top
        if s.R: ok = ok & (m > top - s.R)
        mask = torch.cat([torch.ones(B, L, 1, dtype=torch.bool, device=x.device), ok], -1)[:, None]   # (B,1,L,M+1)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return s.o(y.transpose(1, 2).reshape(B, L, D))


def init_weights(m):
    if isinstance(m, (nn.Linear, nn.Embedding)): nn.init.normal_(m.weight, std=0.02)


# ----------------------------------------------------------------------------- soft pooling
def pool_sparse(h, sprev, M):
    """
    Token t (coordinate s=sprev_t) has weight relu(1-|s-(m+.5)|) on slot m. That is nonzero only for
    m0=floor(s-.5) and m0+1, with weights 1-f and f (f = s-.5-m0). Scatter those two contributions:
    O(L*d) instead of the dense O(L*M*d) einsum. Runs in fp32 (index_add is not autocast to bf16),
    or fp64 if h is fp64 (used by the exactness test).
    Buffer row j holds slot j-1; row 0 (slot -1) and row M+1 (slots >= M, overflow) are discarded.
    """
    B, L, D = h.shape
    m0 = torch.floor(sprev - 0.5)
    w1 = sprev - 0.5 - m0; w0 = 1 - w1                               # grads w.r.t. sprev flow through these
    i0 = (m0.long() + 1).clamp(0, M + 1); i1 = (m0.long() + 2).clamp(0, M + 1)
    base = (torch.arange(B, device=h.device) * (M + 2))[:, None]
    idx = torch.cat([i0 + base, i1 + base], 1).flatten()
    dt = torch.float64 if h.dtype == torch.float64 else torch.float32
    w = torch.cat([w0, w1], 1).to(dt).flatten()
    hf = h.to(dt)
    src = torch.cat([hf, hf], 1).flatten(0, 1) * w[:, None]
    num = torch.zeros(B * (M + 2), D, device=h.device, dtype=dt).index_add(0, idx, src)
    den = torch.zeros(B * (M + 2), device=h.device, dtype=dt).index_add(0, idx, w)
    return (num / (den[:, None] + 1e-6)).view(B, M + 2, D)[:, 1:M + 1]


def pool_dense(h, sprev, M):  # reference implementation (the original), used only by --leak_test
    m = torch.arange(M, device=h.device).float() + 0.5
    W = (1 - (sprev[..., None] - m.to(sprev.dtype)).abs()).clamp(min=0)
    return torch.einsum("blm,bld->bmd", W, h) / (W.sum(1)[..., None] + 1e-6)


# ----------------------------------------------------------------------------- models
class VanillaLM(nn.Module):
    def __init__(s, V=256, d=384, n_layers=8, heads=6):
        super().__init__()
        s.emb = nn.Embedding(V, d); s.blocks = nn.ModuleList([Block(d, heads) for _ in range(n_layers)])
        s.norm = RMSNorm(d); s.apply(init_weights)

    def forward(s, idx, tgt=None):
        x = s.emb(idx)
        for b in s.blocks: x = b(x)
        logits = F.linear(s.norm(x), s.emb.weight)
        loss = F.cross_entropy(logits.float().flatten(0, 1), tgt.flatten()) if tgt is not None else None
        return logits, loss, {}

    def flops_per_byte(s, L):  # training FLOPs/byte (fwd+bwd = 3x fwd), rough
        d = s.emb.embedding_dim; nb = sum(p.numel() for p in s.blocks.parameters())
        fwd = 2 * nb * L + len(s.blocks) * 2 * L * L * d + 2 * 256 * d * L
        return 3 * fwd / L


class ChunkLM(nn.Module):
    """
    bytes -> emb -> [local causal conv blocks] -> boundary probs p_t
          -> soft pool into at most M = slack*L/k slots -> [deep causal attention over slots]
          -> each token reads the last 2 *closed* slots -> + local residual -> [local conv blocks] -> logits

    Soft chunk coordinate: sprev_t = sum_{j<t} p_j  (p_j = prob. a chunk closes after token j).
    Token t contributes to slot m with weight relu(1-|sprev_t-(m+.5)|).
    Slot m is fully determined once sprev >= m+1.5, so token t may read slot m iff sprev_t >= m+1.5.
    sprev_t depends only on tokens < t  => strictly causal (verified by --leak_test).

    Trailing slots that no token reads are dropped before the backbone (trim). This does not change any
    output: causal attention means earlier slots never see them, and no token reads them (their pooled
    contributions go to the discarded overflow row). --leak_test checks trim on/off gives identical logits.
    """
    def __init__(s, V=256, d=384, n_back=8, n_loc=2, heads=6, k=4, slack=1.25, boundary="learned", lam=1.0, ksz=5,
                 local="conv", window=64, n_dec=None, no_chunk=False, xattn=None, n_global=0, n_global_enc=0):
        super().__init__()
        s.k, s.slack, s.boundary, s.lam, s.trim, s.local, s.window = k, slack, boundary, lam, True, local, window
        s.no_chunk = no_chunk  # diagnostic: skip pooling + backbone entirely (bytes see only the local path)
        n_dec = n_loc if n_dec is None else n_dec
        loc = (lambda: ConvBlock(d, ksz)) if local == "conv" else (lambda: LocalBlock(d, heads, window))
        s.emb = nn.Embedding(V, d)
        s.n_global_enc = n_global_enc  # v5: the LAST n_global_enc encoder blocks also use full causal attention
        s.enc = nn.ModuleList([Block(d, heads) if i >= n_loc - n_global_enc else loc() for i in range(n_loc)])
        s.bnd = nn.Linear(d, 1)
        s.back = nn.ModuleList([Block(d, heads) for _ in range(n_back)]); s.bnorm = RMSNorm(d)
        s.xattn = xattn  # None: v1/v2 interface (concat of last 2 closed slots); R >= 0: v3 slot cross-attention
        if xattn is None: s.dec_in = nn.Linear(2 * d, d, bias=False)
        else: s.xnorm, s.xa = RMSNorm(d), SlotXAttn(d, heads, xattn)
        s.n_global = n_global  # v4 hybrid: the LAST n_global decoder blocks use full causal attention over all bytes
        s.dec = nn.ModuleList([Block(d, heads) if i >= n_dec - n_global else loc() for i in range(n_dec)])
        s.norm = RMSNorm(d); s.apply(init_weights)
        nn.init.constant_(s.bnd.bias, math.log((1 / k) / (1 - 1 / k)))  # start at rate 1/k

    def n_slots(s, L): return int(math.ceil(L / s.k * s.slack))

    def forward(s, idx, tgt=None):
        B, L = idx.shape; M = s.n_slots(L)
        h = s.emb(idx)
        for b in s.enc: h = b(h)
        if s.boundary == "learned":
            p = torch.sigmoid(s.bnd(h).float().squeeze(-1)).clamp(1e-4, 0.999)
        else:  # fixed-rate control: no learned structure
            p = torch.full((B, L), 1.0 / s.k, device=idx.device)
        sprev = torch.cumsum(p, 1) - p                                   # (B,L) fp32, depends on tokens < t only
        if s.no_chunk:
            Mx, x = 0, h
        else:
            # highest slot any token reads is floor(max sprev - 1.5); later slots can't affect any output
            Mx = max(1, min(M, int(math.floor(sprev[:, -1].max().item() - 1.5)) + 1)) if s.trim else M
            z = pool_sparse(h, sprev, Mx).to(h.dtype)
            for b in s.back: z = b(z)
            z = s.bnorm(z)
            mstar = torch.floor(sprev - 1.5).long()                          # last closed slot for each token
            def gather(ix):
                ok = (ix >= 0).unsqueeze(-1).to(z.dtype)
                return z[torch.arange(B, device=idx.device)[:, None], ix.clamp(0, Mx - 1)] * ok
            if s.xattn is None: x = h + s.dec_in(torch.cat([gather(mstar), gather(mstar - 1)], -1))
            else: x = h + s.xa(s.xnorm(h), z, mstar)
        for b in s.dec: x = b(x)
        logits = F.linear(s.norm(x), s.emb.weight)
        loss = None
        aux = {"p": p.detach(), "used": (sprev[:, -1].mean() / M).detach(),           # fraction of capacity used
               "overflow": (sprev > M - 0.5).float().mean().detach(),               # tokens (partly) past capacity
               "slots": Mx}
        if tgt is not None:
            ce = F.cross_entropy(logits.float().flatten(0, 1), tgt.flatten())
            ratio = ((p.mean(1) * s.k - 1) ** 2).mean()
            loss = ce + (s.lam * ratio if s.boundary == "learned" else 0.0); aux["ce"] = ce.detach()
        return logits, loss, aux

    def flops_per_byte(s, L):  # rough; assumes ~L/k slots survive trim (true on average at target rate)
        d = s.emb.embedding_dim; M = min(s.n_slots(L), L // s.k)
        loc = sum(p.numel() for n, p in s.named_parameters() if n.split(".")[0] in ("enc", "dec", "dec_in", "xa", "xnorm"))
        back = sum(p.numel() for p in s.back.parameters())
        if s.no_chunk: back, M = 0, 0
        fwd = 2 * loc * L + 2 * back * M + len(s.back) * 2 * M * M * d + 2 * 2 * L * d + 2 * 256 * d * L
        if s.xattn is not None and not s.no_chunk: fwd += 4 * L * M * d                     # dense byte->slot scores + AV
        if s.local == "attn": fwd += (len(s.enc) + len(s.dec) - s.n_global - s.n_global_enc) * 4 * L * s.window * d    # QK^T + AV over w keys
        fwd += (s.n_global + s.n_global_enc) * 2 * L * L * d                                                 # full attention, as VanillaLM
        return 3 * fwd / L


# ----------------------------------------------------------------------------- tests / utils
def build(a, model=None, layers=None):
    model, layers = model or a.model, layers or a.layers
    if model == "vanilla": return VanillaLM(d=a.d, n_layers=layers, heads=a.heads)
    return ChunkLM(d=a.d, n_back=layers, n_loc=a.n_loc, heads=a.heads, k=a.k, slack=a.slack,
                   boundary=a.boundary, lam=a.lam, ksz=a.ksz, local=a.local, window=a.window,
                   n_dec=a.n_dec, no_chunk=a.no_chunk, xattn=a.xattn, n_global=a.n_global, n_global_enc=a.n_global_enc)


def leak_test(a):
    torch.manual_seed(0); ok = True
    def report(name, worst, tol):
        nonlocal ok; good = worst < tol; ok &= good
        print(f"[{name}] max diff = {worst:.2e}  ->", "PASS" if good else "FAIL")

    # 1) sparse pooling must equal the original dense pooling, in values and gradients
    for rate in [0.05, 0.25, 0.9]:  # long chunks / normal / overflowing capacity
        B, L, D = 3, 200, 16; M = int(math.ceil(L / 4 * 1.25))
        h = torch.randn(B, L, D, dtype=torch.float64, requires_grad=True)
        p = (torch.rand(B, L, dtype=torch.float64) * 2 * rate).clamp(1e-4, 0.999).requires_grad_(True)
        r = torch.randn(B, M, D, dtype=torch.float64); out = []
        for fn in (pool_sparse, pool_dense):
            sprev = torch.cumsum(p, 1) - p; c = fn(h, sprev, M)
            gh, gp = torch.autograd.grad((c * r).sum(), [h, p]); out.append((c, gh, gp))
        worst = max(((x - y).abs().max() / (y.abs().max() + 1e-6)).item() for x, y in zip(*out))  # relative
        report(f"pool sparse==dense rate={rate}", worst, 1e-9)

    # 1b) blocked sliding-window attention must equal full attention with a band mask (incl. T not a multiple of w)
    for w, T in [(8, 64), (8, 61), (16, 37), (5, 5), (32, 20)]:
        la = LocalAttn(32, 2, w).double(); x = torch.randn(2, T, 32, dtype=torch.float64, requires_grad=True)
        (a1, g1), (a2, g2) = [(o, torch.autograd.grad(o.square().sum(), x)[0]) for o in (la(x), la(x, ref=True))]
        report(f"local attn blocked==band w={w} T={T}", max((a1 - a2).abs().max().item(), (g1 - g2).abs().max().item()), 1e-9)

    # 2) causal leak test: perturb tokens >= j, logits at < j must not change. Also trim on/off must agree.
    cases = [("learned", 4, None, "conv"), ("learned", 4, -3.0, "conv"), ("learned", 4, 3.0, "conv"),
             ("fixed", 2, None, "conv"), ("fixed", 4, None, "conv"), ("fixed", 8, None, "conv"),
             ("fixed", 4, None, "attn"), ("learned", 4, None, "attn"), ("fixed", 4, None, "attn+dec3"), ("fixed", 4, None, "attn+nochunk"),
             ("fixed", 4, None, "attn+dec3+x2"), ("fixed", 4, None, "attn+x8"), ("fixed", 2, None, "attn+xall"),
             ("learned", 4, None, "attn+xall"), ("learned", 4, -3.0, "attn+xall"), ("learned", 4, 3.0, "attn+x8"),
             ("fixed", 4, None, "attn+dec3+x8+g1"), ("fixed", 4, None, "attn+dec3+x8+g2"), ("learned", 4, None, "attn+dec3+x8+g1"),
             ("fixed", 4, None, "attn+dec3+nochunk+g1"), ("fixed", 4, None, "attn+dec3+nochunk+g1+e1"), ("fixed", 4, None, "attn+dec3+x8+g1+e1")]
    def xopt(local):
        t = [x for x in local.split("+") if x.startswith("x")]
        return None if not t else (0 if t[0] == "xall" else int(t[0][1:]))
    for boundary, k, bias, local in cases:
        m = ChunkLM(d=64, n_back=2, n_loc=2, heads=2, k=k, boundary=boundary, local=local.split("+")[0], window=8,
                    n_dec=3 if "dec3" in local else None, no_chunk="nochunk" in local, xattn=xopt(local),
                    n_global=int(local.split("+g")[1].split("+")[0]) if "+g" in local else 0,
                    n_global_enc=int(local.split("+e")[1]) if "+e" in local else 0).eval()
        for mod in m.modules():  # randomise so boundaries are non-trivial
            if isinstance(mod, nn.Linear): nn.init.normal_(mod.weight, std=0.3)
        if bias is not None:  # force long chunks (bias<0) or capacity overflow (bias>0)
            nn.init.normal_(m.bnd.weight, std=0.02); nn.init.constant_(m.bnd.bias, bias)
        worst, wtrim, ovf = 0.0, 0.0, 0.0
        for _ in range(10):
            L = 96; x = torch.randint(0, 256, (2, L)); j = int(torch.randint(8, L - 8, (1,)))
            x2 = x.clone(); x2[:, j:] = torch.randint(0, 256, (2, L - j))
            with torch.no_grad():
                (l1, _, aux), l2 = m(x), m(x2)[0]
                m.trim = False; l3 = m(x)[0]; m.trim = True
            worst = max(worst, (l1[:, :j] - l2[:, :j]).abs().max().item())
            wtrim = max(wtrim, (l1 - l3).abs().max().item()); ovf = max(ovf, aux["overflow"].item())
            assert (l1[:, j:] - l2[:, j:]).abs().max() > 1e-6, "test is vacuous"
        tag = f"{boundary} k={k} {local}" + (f" bias={bias:+.0f}" if bias is not None else "")
        report(f"leak {tag} (max overflow {ovf:.2f})", worst, 1e-4)
        report(f"trim {tag}", wtrim, 1e-4)

    # 2b) mutation: a slot read shifted one slot into the future must be CAUGHT by the leak check above
    for boundary, R in [("fixed", 2), ("fixed", 0), ("learned", 0)]:
        m = ChunkLM(d=64, n_back=2, n_loc=2, heads=2, k=4, boundary=boundary, local="attn", window=8, xattn=R).eval()
        for mod in m.modules():
            if isinstance(mod, nn.Linear): nn.init.normal_(mod.weight, std=0.3)
        m.xa.leak = 1; worst = 0.0
        for _ in range(10):
            x = torch.randint(0, 256, (2, 96)); j = int(torch.randint(16, 80, (1,))); x2 = x.clone(); x2[:, j:] = torch.randint(0, 256, (2, 96 - j))
            with torch.no_grad(): worst = max(worst, (m(x)[0][:, :j] - m(x2)[0][:, :j]).abs().max().item())
        report(f"mutant xattn reads 1 slot ahead ({boundary}, R={R}) is caught (1/diff)", 1 / (worst + 1e-12), 1e4)

    v = VanillaLM(d=64, n_layers=2, heads=2).eval(); x = torch.randint(0, 256, (2, 64)); x2 = x.clone(); x2[:, 40:] = 0
    with torch.no_grad(): report("leak vanilla sanity", (v(x)[0][:, :40] - v(x2)[0][:, :40]).abs().max().item(), 1e-4)
    print("ALL PASS" if ok else "SOME TESTS FAILED")
    if not ok: sys.exit(1)


def sync(dev):
    if dev == "cuda": torch.cuda.synchronize()


def bench(a, device):
    cfg = [("vanilla", a.layers), ("chunk", a.bench_chunk_layers)]
    print(f"bench configs: vanilla layers={a.layers} | chunk back={a.bench_chunk_layers} n_loc={a.n_loc} k={a.k} local={a.local} window={a.window} ksz={a.ksz}")
    print(f"{'L':>6} {'model':>10} {'params(M)':>10} {'bytes/s':>10} {'mem(GB)':>8}")
    for L in [512, 1024, 2048, 4096]:
        for name, layers in cfg:
            model = build(a, name, layers).to(device)
            B = max(1, a.batch * 1024 // L); opt = torch.optim.AdamW(model.parameters(), 1e-4)
            x = torch.randint(0, 256, (B, L), device=device)
            ctx = torch.autocast(device, dtype=torch.bfloat16) if device == "cuda" else torch.autocast("cpu", enabled=False)
            try:
                for i in range(6):
                    if i == 2: sync(device); t0 = time.time()
                    with ctx: _, loss, _ = model(x, x)
                    loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
                sync(device); dt = (time.time() - t0) / 4
                mem = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else 0
                print(f"{L:>6} {name:>10} {sum(p.numel() for p in model.parameters())/1e6:>10.2f} {B*L/dt:>10.0f} {mem:>8.2f}")
            except torch.cuda.OutOfMemoryError:
                print(f"{L:>6} {name:>10}   OOM")
            loss = None; del model, opt
            if device == "cuda": torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()


@torch.no_grad()
def evaluate(model, data, a, device, ctx, split="val", n_batches=None):
    model.eval(); tot, n = 0.0, 0; psp, pot, nsp, not_ = 0.0, 0.0, 0, 0; used, ovf, slots = 0.0, 0.0, 0
    nb = n_batches or a.eval_batches
    span = len(getattr(data, split)) - a.L - 2
    for i in range(nb):
        offs = [int((i * a.batch + j) * span / (nb * a.batch)) for j in range(a.batch)]
        x, y = data.batch(split, a.batch, a.L, device, offsets=offs)
        with ctx: _, loss, aux = model(x, y)
        tot += (aux["ce"] if "ce" in aux else loss).item(); n += 1
        if "used" in aux: used += aux["used"].item(); ovf += aux["overflow"].item(); slots += aux["slots"]
        if "p" in aux and a.boundary == "learned":
            sp = (x == 32)
            psp += aux["p"][sp].sum().item(); nsp += sp.sum().item()
            pot += aux["p"][~sp].sum().item(); not_ += (~sp).sum().item()
    model.train()
    r = {"val_bpb": tot / n / math.log(2)}
    if a.model == "chunk": r.update(used=used / n, overflow=ovf / n, slots=slots / n)
    if nsp: r.update(p_space=psp / nsp, p_other=pot / not_)
    return r


def summary(root):
    rows = []
    for name in sorted(os.listdir(root)):
        fp = os.path.join(root, name, "log.jsonl")
        if not os.path.exists(fp): continue
        lines = [json.loads(l) for l in open(fp) if l.strip()]
        if not lines: continue
        f = lines[-1]; rows.append((name, f))
        extra = f" p_space={f['p_space']:.3f} p_other={f['p_other']:.3f}" if "p_space" in f else ""
        extra += f" overflow={f['overflow']:.3f}" if "overflow" in f else ""
        done = "" if os.path.exists(os.path.join(root, name, "done.json")) else "  (unfinished)"
        print(f"{name:24s} final_bpb={f['val_bpb']:.4f} best={min(l['val_bpb'] for l in lines):.4f} "
              f"steps={f['step']} train_s={f['train_s']} PFLOPs={f['flops']/1e15:.1f}{extra}{done}")
    groups = {}
    for name, f in rows: groups.setdefault(re.sub(r"_s\d+$", "", name), []).append(f["val_bpb"])
    multi = {g: v for g, v in groups.items() if len(v) > 1}
    if multi: print("\nacross seeds (mean +- std, n):")
    for g, v in multi.items(): print(f"  {g:22s} {np.mean(v):.4f} +- {np.std(v, ddof=1):.4f}  n={len(v)}")


def make_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="chunk", choices=["vanilla", "chunk"])
    ap.add_argument("--boundary", default="learned", choices=["learned", "fixed"])
    ap.add_argument("--data", default="enwik8"); ap.add_argument("--out", default="runs/tmp")
    ap.add_argument("--d", type=int, default=384); ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--heads", type=int, default=6); ap.add_argument("--n_loc", type=int, default=2)
    ap.add_argument("--k", type=int, default=4); ap.add_argument("--slack", type=float, default=1.25)
    ap.add_argument("--ksz", type=int, default=5, help="local conv kernel size")
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--local", default="conv", choices=["conv", "attn"], help="local path: conv blocks (v1) or sliding-window attention (v2)")
    ap.add_argument("--window", type=int, default=64, help="sliding-window size for --local attn")
    ap.add_argument("--n_dec", type=int, default=None, help="byte-decoder blocks (default: same as --n_loc)")
    ap.add_argument("--no_chunk", action="store_true", help="diagnostic: disable the chunk path (pooling + backbone)")
    ap.add_argument("--xattn", type=int, default=None, help="v3: bytes cross-attend to the last R closed slots (0 = all); default: v2 2-slot concat")
    ap.add_argument("--n_global", type=int, default=0, help="v4 hybrid: last N decoder blocks use full causal byte attention")
    ap.add_argument("--n_global_enc", type=int, default=0, help="v5: last N encoder blocks use full causal byte attention")
    ap.add_argument("--no_save", action="store_true", help="don't write model.pt at the end")
    ap.add_argument("--L", type=int, default=1024); ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1.5e-3); ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=100); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--time_budget", type=float, default=600, help="seconds of TRAINING time (eval excluded)")
    ap.add_argument("--eval_every", type=float, default=60); ap.add_argument("--eval_batches", type=int, default=20)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--test_batches", type=int, default=300, help="batches for the one-time final test-set score (0 = skip)")
    ap.add_argument("--leak_test", action="store_true"); ap.add_argument("--bench", action="store_true")
    ap.add_argument("--bench_chunk_layers", type=int, default=6, help="--bench: chunk backbone depth (vanilla uses --layers)")
    ap.add_argument("--summary", metavar="DIR", help="print final results of DIR/*/log.jsonl")
    ap.add_argument("--allow_cpu", action="store_true", help="allow training/bench without CUDA (smoke tests only)")
    return ap


def main():
    a = make_parser().parse_args()
    if a.leak_test: return leak_test(a)
    if a.summary: return summary(a.summary)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda" and not a.allow_cpu:
        sys.exit(f"CUDA not available (torch {torch.__version__}). Install a CUDA build of PyTorch, "
                 "or pass --allow_cpu for a smoke test (timings are meaningless on CPU).")
    if a.bench: return bench(a, device)

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    data = Data(a.data); model = build(a).to(device)
    nparams = sum(p.numel() for p in model.parameters()); fpb = model.flops_per_byte(a.L)
    print(f"{a.model} params={nparams/1e6:.2f}M  est train FLOPs/byte={fpb/1e6:.1f}M  device={device}")
    decay = [p for p in model.parameters() if p.dim() >= 2]; nodecay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd}, {"params": nodecay, "weight_decay": 0}],
                            lr=a.lr, betas=(0.9, 0.95), fused=(device == "cuda"))
    ctx = torch.autocast(device, dtype=torch.bfloat16) if device == "cuda" else torch.autocast("cpu", enabled=False)
    os.makedirs(a.out, exist_ok=True); logf = open(os.path.join(a.out, "log.jsonl"), "w")
    donef = os.path.join(a.out, "done.json")
    if os.path.exists(donef): os.remove(donef)
    gen = torch.Generator().manual_seed(a.seed)
    t_train, step, next_eval = 0.0, 0, 0.0
    while True:
        done = t_train >= a.time_budget or (a.max_steps and step >= a.max_steps)
        if t_train >= next_eval or done:
            r = evaluate(model, data, a, device, ctx)
            r.update(step=step, train_s=round(t_train, 1), bytes=step * a.batch * a.L, flops=step * a.batch * a.L * fpb)
            print(json.dumps(r)); logf.write(json.dumps(r) + "\n"); logf.flush(); next_eval += a.eval_every
        if done: break
        frac = min(t_train / a.time_budget, 1.0) if not a.max_steps else step / a.max_steps
        lr = a.lr * min(1.0, (step + 1) / a.warmup) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * frac)))
        for g in opt.param_groups: g["lr"] = lr
        sync(device); t0 = time.time()
        x, y = data.batch("train", a.batch, a.L, device, gen)
        with ctx: _, loss, aux = model(x, y)
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
        sync(device); t_train += time.time() - t0; step += 1
        if step % 50 == 0:
            ce = (aux["ce"] if "ce" in aux else loss).item()
            extra = f" slots={aux['slots']} overflow={aux['overflow'].item():.3f}" if "slots" in aux else ""
            print(f"step {step} t={t_train:.0f}s train_bpb={ce/math.log(2):.3f} lr={lr:.2e} {a.batch*a.L*step/t_train:.0f} B/s{extra}")
    logf.close()
    if a.test_batches:  # one-time score on the held-out test split; never used for any decision
        rt = evaluate(model, data, a, device, ctx, split="test", n_batches=a.test_batches)
        r["test_bpb"] = rt["val_bpb"]; print(json.dumps({"test_bpb": r["test_bpb"], "test_bytes": a.test_batches * a.batch * a.L}))
    if not a.no_save:  # checkpoint for the evaluation suite (evalsuite.py); written before done.json
        torch.save({"model": model.state_dict(), "args": vars(a)}, os.path.join(a.out, "model.pt"))
    json.dump({**r, "args": vars(a)}, open(donef, "w"))


if __name__ == "__main__":
    main()
