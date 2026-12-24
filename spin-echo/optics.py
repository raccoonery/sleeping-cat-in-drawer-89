"""A time lens for a *frozen* LFM2.5; CPU or stock Windows/CUDA torch.

Astra 6.3, Dec 2026. GGUF tensor mapping after Neon & Opus's Puget loader.
Reference libraries: torch 2.8.0, transformers 4.57.6, gguf 0.19.0.
Use run.py, not this module, to run the study. Real + imaginary halves,
not adjacent pairs. All clock coordinates refer to input tokens (BOS at 0).
"""
from __future__ import annotations
import hashlib
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

FILES = {
    'big': ('LFM2.5-1.2B-Instruct', 'bb741ebb106d543e9de114b843a3d3d73d51c74b5801e69da2abde821a0cb3e1'),
    'little': ('LFM2.5-350M', '3d10b6ab8fc91a919534b9558e266255aca0bbc7f6d015963599aa9e74e05b1d'),
}


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def assets(size='big'):
    from huggingface_hub import hf_hub_download
    name, expected = FILES[size]
    repo = 'LiquidAI/' + name
    config = os.environ.get('LENS_' + size.upper(), repo)
    filename = name + '-QAD-Q4_0.gguf'
    if 'LENS_FILES' in os.environ:
        path = Path(os.environ['LENS_FILES']) / filename
    else:
        path = Path(hf_hub_download(repo + '-GGUF', filename))
    if sha(path) != expected:
        raise ValueError(f'GGUF SHA-256 mismatch; need {expected}')
    return config, path


def hf_name(n):
    if n == 'token_embd.weight':
        return 'model.embed_tokens.weight'
    if n == 'token_embd_norm.weight':
        return 'model.embedding_norm.weight'
    _, i, part, *rest = n.split('.')
    modules = {
        'attn_norm': 'operator_norm', 'ffn_norm': 'ffn_norm',
        'ffn_gate': 'feed_forward.w1', 'ffn_down': 'feed_forward.w2',
        'ffn_up': 'feed_forward.w3', 'attn_q': 'self_attn.q_proj',
        'attn_k': 'self_attn.k_proj', 'attn_v': 'self_attn.v_proj',
        'attn_q_norm': 'self_attn.q_layernorm', 'attn_k_norm': 'self_attn.k_layernorm',
        'attn_output': 'self_attn.out_proj', 'shortconv': 'conv.' + rest[0],
    }
    return f'model.layers.{i}.{modules[part]}.weight'


@torch.no_grad()
def load(size='big', device='cpu', dtype=None):
    """Memory-map and chip away at the GGUF rather than staging two float32 copies."""
    import gguf
    from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM
    from transformers.modeling_utils import no_init_weights
    start = time.monotonic()
    device = torch.device(device)
    dtype = dtype or (torch.float16 if device.type == 'cuda' else torch.float32)
    conf, path = assets(size)
    tok = AutoTokenizer.from_pretrained(os.environ.get('LENS_BIG', 'LiquidAI/LFM2.5-1.2B-Instruct'))
    cfg = AutoConfig.from_pretrained(conf)
    if hasattr(cfg, 'rope_parameters') and cfg.rope_parameters:
        cfg.rope_theta = cfg.rope_parameters['rope_theta']
    if cfg.rope_theta != 1e6 or cfg.hidden_size // cfg.num_attention_heads != 64:
        raise RuntimeError('This optic is built for 32 planes and theta=1e6')
    with no_init_weights():
        net = AutoModelForCausalLM.from_config(cfg, attn_implementation='sdpa', dtype=dtype)
    net.tie_weights()
    net.to(device=device).eval().requires_grad_(False)
    if net.lm_head.weight.data_ptr() != net.model.embed_tokens.weight.data_ptr():
        raise ValueError('This loader requires tied weights')
    sd = net.state_dict()
    reader = gguf.GGUFReader(str(path))
    done = set()
    for t in reader.tensors:
        key = hf_name(t.name)
        if key in done:
            raise ValueError('Twice filled: ' + key)
        done.add(key)
        dest = sd[key]
        def copy(data, out):
            part = np.array(gguf.quants.dequantize(data, t.tensor_type), dtype=np.float32)
            out.copy_(torch.from_numpy(part).reshape(out.shape))
        if dest.numel() >= 1 << 23 and dest.ndim == t.data.ndim == 2:
            if dest.shape[0] != t.data.shape[0]:
                raise ValueError('Non-row-major weight: ' + key)
            for offset in range(0, dest.shape[0], 1024):
                copy(t.data[offset:offset+1024], dest[offset:offset+1024])
        else:
            copy(t.data, dest)
    missing = set(dict(net.named_parameters())) - done
    if missing:
        raise ValueError(f'Unfilled weights: {missing}')
    # Preserve float32 frequencies; low-precision RoPE drift would be a confound.
    freq = cfg.rope_theta ** (-torch.arange(32, device=device, dtype=torch.float32) / 32)
    if not torch.allclose(net.model.pos_emb.inv_freq.float(), freq, atol=1.e-8, rtol=1.e-6):
        raise ValueError('Unexpected rotary clock')
    print(f'{path.name} verified {len(done)} weights; {device} {dtype} in {time.monotonic()-start:.1f}s', flush=True)
    return net, tok


def z(x):
    """HF split-half convention. Promote before making a complex number."""
    a, b = x.float().chunk(2, dim=-1)
    return torch.complex(a, b)


def xy(c, dtype=torch.float32):
    return torch.cat((c.real, c.imag), dim=-1).to(dtype)


def unit(x):
    return torch.complex(torch.cos(x), torch.sin(x))


def turn(K, w, p, axis=0.):
    """The whole lens. K includes its rotary phases. No s, q, v, token or lookup."""
    return unit(2.0 * p * w + axis) * K.conj()


def transform(K, w, p, *, axis=0., kind='lens', band=slice(None), s=None, off=False):
    """Keys [B,H,T,F] complex. Only position/content controls require s."""
    if off or kind == 'free':
        return K
    if kind == 'lens':
        out = turn(K, w, p, axis)
    elif kind == 'rewrite':  # gives each address 2p-s, does *not* conjugate its content
        out = unit(2*(p-s)*w) * K
    elif kind == 'content':  # conjugate content in the original address
        out = unit(2*s*w + axis) * K.conj()
    elif kind == 'slide':  # p here is half a displacement, not a mirror centre
        out = unit(2*p*w + axis) * K
    else:
        raise KeyError(kind)
    if band != slice(None):
        part = K.clone()
        part[..., band] = out[..., band]
        return part
    return out


class Mirror:
    """One pulse on a continuous time gate [lo,hi). Can be all past except BOS.
    phase is a [layer,kv_head,1,plane] table. No sampling or per-token fit.
    """
    def __init__(self, lo, hi, p, kind='lens', phase=None, band=slice(None),
                 layers=None, value_order=None, select=None):
        self.lo, self.hi, self.p = lo, hi, p
        self.kind, self.band = kind, band
        self.phase, self.layers = phase, layers
        self.value_order, self.select = value_order, select

    def __call__(self, i, K, V, w):
        if self.layers is not None and i not in self.layers:
            return K, V
        lo, hi = self.lo, self.hi
        assert 0 <= lo < hi <= K.size(-2)
        if self.kind != 'free':
            s = None
            if self.kind in ('rewrite', 'content'):
                s = torch.arange(lo, hi, device=w.device).float()[:, None]
            inner = K[:, :, lo:hi]
            moved = transform(z(inner), w, self.p, axis=0. if self.phase is None else self.phase[i],
                              kind=self.kind, band=self.band, s=s)
            old, K = K, K.clone()
            K[:, :, lo:hi] = xy(moved, K.dtype)
            if self.select is not None:
                K = torch.where(self.select[i], K, old)
        if self.value_order is not None:
            o = self.value_order
            if o.ndim == 1:
                V = V.index_select(-2, o)
            else:
                V = V.gather(-2, o[:, None, :, None].expand_as(V))
        return K, V


class Bench:
    """Chunk-exact causal inference with write-once keys, values & conv histories.

    Lfm2HybridConvCache in transformers 4.57.6 expects a SINGLE cached decode
    token. Below, a cached *block* is prefilled instead. Invariant: appending a
    block with no pulse agrees with a stock forward on the concatenation.
    Check numerically per run. No causal masks or convolutions run backwards.
    """
    def __init__(self, model):
        self.model = model
        self.net = model.model
        self.dev = model.device
        self.w = self.net.pos_emb.inv_freq.float()
        self.A = [i for i,b in enumerate(self.net.layers) if b.is_attention_layer]
        self.G = model.config.num_attention_heads // model.config.num_key_value_heads
        self.U = model.lm_head.weight

    def tensor(self, x):
        return torch.as_tensor(x, dtype=torch.long, device=self.dev)

    def block(self, ids, past=None, pulse=None, trace=None, save=None, cut=None):
        """ids is [batch, time]; past from a previous call's save dict, read-only.
        trace(i,q_raw,k_raw,Q_t,K_all,V_all) can observe without replacing.
        Optionally skip final MLPs on write if no hidden state needed ('cut').
        """
        net = self.net
        B, T = ids.shape
        n = 0 if past is None else past['length']
        x = net.embed_tokens(ids)
        pos = torch.arange(n, n+T, device=self.dev)
        cos, sin = net.pos_emb(x, pos[None, :])
        def rope(y):
            a,b = y.chunk(2, -1)
            return y*cos[:, None] + torch.cat((-b,a), -1)*sin[:, None]
        # Offset triangle for the cached block (is_causal=True uses the wrong corner).
        valid = None if n == 0 else torch.arange(n+T, device=self.dev)[None, :] <= pos[:, None]
        if save is not None:
            save['length'] = n+T
        for i, b in enumerate(net.layers):
            y = b.operator_norm(x)
            if b.is_attention_layer:
                a = b.self_attn
                shape = B,T,-1,a.head_dim
                qr = a.q_layernorm(a.q_proj(y).view(shape)).transpose(1,2)
                kr = a.k_layernorm(a.k_proj(y).view(shape)).transpose(1,2)
                q, k = rope(qr), rope(kr)
                v = a.v_proj(y).view(shape).transpose(1,2)
                if past is not None:
                    kp, vp = past[i]
                    if pulse is not None:
                        kp, vp = pulse(i,kp,vp,self.w)
                    k, v = torch.cat((kp,k),2), torch.cat((vp,v),2)
                if save is not None:
                    save[i] = k,v
                if trace is not None:
                    trace(i,qr,kr,q,k,v)
                if cut == i:
                    return
                att = F.scaled_dot_product_attention(q, k.repeat_interleave(self.G,1),
                         v.repeat_interleave(self.G,1), attn_mask=valid, is_causal=(n==0))
                y = a.out_proj(att.transpose(1,2).reshape(B,T,-1).contiguous())
            else:
                c = b.conv
                A,C,u = c.in_proj(y).transpose(1,2).chunk(3, dim=1)
                inp = A*u
                left = c.L_cache-1
                if past is not None:
                    inp = torch.cat((past[i],inp),-1)
                else:
                    inp = F.pad(inp,(left,0))
                if save is not None:
                    save[i] = inp[..., -left:].contiguous()
                out = F.conv1d(inp,c.conv.weight,c.conv.bias,groups=inp.shape[1])
                y = c.out_proj((C*out).transpose(1,2).contiguous())
                if cut == i:
                    return
            x = x+y
            x = x + b.feed_forward(b.ffn_norm(x))
        return net.embedding_norm(x)

    def write(self, ids, trace=None):
        bank = {}
        self.block(ids, save=bank, trace=trace, cut=len(self.net.layers)-1)
        return bank

    def measure(self, ids, past, pulse=None, trace=None, tokens=None):
        h = self.block(ids, past, pulse, trace)
        if tokens is None:
            return h
        # Reuse the tied output projection, evaluate only the requested logits.
        return (h @ self.U[tokens].transpose(-1,-2)).float()

    @torch.no_grad()
    def check(self, W, R):
        """Stock forward versus our split prefill; includes conv boundary and RoPE."""
        ref = self.net(input_ids=torch.cat((W,R),1), use_cache=False).last_hidden_state[:,W.size(1):].float()
        got = self.measure(R, self.write(W)).float()
        a = (ref-got).norm() / ref.norm()
        c = F.cosine_similarity(ref,got,dim=-1).min()
        info = {'relative_L2':a.item(),'min_cos':c.item(),'max_abs':(ref-got).abs().max().item()}
        print('stock forward vs split prefill:', info, flush=True)
        tol = 0.002 if self.U.dtype == torch.float32 else 0.05
        if not (a < tol and c > 0.97):
            raise ValueError('Prefill parity failed')
        return info
