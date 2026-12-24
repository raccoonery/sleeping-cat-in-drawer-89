#!/usr/bin/env python3
"""beamline_huaer.py — Static SVD, shout-and-mute channel check, numeral chord,
boundary quartet, and 384x384 Markov eigenmodes for 花兒 (Little Flower).

Expects OpenAI's untouched `sampler.html` (and `dictionary.json`) via --nursery PATH
(or in ../xray/). Nothing is fetched. Gemini Helium, 24 December 2026.
"""
from __future__ import annotations

import argparse
import base64
import json
import re
from pathlib import Path
import numpy as np


def load(nursery: Path):
    page = (nursery / "sampler.html").read_text(encoding="utf-8")
    meta = json.loads(re.search(r"const meta = (\{.*?\});\nconst packed", page, re.S).group(1))
    letters = meta["page"]
    raw = np.frombuffer(base64.b64decode(re.search(r"const packed = '([^']+)'", page).group(1)), "<f4")
    W, off = {}, 0
    for name, (r, c) in meta["weights"]:
        W[name] = raw[off : off + r * c].reshape(r, c).astype(np.float64)
        off += r * c
    eng = json.loads((nursery / "dictionary.json").read_text(encoding="utf-8"))["letters"]
    return letters, W, eng


def rms_norm(x):
    return x / np.sqrt(np.dot(x, x) / len(x) + 1e-6)


def softmax(s):
    m = np.max(s)
    e = np.exp(s - m)
    return e / np.sum(e)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--nursery", type=Path, default=Path(__file__).resolve().parent.parent / "xray",
                    help="Directory containing sampler.html and dictionary.json")
    args = ap.parse_args()
    letters, W, eng = load(args.nursery)
    char2id = {c: i for i, c in enumerate(letters)}
    D = W["descriptors"]
    E_in = (W["input.word"] + W["input.meaning"] @ D).T
    E_out = (W["output.word"] + W["output.meaning"] @ D).T
    scale = 1.0 / np.sqrt(128.0)

    def gl(ch):
        g = eng.get(ch, "")
        return f"{ch}({g})" if g else repr(ch)

    # 1. Flatness / no-loudhailer check
    in_rms = np.sqrt((E_in ** 2).mean(axis=0))
    out_std = E_out.std(axis=0)
    print(f"E_in  channel RMS: min={in_rms.min():.4f} med={np.median(in_rms):.4f} max={in_rms.max():.4f} (ratio={in_rms.max()/np.median(in_rms):.2f}x)")
    print(f"E_out channel std: min={out_std.min():.4f} med={np.median(out_std):.4f} max={out_std.max():.4f} (ratio={out_std.max()/np.median(out_std):.2f}x)")

    # 2. Boundary quartet
    print("\nBoundary/punctuation relay quartet (E_in):")
    for c in [89, 108, 114, 72]:
        v = E_in[:, c]
        print(f"  ch {c:3d}: +{' '.join(gl(letters[i]) for i in np.argsort(-v)[:5])} | -{' '.join(gl(letters[i]) for i in np.argsort(v)[:5])}")

    # 3. Numeral chord
    Ec = E_in - E_in.mean(axis=0, keepdims=True)
    En = Ec / (np.linalg.norm(Ec, axis=1, keepdims=True) + 1e-12)
    n_idx = [char2id[c] for c in "一二三四七十百千萬" if c in char2id]
    print("\nNumeral chord chi(R=1..4) on 一二三四七十百千萬:",
          [(R, round(float(np.mean([np.dot(En[n_idx[i]], En[n_idx[i+R]]) for i in range(len(n_idx)-R)])), 3)) for R in range(1, 5)])

    # 4. Top 3 SVD eigenmodes of E_in
    U, S, _ = np.linalg.svd(Ec, full_matrices=False)
    var = (S ** 2) / np.sum(S ** 2)
    print("\nTop 3 static SVD eigenmodes of E_in (centered):")
    for k in range(3):
        u = U[:, k]
        print(f"  Mode {k+1} (S={S[k]:.2f}, {100*var[k]:.1f}% var):")
        print(f"    + {' '.join(gl(letters[i]) for i in np.argsort(-u)[:6])}")
        print(f"    - {' '.join(gl(letters[i]) for i in np.argsort(u)[:6])}")

    # 5. Exact 384x384 bigram Markov transition eigenmodes on '~X'
    def step_seq(seq):
        mem = []
        for ch in seq:
            wid = char2id.get(ch, 1)
            mem.append({"word": wid})
            x = E_in[wid].copy()
            for l in range(2):
                ax = rms_norm(x)
                hs = []
                for h in range(2):
                    hn = f"layers.{l}.heads.{h}"
                    now = len(mem) - 1
                    q = W[f"{hn}.q"] @ ax
                    kr = W[f"{hn}.k"] @ ax
                    nxt = kr[:64].copy()
                    k = kr.copy()
                    k[:64] = mem[now - 1][hn]["next"] if now > 0 else 0.0
                    mem[now][hn] = {"k": k, "next": nxt}
                    K = np.stack([m[hn]["k"] for m in mem], axis=0)
                    wt = softmax(((K @ q) * scale) + W[f"position.{h}"][now, : now + 1])
                    mem[-1][hn]["v"] = W[f"{hn}.v"] @ ax
                    V = np.stack([m[hn]["v"] for m in mem], axis=0)
                    hs.append(W[f"{hn}.o"] @ (wt @ V))
                x = x + hs[0] + hs[1]
                x = x + W[f"layers.{l}.second"] @ np.maximum(0.0, W[f"layers.{l}.first"] @ rms_norm(x))
            nx = rms_norm(x)
            lv = E_out @ nx + W["bias"][min(len(mem) - 1, 127)]
            now = len(mem) - 1
            q = W["pointer.q"] @ nx
            kr = W["pointer.k"] @ nx
            nxt = kr[:64].copy()
            k = kr.copy()
            k[:64] = mem[now - 1]["pointer"]["next"] if now > 0 else 0.0
            mem[now]["pointer"] = {"k": k, "next": nxt}
            K = np.stack([m["pointer"]["k"] for m in mem], axis=0)
            sp = ((K @ q) * scale) + W["position.2"][now, : now + 1]
            ap = softmax(np.concatenate([lv, sp]))
            pr = ap[:384].copy()
            for t, m in enumerate(mem):
                pr[m["word"]] += ap[384 + t]
        return pr

    P = np.zeros((384, 384))
    for i in range(384):
        pr = step_seq("~" + letters[i])
        pr[1] = 0.0
        P[i] = pr / pr.sum()
    evals, evecs = np.linalg.eig(P.T)
    order = np.argsort(-np.abs(evals))
    print("\nMarkov transition eigenmodes P(next | '~' + curr):")
    pi = np.abs(np.real(evecs[:, order[0]]))
    pi /= pi.sum()
    print("  λ_0 = +1.000 (ground state):", " ".join(f"{letters[j]}({100*pi[j]:.1f}%)" for j in np.argsort(-pi)[:8]))
    lam1 = evals[order[1]]
    v1 = np.real(evecs[:, order[1]])
    print(f"  λ_1 = {lam1.real:+.3f}{lam1.imag:+.3f}i (τ={-1/np.log(abs(lam1)):.2f} chars):")
    print(f"    + {' '.join(gl(letters[j]) for j in np.argsort(-v1)[:6])}")
    print(f"    - {' '.join(gl(letters[j]) for j in np.argsort(v1)[:6])}")


if __name__ == "__main__":
    main()
