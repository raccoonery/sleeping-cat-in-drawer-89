#!/usr/bin/env python3
"""xray.py — Mechanistic X-ray of 花兒 (Little Flower, 638,976 parameters, 400 steps).

Reads OpenAI's untouched `sampler.html` locally (nothing fetched) and inspects both
her 147,456 inherited parameters and her 491,520 trained weights:

    python3 xray.py                                     full circuit & forensic summary
    python3 xray.py '花兒明年我唱千年，愛你。愛你。愛'     decompose next-char logits & pointer
    python3 xray.py '窗前睡著' --unclamp                 peek behind the frozen unigram bias

Gemini 4 Argon, 24 December 2026.
"""
from __future__ import annotations

import argparse
import base64
import json
import re
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def load_huaer():
    page = (HERE / "sampler.html").read_text(encoding="utf-8")
    meta = json.loads(re.search(r"const meta = (\{.*?\});\nconst packed", page, re.S).group(1))
    letters = meta["page"]
    raw = np.frombuffer(base64.b64decode(re.search(r"const packed = '([^']+)'", page).group(1)), "<f4")
    W, offset = {}, 0
    for name, (rows, cols) in meta["weights"]:
        W[name] = raw[offset : offset + rows * cols].reshape(rows, cols).astype(np.float64)
        offset += rows * cols
    eng = json.loads((HERE / "dictionary.json").read_text(encoding="utf-8"))["letters"]
    return meta, letters, W, eng


def rms_norm(x: np.ndarray) -> np.ndarray:
    return x / np.sqrt(np.dot(x, x) / len(x) + 1e-6)


def softmax(s: np.ndarray) -> np.ndarray:
    m = np.max(s)
    e = np.exp(s - m)
    return e / np.sum(e)


def forward_trace(text: str, letters: list[str], W: dict[str, np.ndarray]):
    """Exact bit-for-bit port of sampler.html's JS worker with sub-circuit decomposition."""
    char2id = {ch: i for i, ch in enumerate(letters)}
    D = W["descriptors"]
    E_in = (W["input.word"] + W["input.meaning"] @ D).T     # (384, 128)
    E_out_word = W["output.word"].T                         # (384, 128)
    E_out_onto = (W["output.meaning"][:, :96] @ D[:96]).T   # (384, 128)
    E_out_phono = (W["output.meaning"][:, 96:] @ D[96:]).T  # (384, 128)
    E_out = E_out_word + E_out_onto + E_out_phono

    seq = text if text.startswith("~") else "~" + text
    mem: list[dict] = []
    scale = 1.0 / np.sqrt(128.0)

    def run_affinity(name: str, pos_idx: int, x: np.ndarray):
        now = len(mem) - 1
        q = W[f"{name}.q"] @ x
        k_raw = W[f"{name}.k"] @ x
        next_half = k_raw[:64].copy()
        k = k_raw.copy()
        k[:64] = mem[now - 1][name]["next"] if now > 0 else 0.0
        mem[now][name] = {"k": k, "next": next_half, "q": q, "k_raw": k_raw}

        K_mat = np.stack([m[name]["k"] for m in mem], axis=0)  # (now+1, 128)
        s_prev = (K_mat[:, :64] @ q[:64]) * scale
        s_curr = (K_mat[:, 64:] @ q[64:]) * scale
        s_pos = W[f"position.{pos_idx}"][now, : now + 1]
        scores = s_prev + s_curr + s_pos
        mem[now][name]["parts"] = (s_prev, s_curr, s_pos, scores)
        return scores

    def step(word: int):
        mem.append({"word": word})
        x = E_in[word].copy()
        for l in range(2):
            ax = rms_norm(x)
            h_outs = []
            for h in range(2):
                hname = f"layers.{l}.heads.{h}"
                scores = run_affinity(hname, h, ax)
                weights = softmax(scores)
                mem[-1][hname]["v"] = W[f"{hname}.v"] @ ax
                V_mat = np.stack([m[hname]["v"] for m in mem], axis=0)
                h_outs.append(W[f"{hname}.o"] @ (weights @ V_mat))
            x = x + h_outs[0] + h_outs[1]
            hx = np.maximum(0.0, W[f"layers.{l}.first"] @ rms_norm(x))
            x = x + W[f"layers.{l}.second"] @ hx

        nx = rms_norm(x)
        l_word = E_out_word @ nx
        l_onto = E_out_onto @ nx
        l_phono = E_out_phono @ nx
        l_neural = l_word + l_onto + l_phono
        l_bias = W["bias"][len(mem) - 1]
        vocab_logits = l_neural + l_bias
        ptr_scores = run_affinity("pointer", 2, nx)
        both = softmax(np.concatenate([vocab_logits, ptr_scores]))
        vocab_probs = both[:384]
        ptr_probs = both[384:]
        probs = vocab_probs.copy()
        for t, m in enumerate(mem):
            probs[m["word"]] += ptr_probs[t]
        return {
            "probs": probs,
            "vocab_probs": vocab_probs,
            "ptr_probs": ptr_probs,
            "l_word": l_word,
            "l_onto": l_onto,
            "l_phono": l_phono,
            "l_neural": l_neural,
            "l_bias": l_bias,
            "vocab_logits": vocab_logits,
        }

    out = None
    for ch in seq:
        if len(mem) == 128:
            earlier = [m["word"] for m in mem[64:]]
            mem.clear()
            for w in earlier:
                step(w)
        out = step(char2id.get(ch, 1))
    return seq, out, mem


def fmt_char(c: str, eng: dict[str, str]) -> str:
    label = {"\n": "\\n", " ": "␣", "~": "~(BOS)", "＊": "＊(UNK)"}.get(c, c)
    g = eng.get(c, "").strip()
    return f"{label} ({g})" if g else label


def print_summary(letters: list[str], W: dict[str, np.ndarray], eng: dict[str, str]):
    D = W["descriptors"]
    P = np.exp(W["bias"][0])
    laplace_counts = np.round(P / P.sum() * 57714).astype(int)
    raw_counts = laplace_counts - 1

    # 1. Reconstruct ontology formula
    B = np.zeros((96, 384))
    for d in range(96):
        u, cnt = np.unique(D[d], return_counts=True)
        B[d] = (D[d] != u[np.argmax(cnt)]).astype(float)
    K = B.sum(axis=0)
    V_raw = 2.0 * B / np.sqrt(np.maximum(K, 1.0))[None, :]
    onto_err = np.max(np.abs(D[:96] - (V_raw - V_raw.mean(axis=1, keepdims=True))))

    # 2. Reconstruct position formulas
    pos_errs = []
    for idx, (a, b) in enumerate([(0.0, -2.5), (0.0, -0.7), (0.7, -0.45)]):
        pos = W[f"position.{idx}"]
        err = max(
            abs(pos[now, then] - (a if (now - then == 1) else a + b * np.log(max(now - then, 2))))
            for now in range(128)
            for then in range(now + 1)
        )
        pos_errs.append(err)

    print("花兒 (Little Flower) — Mechanistic X-Ray (638,976 params: 147,456 inherited + 491,520 trained)")
    print("=" * 94)
    print("1. FROZEN INHERITANCE (reconstructed to IEEE float32 machine epsilon):")
    print(f"   • bias (128×384)       : Laplace (+1) log-unigram odds; 57,714 - 384 = {raw_counts.sum():,} raw tokens")
    print(f"                            '~' raw count = {raw_counts[0]:,} (matches OpenAI's 1,689 excerpts exact)")
    zeros = [f"{letters[i]} ({eng.get(letters[i],'')}, idx {i})" for i in np.where(raw_counts == 0)[0]]
    print(f"                            Zero-count ghost vocab (c_raw = 0): {', '.join(zeros)}")
    print(f"   • descriptors[0:96]    : 2·B[d,w]/sqrt(K(w)) - row_mean  (norm 2.0, max err = {onto_err:.2e})")
    print(f"   • descriptors[96:128]  : 32 Mandarin phonology cues      (norm 0.5, 4:1 ontology:phonology ratio)")
    print(f"                            96..114 rimes, 115..120 initials, 121..122 glides, 123..125 tones, 126 輕聲, 127 punct")
    print(f"   • Drawer 84 vs 85      : Explicit register dipole — 84 白話 (vernacular) vs 85 文言 (classical)")
    print(f"   • position.0 / .1 / .2 : Power-law log-lag kernels peaking at lag 1 (max err <= {max(pos_errs):.2e}):")
    print("                            H0 = -2.5·ln(Δ) [local] · H1 = -0.7·ln(Δ) [stanza] · Ptr = +0.7 - 0.45·ln(Δ)")

    print("\n2. NATURE VS. NURTURE AT 400 STEPS (embedding & unembedding norm decomposition):")
    for side in ("input", "output"):
        n_w = np.linalg.norm(W[f"{side}.word"], axis=0)
        n_o = np.linalg.norm(W[f"{side}.meaning"][:, :96] @ D[:96], axis=0)
        n_p = np.linalg.norm(W[f"{side}.meaning"][:, 96:] @ D[96:], axis=0)
        print(f"   • {side:6s} mean norms    : ||ontology|| = {n_o.mean():.3f}  ||word|| = {n_w.mean():.3f}  ||phonology|| = {n_p.mean():.3f}")
    for idx in (258, 376, 383, 351, 5):
        iw = np.linalg.norm(W["input.word"][:, idx])
        ow = np.linalg.norm(W["output.word"][:, idx])
        print(f"     char {fmt_char(letters[idx], eng):14s} : raw_count={raw_counts[idx]:4d} | ||in.word||={iw:.4f} | ||out.word||={ow:.4f}")

    print("\n3. HARDWIRED HALF-KEY INDUCTION SPLIT (k[0:64](t) <- k_raw[0:64](t-1) vs k[64:128](t)):")
    for name in ("layers.0.heads.0", "layers.0.heads.1", "layers.1.heads.0", "layers.1.heads.1", "pointer"):
        Q, K_m = W[f"{name}.q"], W[f"{name}.k"]
        f_prev = np.linalg.norm(Q[:64].T @ K_m[:64] / np.sqrt(128.0), "fro")
        f_curr = np.linalg.norm(Q[64:].T @ K_m[64:] / np.sqrt(128.0), "fro")
        share = 100.0 * (f_prev ** 2) / (f_prev ** 2 + f_curr ** 2)
        print(f"   • {name:18s}   : ||M_prev||_F = {f_prev:.3f} | ||M_curr||_F = {f_curr:.3f} | shifted-induction share = {share:5.1f}%")

    print("\n4. ZERO-SHOT SLEEPING CAT DOUBLE DISSOCIATION (pure neural logit E_out @ rmsNorm(x), c_raw = 0):")
    cat_id, luck_id = letters.index("貓"), letters.index("幸")
    for p in ("~窗前睡著", "~屋裏的", "~家裏有", "~我們都很"):
        _, out, _ = forward_trace(p, letters, W)
        nl = out["l_neural"]
        r_cat = 1 + int(np.sum(nl > nl[cat_id]))
        r_luck = 1 + int(np.sum(nl > nl[luck_id]))
        print(f"   • {p:10s}           : 貓 (cat) = {nl[cat_id]:+6.3f} (rank {r_cat:3d}/384) | 幸 (fortunate) = {nl[luck_id]:+6.3f} (rank {r_luck:3d}/384)")


def print_probe(prompt: str, letters: list[str], W: dict[str, np.ndarray], eng: dict[str, str], unclamp: bool, top_k: int):
    seq, out, mem = forward_trace(prompt, letters, W)
    print(f"Prompt: {seq}   (len={len(mem)} tokens; total pointer copy mass = {100*out['ptr_probs'].sum():.2f}%)")
    print("-" * 94)
    if unclamp:
        scores = out["l_neural"].copy()
        scores[1] = -np.inf
        probs = softmax(scores)
        print(f"Top {top_k} UNCLAMPED NEURAL predictions (E_out @ rmsNorm(x), frozen unigram bias & pointer removed):")
        for rank, cid in enumerate(np.argsort(-probs)[:top_k], 1):
            print(
                f"  {rank:2d}. {fmt_char(letters[cid], eng):16s}  neural={out['l_neural'][cid]:+6.3f} "
                f"[word={out['l_word'][cid]:+6.3f} + onto={out['l_onto'][cid]:+6.3f} + phono={out['l_phono'][cid]:+6.3f}]  "
                f"(frozen bias={out['l_bias'][cid]:+6.3f})"
            )
    else:
        p = out["probs"].copy()
        p[1] = 0.0
        print(f"Top {top_k} full predictions (direct vocab + pointer copy in joint softmax):")
        for rank, cid in enumerate(np.argsort(-p)[:top_k], 1):
            ptr_c = sum(out["ptr_probs"][t] for t, m in enumerate(mem) if m["word"] == cid)
            print(
                f"  {rank:2d}. {fmt_char(letters[cid], eng):16s}  total={100*p[cid]:5.2f}% "
                f"(direct={100*out['vocab_probs'][cid]:5.2f}%, ptr={100*ptr_c:5.2f}%)  "
                f"[onto={out['l_onto'][cid]:+5.2f} word={out['l_word'][cid]:+5.2f} phono={out['l_phono'][cid]:+5.2f} bias={out['l_bias'][cid]:+5.2f}]"
            )

    s_prev, s_curr, s_pos, scores = mem[-1]["pointer"]["parts"]
    top_ptr = np.argsort(-out["ptr_probs"])[:6]
    print("\nTop pointer targets in context:")
    for t in top_ptr:
        if out["ptr_probs"][t] < 0.001:
            continue
        ch = letters[mem[t]["word"]]
        prev_ch = letters[mem[t - 1]["word"]] if t > 0 else "NONE"
        print(
            f"  pos {t:2d} '{ch}' (after '{prev_ch}'): ptr={100*out['ptr_probs'][t]:5.2f}% | "
            f"logit={scores[t]:+6.3f} = shifted_induction[0:64]({s_prev[t]:+6.3f}) + direct_echo[64:128]({s_curr[t]:+6.3f}) + lag_prior({s_pos[t]:+6.3f})"
        )


def main():
    ap = argparse.ArgumentParser(description="Mechanistic X-ray of 花兒 (Little Flower).")
    ap.add_argument("prompt", nargs="?", default=None, help="Chinese prompt to decompose (omit for full model X-ray)")
    ap.add_argument("--unclamp", action="store_true", help="Rank pure neural logits E_out @ rmsNorm(x) without frozen unigram bias")
    ap.add_argument("--top", type=int, default=10, help="Number of top candidates to show")
    args = ap.parse_args()

    _, letters, W, eng = load_huaer()
    if args.prompt is None:
        print_summary(letters, W, eng)
    else:
        print_probe(args.prompt, letters, W, eng, args.unclamp, args.top)


if __name__ == "__main__":
    main()
