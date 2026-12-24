#!/usr/bin/env python3
"""Deep mechanistic X-ray of 花兒's frozen preprocessor and 491,520 trained weights."""
import base64, json, re
from pathlib import Path
import numpy as np

NURSERY = Path("/home/lisa/Documents/raccoon lounge/the nursery")
page = (NURSERY / "sampler.html").read_text(encoding="utf-8")
meta = json.loads(re.search(r"const meta = (\{.*?\});\nconst packed", page, re.S).group(1))
letters = meta["page"]
eng = json.loads((NURSERY / "dictionary.json").read_text(encoding="utf-8"))["letters"]

raw = np.frombuffer(base64.b64decode(re.search(r"const packed = '([^']+)'", page).group(1)), "<f4")
W, o = {}, 0
for n, (r, c) in meta["weights"]:
    W[n] = raw[o : o + r * c].reshape(r, c).astype(np.float64)
    o += r * c

D = W["descriptors"]
P = np.exp(W["bias"][0])
counts_laplace = np.round(P / P.sum() * 57714).astype(int)
counts_raw = counts_laplace - 1

# 1. Verify exact analytical formulas of frozen tables
print("=== 1. EXACT FORMULAS OF FROZEN TABLES ===")
# 1a. Descriptors[0:96]: binary membership B (96 x 384)
B = np.zeros((96, 384), dtype=np.float64)
for d in range(96):
    v = D[d]
    u, cnt = np.unique(v, return_counts=True)
    bg = u[np.argmax(cnt)]
    B[d] = (v != bg).astype(np.float64)

K_drawers = B.sum(axis=0)  # number of drawers per character
print(f"Drawers per char: min={K_drawers.min()}, max={K_drawers.max()}, median={np.median(K_drawers)}")
zero_drawer_chars = [letters[i] for i in range(384) if K_drawers[i] == 0]
print(f"Chars in 0 drawers: {zero_drawer_chars}")
most_drawer_chars = [(letters[i], eng.get(letters[i], ""), int(K_drawers[i])) for i in np.argsort(-K_drawers)[:10]]
print(f"Chars in most drawers: {most_drawer_chars}")

# Test formula: V_raw[d, w] = 2 * B[d, w] / sqrt(max(K[w], 1)) ; D_recon[d, :] = V_raw[d, :] - mean_w(V_raw[d, :])
V_raw = 2.0 * B / np.sqrt(np.maximum(K_drawers, 1.0))[None, :]
D_recon = V_raw - V_raw.mean(axis=1, keepdims=True)
max_err_96 = np.max(np.abs(D[:96] - D_recon))
print(f"Max error of D[0:96] vs (2*B/sqrt(K) - row_mean): {max_err_96:.3e}")

# Check column norms of D[96:128] too!
phono_raw = D[96:] + 0.0  # already zero-mean per row!
phono_col_norms = np.linalg.norm(D[96:], axis=0)
onto_col_norms = np.linalg.norm(D[:96], axis=0)
tot_col_norms = np.linalg.norm(D, axis=0)
print(f"||D[0:96][:,w]|| min/mean/max: {onto_col_norms.min():.3f} / {onto_col_norms.mean():.3f} / {onto_col_norms.max():.3f}")
print(f"||D[96:128][:,w]|| min/mean/max: {phono_col_norms.min():.3f} / {phono_col_norms.mean():.3f} / {phono_col_norms.max():.3f}")
# Wait: what if we recover uncentered D[96:128] by checking the most common minimum value per row (e.g. punctuation '~', '。')?
punct_idx = 0  # '~'
phono_uncentered = D[96:] - D[96:, [punct_idx]]  # subtract '~' baseline for rows 96..126!
print("Uncentered phonology norms (rows 96..126) for normal chars vs punct:")
p_norms_96_126 = np.linalg.norm(phono_uncentered[:31], axis=0)
print("  sample chars (我, 你, 愛, 貓, 橋, 。, ~):", [(letters[i], round(float(p_norms_96_126[i]), 4)) for i in [3, 4, 5, 258, 351, 2, 0]])

# 1b. Position tables exact check
for idx, (a, b) in enumerate([(0.0, -2.5), (0.0, -0.7), (0.7, -0.45)]):
    pos = W[f"position.{idx}"]
    err = 0.0
    for now in range(128):
        for then in range(now + 1):
            lag = now - then
            eff_lag = 2 if lag == 0 else lag
            pred = a if eff_lag == 1 else a + b * np.log(eff_lag)
            err = max(err, abs(pos[now, then] - pred))
    print(f"position.{idx} max error vs ({a} + {b}*ln(max_lag_0->2)): {err:.3e}")

# 2. Check Drawers 80..87 to solve Drawer 83 cleanly
print("\n=== 2. DRAWERS 80..87 COMPARISON ===")
for d in range(80, 88):
    mems = [letters[i] for i in range(384) if B[d, i] > 0]
    print(f"Drawer {d:2d} (n={len(mems):2d}): {''.join(mems)}")

# 3. Phonology rows 115..127 detailed check
print("\n=== 3. PHONOLOGY ROWS 115..127 DETAILED ===")
for r in range(115, 128):
    v = D[r] - D[r, 0] if r < 127 else D[r] - D[r, 3]
    u_vals = np.unique(np.round(v, 3))
    pos_chars = "".join(letters[i] for i in np.argsort(-v)[:18] if abs(v[i]) > 0.05)
    neg_chars = "".join(letters[i] for i in np.argsort(v)[:18] if v[i] < -0.05)
    print(f"Row {r:3d}: uniq_approx={u_vals[:8]} | +:{pos_chars} | -:{neg_chars}")

# 4. Zero-count tokens ('貓' idx 258, '幸' idx 376): can 花兒 generate or respond to '貓' purely via descriptors?
print("\n=== 4. ZERO-COUNT GHOST TOKENS ('貓' & '幸') ===")
# Build exact Python port of 花兒's forward pass!
def rms_norm(x):
    return x / np.sqrt(np.mean(x * x) + 1e-6)

E_in = W["input.word"] + W["input.meaning"] @ D   # (128, 384)
E_out = W["output.word"] + W["output.meaning"] @ D # (128, 384)

# Closest neighbors of '貓' in E_in and E_out!
for label, E in [("E_in (full)", E_in), ("E_in (meaning only)", W["input.meaning"] @ D), ("E_out (full)", E_out)]:
    En = E / np.linalg.norm(E, axis=0, keepdims=True)
    sims = En.T @ En[:, 258]  # '貓'
    top_n = [f"{letters[i]}({sims[i]:.3f})" for i in np.argsort(-sims)[1:11]]
    print(f"Nearest neighbors of 貓 in {label:20s}: {' '.join(top_n)}")

# Nearest neighbors of '橋' (Bridge, idx 351)!
for label, E in [("E_in (full)", E_in), ("E_in (word only)", W["input.word"]), ("E_out (full)", E_out), ("E_out (word only)", W["output.word"])]:
    En = E / np.linalg.norm(E, axis=0, keepdims=True)
    sims = En.T @ En[:, 351]  # '橋'
    top_n = [f"{letters[i]}({sims[i]:.3f})" for i in np.argsort(-sims)[1:11]]
    print(f"Nearest neighbors of 橋 in {label:20s}: {' '.join(top_n)}")

# 5. Direct Embedding-to-Unembedding + OV Circuits + FFN Neurons
print("\n=== 5. TRAINED CIRCUIT ANATOMY (HEADS, FFN, POINTER, PHONOLOGY/RHYME) ===")
# Subspace energy of Q, K, V, O on Ontology vs Phonology vs Word!
# Project onto span of E_in_word, E_in_onto, E_in_phono
E_in_w = W["input.word"]
E_in_o = W["input.meaning"][:, :96] @ D[:96]
E_in_p = W["input.meaning"][:, 96:] @ D[96:]

for hname in ["layers.0.heads.0", "layers.0.heads.1", "layers.1.heads.0", "layers.1.heads.1"]:
    V = W[f"{hname}.v"]
    O = W[f"{hname}.o"]
    OV = O @ V  # (128, 128)
    u, s, vt = np.linalg.svd(OV)
    # Effective rank (participation ratio of singular values)
    pr = (s.sum() ** 2) / np.sum(s ** 2)
    # What does OV map E_in to in E_out? (384 x 384 virtual logit matrix: E_out.T @ OV @ rms_norm(E_in))
    En_in = E_in / np.sqrt(np.mean(E_in ** 2, axis=0, keepdims=True) + 1e-6)
    L_ov = E_out.T @ (OV @ En_in)  # (384, 384): L_ov[target, source]
    diag_mean = np.diag(L_ov).mean()
    off_mean = (L_ov.sum() - np.trace(L_ov)) / (384 * 383)
    # Top 5 source->target pairs boosted by OV!
    flat_top = np.argsort(-L_ov.ravel())[:8]
    pairs = [f"{repr(letters[idx%384])[1:-1]}->{repr(letters[idx//384])[1:-1]}({L_ov.ravel()[idx]:+.2f})" for idx in flat_top]
    # Also check diagonal (self-copying in OV!) vs pronoun flip 我<->你
    print(f"{hname}: ||OV||_F={np.linalg.norm(OV):.3f}, s1={s[0]:.3f}, eff_rank={pr:.1f} | self-copy diag={diag_mean:+.3f} (off={off_mean:+.3f}) | 我->我={L_ov[3,3]:+.2f}, 我->你={L_ov[4,3]:+.2f}, 你->我={L_ov[3,4]:+.2f}, 你->你={L_ov[4,4]:+.2f}")
    print(f"   top OV boosts: {' '.join(pairs)}")

# Check Phonology (rhyme/tone!) weight in output.meaning vs input.meaning!
print("\n=== 6. PHONOLOGY / RHYME WIRING IN INPUT vs OUTPUT MEANING ===")
Wm_in_onto, Wm_in_phono = W["input.meaning"][:, :96], W["input.meaning"][:, 96:]
Wm_out_onto, Wm_out_phono = W["output.meaning"][:, :96], W["output.meaning"][:, 96:]
print(f"||input.meaning[:, :96]||_F = {np.linalg.norm(Wm_in_onto):.3f} | ||input.meaning[:, 96:]||_F = {np.linalg.norm(Wm_in_phono):.3f}")
print(f"||output.meaning[:, :96]||_F = {np.linalg.norm(Wm_out_onto):.3f} | ||output.meaning[:, 96:]||_F = {np.linalg.norm(Wm_out_phono):.3f}")
# Top phonology rows wired into input vs output!
d_std = D.std(axis=1)
in_p_imp = np.linalg.norm(W["input.meaning"], axis=0)[96:] * d_std[96:]
out_p_imp = np.linalg.norm(W["output.meaning"], axis=0)[96:] * d_std[96:]
print("Top phonology rows in INPUT:", [(96+int(i), round(float(in_p_imp[i]), 4)) for i in np.argsort(-in_p_imp)[:8]])
print("Top phonology rows in OUTPUT:", [(96+int(i), round(float(out_p_imp[i]), 4)) for i in np.argsort(-out_p_imp)[:8]])

# 7. FFN Neurons (128 in L0, 128 in L1)
print("\n=== 7. THE 256 RELU NEURONS ===")
for l in [0, 1]:
    F1 = W[f"layers.{l}.first"]   # (128, 128) rows are neuron read vectors
    F2 = W[f"layers.{l}.second"]  # (128, 128) cols are neuron write vectors! Wait: transform(second, hidden): result[i] = sum_j hidden[j] * second[i, j]!
    r_norms = np.linalg.norm(F1, axis=1)
    w_norms = np.linalg.norm(F2, axis=0)
    prod = r_norms * w_norms
    # Test neuron activation over all 384 single-char normalized embeddings
    En_in = E_in / np.sqrt(np.mean(E_in ** 2, axis=0, keepdims=True) + 1e-6)
    acts = np.maximum(0, F1 @ En_in)  # (128, 384)
    dead = np.sum(acts.max(axis=1) == 0)
    top_n = np.argsort(-prod)[:6]
    print(f"Layer {l} FFN: dead_on_unigrams={dead}/128 | prod(||f1||*||f2||) min/med/max = {prod.min():.3f}/{np.median(prod):.3f}/{prod.max():.3f}")
    for ni in top_n:
        trig = "".join(repr(letters[c])[1:-1] for c in np.argsort(-acts[ni])[:8])
        # What words does column ni of F2 promote/suppress via E_out?
        w_vec = F2[:, ni]
        logits_n = E_out.T @ w_vec
        prom = "".join(repr(letters[c])[1:-1] for c in np.argsort(-logits_n)[:8])
        supp = "".join(repr(letters[c])[1:-1] for c in np.argsort(logits_n)[:6])
        print(f"  L{l}.N{ni:3d} (gain={prod[ni]:.3f}): fires on [{trig}] -> promotes [{prom}] | suppresses [{supp}]")
