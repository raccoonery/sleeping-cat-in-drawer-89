#!/usr/bin/env python3
"""First spectroscopic scan of 花兒 (Little Flower, 638,976 params)."""
import base64, json, re
from pathlib import Path
import numpy as np

NURSERY = Path("/home/lisa/Documents/raccoon lounge/the nursery")
page = (NURSERY / "sampler.html").read_text(encoding="utf-8")
meta = json.loads(re.search(r"const meta = (\{.*?\});\nconst packed", page, re.S).group(1))
letters = meta["page"]
eng_dict = json.loads((NURSERY / "dictionary.json").read_text(encoding="utf-8"))["letters"]

raw = np.frombuffer(base64.b64decode(re.search(r"const packed = '([^']+)'", page).group(1)), "<f4")
W, o = {}, 0
for n, (r, c) in meta["weights"]:
    W[n] = raw[o : o + r * c].reshape(r, c).astype(np.float64)
    o += r * c

print(f"Total floats unpacked: {o:,} / {raw.size:,}")

# 1. Bias & exact tally check
B0 = W["bias"][0]
bias_row_diff = np.max(np.abs(W["bias"] - B0[None, :]))
print(f"Max diff across 128 rows of bias: {bias_row_diff:.3e}")
P = np.exp(B0)
print(f"sum(exp(bias[0])) = {P.sum():.10f}, exp(bias[0]) * 57714 first 10:", np.round(P[:10] * 57714, 6))
counts = np.round(P / P.sum() * 57714).astype(int)
print("Index 0 (~):", repr(letters[0]), counts[0], "Index 1 (＊):", repr(letters[1]), counts[1])
print("Lowest counts:", [(i, letters[i], eng_dict.get(letters[i], ""), counts[i], B0[i]) for i in np.argsort(counts)[:12]])

# 2. Descriptors: rows 0..95 vs 96..127
D = W["descriptors"]  # (128, 384)
print("\n=== DESCRIPTORS STRUCTURE ===")
for r in [0, 1, 2, 3, 44, 48, 83, 94, 95]:
    v = D[r]
    u, cnt = np.unique(np.round(v, 6), return_counts=True)
    mean_unif = v.mean()
    std_unif = v.std()
    mean_corp = np.sum(v * (counts / counts.sum()))
    std_corp = np.sqrt(np.sum(((v - mean_corp) ** 2) * (counts / counts.sum())))
    print(f"Row {r:2d}: unique={list(zip(u, cnt))} | unif(mu={mean_unif:+.4f}, sd={std_unif:.4f}) | corp(mu={mean_corp:+.4f}, sd={std_corp:.4f})")

# Mystery Drawer 83 ("I don't know what this one is")
v83 = D[83]
u83, c83 = np.unique(v83, return_counts=True)
bg83 = u83[np.argmax(c83)]
mem83 = [i for i in range(384) if v83[i] != bg83]
print("\nDrawer 83 members:", [(letters[i], eng_dict.get(letters[i], ""), counts[i], float(v83[i])) for i in mem83])

# Check all 128 rows of descriptors: how many unique values per row?
print("\n=== DESCRIPTORS ROWS 96..127 (PHONOLOGY) ===")
for r in range(96, 128):
    v = D[r]
    u = np.unique(np.round(v, 5))
    # top positive and top negative chars
    top_pos = "".join(letters[i] for i in np.argsort(-v)[:10])
    top_neg = "".join(letters[i] for i in np.argsort(v)[:10])
    print(f"Row {r:3d}: n_uniq={len(u):3d} min={v.min():+.3f} max={v.max():+.3f} mu_u={v.mean():+.3f} mu_c={np.sum(v*(counts/counts.sum())):+.3f} | +:{top_pos} | -:{top_neg}")

# 3. Position tables (position.0, position.1, position.2)
print("\n=== POSITION TABLES (0 = head 0, 1 = head 1, 2 = pointer) ===")
for idx in range(3):
    pos = W[f"position.{idx}"]  # (128, 128)
    # Check causal mask (then > now) and Toeplitz structure (depends only on lag = now - then)
    upper = pos[np.triu_indices(128, k=1)]
    print(f"position.{idx}: upper-triangle (future) min/max = {upper.min()}, {upper.max()}")
    lags = []
    toeplitz_err = 0.0
    for lag in range(16):
        vals = [pos[now, now - lag] for now in range(lag, 128)]
        toeplitz_err = max(toeplitz_err, np.max(vals) - np.min(vals))
        lags.append(round(float(vals[0]), 4))
    print(f"  toeplitz max err = {toeplitz_err:.3e} | lags 0..15 (now-then): {lags}")

# 4. Input & Output Embedding Decomposition: word vs meaning(onto 0..95) vs meaning(phono 96..127)
print("\n=== EMBEDDING DECOMPOSITION (NATURE VS NURTURE) ===")
for side in ["input", "output"]:
    Ww = W[f"{side}.word"]       # (128, 384)
    Wm = W[f"{side}.meaning"]    # (128, 128)
    E_onto = Wm[:, :96] @ D[:96, :]    # (128, 384)
    E_phono = Wm[:, 96:] @ D[96:, :]   # (128, 384)
    E_mean = E_onto + E_phono
    E_tot = Ww + E_mean

    n_word = np.linalg.norm(Ww, axis=0)
    n_onto = np.linalg.norm(E_onto, axis=0)
    n_phono = np.linalg.norm(E_phono, axis=0)
    n_tot = np.linalg.norm(E_tot, axis=0)
    p_weights = counts / counts.sum()

    print(f"[{side.upper()}] vocab-mean norms: ||word||={n_word.mean():.3f}, ||onto||={n_onto.mean():.3f}, ||phono||={n_phono.mean():.3f}, ||total||={n_tot.mean():.3f}")
    print(f"[{side.upper()}] corpus-weighted norms: ||word||={np.sum(n_word*p_weights):.3f}, ||onto||={np.sum(n_onto*p_weights):.3f}, ||phono||={np.sum(n_phono*p_weights):.3f}, ||total||={np.sum(n_tot*p_weights):.3f}")
    # Check by frequency quartiles
    for label, mask in [("rare (count<=10)", counts <= 10), ("mid (11..100)", (counts > 10) & (counts <= 100)), ("freq (>100)", counts > 100)]:
        print(f"  {label:18s} (n={mask.sum():3d}): ||word||={n_word[mask].mean():.3f}, ||onto||={n_onto[mask].mean():.3f}, ||phono||={n_phono[mask].mean():.3f}")

    # Which descriptor rows have largest column norm in Wm (weighted by row std of D)?
    d_std = D.std(axis=1)
    col_impact = np.linalg.norm(Wm, axis=0) * d_std
    top_d = np.argsort(-col_impact)[:12]
    print(f"  Top descriptor rows wired into {side}.meaning (||Wm[:,d]||*std(D[d])):", [(int(d), round(float(col_impact[d]), 3)) for d in top_d])

# 5. Affinity Split: [0:64] (previous-token / bigram induction) vs [64:128] (current-token / direct)
print("\n=== AFFINITY HALF-KEY SPLIT: [0:64] PREV-TOKEN INDUCTION vs [64:128] CURR-TOKEN ===")
aff_names = ["layers.0.heads.0", "layers.0.heads.1", "layers.1.heads.0", "layers.1.heads.1", "pointer"]
for name in aff_names:
    Q = W[f"{name}.q"]
    K = W[f"{name}.k"]
    Q_prev, K_prev = Q[:64, :], K[:64, :]
    Q_curr, K_curr = Q[64:, :], K[64:, :]
    M_prev = Q_prev.T @ K_prev / np.sqrt(128)
    M_curr = Q_curr.T @ K_curr / np.sqrt(128)
    f_prev = np.linalg.norm(M_prev, "fro")
    f_curr = np.linalg.norm(M_curr, "fro")
    s_prev = np.linalg.norm(M_prev, 2)
    s_curr = np.linalg.norm(M_curr, 2)
    share_prev = (f_prev ** 2) / (f_prev ** 2 + f_curr ** 2)
    print(f"{name:18s}: ||M_prev||_F={f_prev:.3f} (s1={s_prev:.3f}) | ||M_curr||_F={f_curr:.3f} (s1={s_curr:.3f}) | prev(induction) energy share = {100*share_prev:5.1f}%")
