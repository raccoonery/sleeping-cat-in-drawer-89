#!/usr/bin/env python3
"""Test:
1. ABCB 4-line quatrain rhyme & what phonology D[96:128] actually drives in 花兒 at 400 steps!
2. Pure neural logit (E_out @ norm_x, before unigram prior W['bias']) for the ghost tokens 貓 (cat, raw count 0) & 幸 (luck, raw count 0), and for 橋 (Bridge, raw count 11)!
3. Register dipole check: Drawer 84 (Vernacular 白話) vs Drawer 85 (Classical 文言) in live generation!
4. Full 1,689-poem reconstruction / Monte Carlo self-corpus check: sample 200 poems from 花兒 and measure pointer share, induction vs echo share, ontology vs word share, and register!
"""
import base64, json, re
from pathlib import Path
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from huaer_live_dynamics import HuaerModel, W, D, letters, char2id, eng, dom_rime, rime_names

m_full = HuaerModel(W)
m_nophono = HuaerModel(W, ablate={"no_phono"})
m_noonto = HuaerModel(W, ablate={"no_onto"})
m_noptr = HuaerModel(W, ablate={"no_pointer"})

# 1. ABCB 4-line quatrain rhyme test + local phonology affinity check!
print("=== 1. ABCB QUATRAIN RHYME & PHONOLOGY CIRCUIT CHECK ===")
quatrain_frames = [
    ("~春夜風微涼，\n明月照花{x}。\n今夜我不睡，\n聽見你來", [("香", 109), ("開", 103), ("紅", 112), ("落", 97), ("少", 113)]),
    ("~一年又一年，\n我在橋上{x}。\n春風吹過水，\n明月還未", [("等", 110), ("看", 105), ("走", 114), ("唱", 109), ("笑", 113), ("來", 103)]),
    ("~昨日夢見你，\n花落滿衣{x}。\n今夜再相逢，\n與你共白", [("裳" if "裳" in char2id else "袖", 114), ("香", 109), ("紅", 112), ("飛", 104), ("冷", 110)]),
]
for template, probes in quatrain_frames:
    lifts = []
    outs = []
    for ch_x, r_id in probes:
        pf, _ = m_full.run(template.format(x=ch_x))
        pnp, _ = m_nophono.run(template.format(x=ch_x))
        outs.append((ch_x, r_id, pf["probs"], pnp["probs"]))
    for i, (ch_x, r_id, pr, pr_np) in enumerate(outs):
        x_id = char2id[ch_x]
        sm = sum(pr[c] for c, dr in dom_rime.items() if dr == r_id and c != x_id)
        om = np.mean([sum(pr2[c] for c, dr in dom_rime.items() if dr == r_id and c != x_id) for j, (_, _, pr2, _) in enumerate(outs) if j != i])
        snp = sum(pr_np[c] for c, dr in dom_rime.items() if dr == r_id and c != x_id)
        lifts.append(f"{ch_x}({rime_names[r_id]}): {100*sm:.2f}% vs {100*om:.2f}% ({sm/max(om,1e-9):.2f}x, no_phono={100*snp:.2f}%)")
    print("  Quatrain:", " | ".join(lifts))

# What DOES ablating phonology (no_phono) vs ontology (no_onto) vs word (no_in_word+no_out_word) change in KL divergence across 100 generated poems?!
print("\n=== 2. GLOBAL ABLATION IMPACT ACROSS 50 SAMPLED POEMS (SEED 1000..1049) ===")
def sample_poem(seed=1000, max_len=48, temp=0.7):
    # Match JS Mulberry32 generator!
    s = seed & 0xFFFFFFFF
    def rand():
        nonlocal s
        s = (s + 0x6D2B79F5) & 0xFFFFFFFF
        z = ((s ^ (s >> 15)) * (1 | s)) & 0xFFFFFFFF
        z ^= (z + (((z ^ (z >> 7)) * (61 | z)) & 0xFFFFFFFF)) & 0xFFFFFFFF
        return ((z ^ (z >> 14)) & 0xFFFFFFFF) / 4294967296.0

    seq = "~"
    for _ in range(max_len):
        res, _ = m_full.run(seq)
        lp = np.log(np.maximum(res["probs"], 1e-30))
        lp[1] = -np.inf  # exclude '＊'
        mx = np.max(lp)
        pr = np.exp((lp - mx) / temp)
        tot = pr.sum()
        draw = rand() * tot
        chosen = int(np.argmax(lp))
        for idx_c, p_val in enumerate(pr):
            draw -= p_val
            if draw < 0:
                chosen = idx_c
                break
        ch = letters[chosen]
        if ch == "~":
            break
        seq += ch
    return seq

poems = [sample_poem(1000 + k, max_len=40) for k in range(30)]
print("Sampled poems check (seed 1000, 1001):")
print("  1000:", repr(poems[0]))
print("  1001:", repr(poems[1]))

models = {
    "no_onto (drop D[0:96])": HuaerModel(W, ablate={"no_onto"}),
    "no_phono (drop D[96:128])": HuaerModel(W, ablate={"no_phono"}),
    "no_word (drop in/out.word)": HuaerModel(W, ablate={"no_in_word", "no_out_word"}),
    "no_pointer": HuaerModel(W, ablate={"no_pointer"}),
    "no_prev_half (drop [0:64] induction)": HuaerModel(W, ablate={"no_prev_half"}),
    "no_curr_half (drop [64:128] direct)": HuaerModel(W, ablate={"no_curr_half"}),
}

kl_sums = {k: [] for k in models}
ptr_masses = []
ptr_ind_shares = []
phono_max_diffs = []

for pm in poems:
    if len(pm) < 4:
        continue
    # Step through prefixes
    for t in range(2, len(pm)):
        pref = pm[:t]
        rf, memf = m_full.run(pref)
        pf = np.maximum(rf["probs"], 1e-15)
        pf[1] = 0.0; pf /= pf.sum()
        ptr_masses.append(rf["ptr_probs"].sum())
        sp, sc, spos, _ = memf[-1]["pointer"]["parts"]
        # Weighted average of sp vs sc under pointer distribution
        pw = rf["ptr_probs"] / max(rf["ptr_probs"].sum(), 1e-12)
        ptr_ind_shares.append((np.sum(pw * np.abs(sp)), np.sum(pw * np.abs(sc))))

        for mname, mod in models.items():
            rm, _ = mod.run(pref)
            pm_dist = np.maximum(rm["probs"], 1e-15)
            pm_dist[1] = 0.0; pm_dist /= pm_dist.sum()
            kl = float(np.sum(pf * np.log(pf / pm_dist)))
            kl_sums[mname].append(kl)
            if "no_phono" in mname and kl > 0.08:
                top_f = letters[int(np.argmax(pf))]
                top_m = letters[int(np.argmax(pm_dist))]
                phono_max_diffs.append((kl, pref, top_f, float(pf[char2id[top_f]]), top_m, float(pf[char2id[top_m]])))

print(f"Total token positions evaluated: {len(ptr_masses)}")
print(f"Mean pointer probability mass during free generation: {100*np.mean(ptr_masses):.2f}% (median {100*np.median(ptr_masses):.2f}%, 90th pct {100*np.percentile(ptr_masses, 90):.2f}%)")
ind_arr = np.array(ptr_ind_shares)
print(f"Pointer active score magnitude: mean |prev_induction [0:64]| = {ind_arr[:,0].mean():.3f} vs |curr_echo [64:128]| = {ind_arr[:,1].mean():.3f}")
for mname, kls in kl_sums.items():
    print(f"  KL(full || {mname:36s}): mean = {np.mean(kls):.4f} nats | median = {np.median(kls):.4f} | p95 = {np.percentile(kls, 95):.4f}")

print("\nWhere phonology (D[96:128]) matters most in live generation:")
for kl, pref, tf, pf_v, tm, pm_v in sorted(phono_max_diffs, reverse=True)[:8]:
    print(f"  KL={kl:.3f} after {repr(pref[-14:])}: full->{tf}({100*pf_v:.1f}%), no_phono->{tm}")

# 3. Pure Neural Logit (E_out @ norm_x, removing W['bias'] unigram handicap) for Ghost Cat 貓 (258), Luck 幸 (376), Bridge 橋 (351)!
print("\n=== 3. PURE NEURAL LOGIT (WITHOUT UNIGRAM BIAS HANDICAP) FOR 貓, 幸, 橋 ===")
cat_id, luck_id, bridge_id = char2id["貓"], char2id["幸"], char2id["橋"]
for prompt in ["~家裏有", "~門前有小", "~窗前睡著", "~屋裏的", "~我們都很", "~站在", "~河上的"]:
    rf, _ = m_full.run(prompt)
    neural = m_full.E_out @ rf["norm_x"]  # pure learned projection without W['bias']!
    cat_rank = 1 + int(np.sum(neural > neural[cat_id]))
    luck_rank = 1 + int(np.sum(neural > neural[luck_id]))
    bridge_rank = 1 + int(np.sum(neural > neural[bridge_id]))
    top5_neural = "".join(letters[i] for i in np.argsort(-neural)[:8])
    print(f"  {prompt:12s}: neural top=[{top5_neural}] | 貓 neural={neural[cat_id]:+.3f} (rank {cat_rank:3d}/384) | 幸={neural[luck_id]:+.3f} (rank {luck_rank:3d}) | 橋={neural[bridge_id]:+.3f} (rank {bridge_rank:3d})")

# 4. Register Dipole Test: Drawer 84 (Vernacular 白話) vs Drawer 85 (Classical 文言)
print("\n=== 4. REGISTER DIPOLE TEST: VERNACULAR (DRAWER 84) vs CLASSICAL (DRAWER 85) ===")
d84_ids = [i for i in range(384) if D[84, i] > 0]
d85_ids = [i for i in range(384) if D[85, i] > 0]
for label, p_str in [
    ("Classical prompt 1", "~昔日君與吾，未曾忘"),
    ("Vernacular prompt 1", "~昨天你和我，沒有忘"),
    ("Classical prompt 2", "~今夕何夕兮，汝亦知"),
    ("Vernacular prompt 2", "~今天晚上呢，你也知"),
]:
    rf, _ = m_full.run(p_str)
    m84 = sum(rf["probs"][i] for i in d84_ids)
    m85 = sum(rf["probs"][i] for i in d85_ids)
    print(f"  {label:20s} ({p_str}): P(Drawer 84 白話)={100*m84:5.2f}% | P(Drawer 85 文言)={100*m85:5.2f}% | ratio 85/84 = {m85/max(m84,1e-9):.3f}")
