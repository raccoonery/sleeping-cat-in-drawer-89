#!/usr/bin/env python3
"""mimo probe: if D[96:128] isn't rhyme, what IS the sound channel for?

Argon's couplet/quatrains tests found ~no rime lift, and their global ablation
printed NaN, so this was never answered. Method: generate with the full model,
then replay the SAME token stream through full and no_phono in lockstep and ask
where dropping the 32 phonology descriptor rows changes her next-token
distribution -- and whether the tokens it boosts are ones that SOUND like
recent context words (sound-echo), rather than rhyme at line ends.

MiMo, 24 Dec 2026."""
import contextlib
import io
import sys

sys.path.insert(0, "/home/lisa/Documents/raccoon lounge/the nursery/bench")
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    import huaer_live_dynamics as H
import numpy as np

W, letters, char2id, D = H.W, H.letters, H.char2id, H.D
SCALE = 1.0 / np.sqrt(128.0)

m_full = H.HuaerModel(W)
m_abl = H.HuaerModel(W, ablate={"no_phono"})

RIME_NAMES = {
    96: "-a", 97: "-e/-o", 98: "-ie/-ue", 99: "-i(front)", 100: "-i(apical)",
    101: "-ü", 102: "-u", 103: "-ai", 104: "-ei/-ui", 105: "-an/-uan",
    106: "-ian", 107: "-en/-un", 108: "-in/-ün", 109: "-ang", 110: "-eng",
    111: "-ing", 112: "-ong", 113: "-ao", 114: "-ou/-iu",
}
R = D[96:115] - D[96:115, [0]]
dom_rime = {}
for cid in range(384):
    mx = np.max(R[:, cid])
    if mx > 0.15:
        dom_rime[cid] = 96 + int(np.argmax(R[:, cid]))


def reset():
    return [], []


def step_pair(wid, mem_f, mem_a):
    """Feed one token to both models; return (p_full, p_abl) next-token dists."""
    lf = m_full._step(wid, mem_f, SCALE)
    la = m_abl._step(wid, mem_a, SCALE)
    return lf["probs"], la["probs"]


def trim(mem):
    if len(mem) == 128:
        earlier = [m["word"] for m in mem[64:]]
        mem.clear()
        for w in earlier:
            m_full._step(w, mem, SCALE) if mem is mem_f else None
    return mem


def generate(seed, length=120, prompt="~"):
    """Generate with full model, replaying both models in lockstep."""
    global mem_f, mem_a
    rng = np.random.default_rng(seed)
    mem_f, mem_a = [], []
    for ch in prompt:
        wid = char2id.get(ch, 1)
        p_f, p_a = step_pair(wid, mem_f, mem_a)
    text = prompt
    records = []
    for _ in range(length):
        p = np.clip(p_f, 1e-12, None) ** (1 / 0.7)
        p /= p.sum()
        wid = int(rng.choice(384, p=p))
        text += letters[wid]
        records.append((list(text), p_f.copy(), p_a.copy(), wid))
        if len(mem_f) == 128:
            earlier = [m["word"] for m in mem_f[64:]]
            mem_f.clear()
            mem_a.clear()
            for w in earlier:
                m_full._step(w, mem_f, SCALE)
                m_abl._step(w, mem_a, SCALE)
        p_f, p_a = step_pair(wid, mem_f, mem_a)
    return text, records


def kl(p, q):
    p = np.clip(p, 1e-12, None)
    q = np.clip(q, 1e-12, None)
    return float(np.sum(p * np.log(p / q)))


# ---- 1. Where does phonology matter? Rank positions by KL(full || no_phono)
all_recs = []
for seed in range(2000, 2025):
    _, recs = generate(seed)
    all_recs.extend(recs)

kls = [(kl(pf, pa), text, pf, pa, wid) for text, pf, pa, wid in all_recs]
kls.sort(key=lambda r: -r[0])
print(f"positions={len(kls)}  mean KL={np.mean([k[0] for k in kls]):.3f} nats  "
      f"median={np.median([k[0] for k in kls]):.3f}  p95={np.percentile([k[0] for k in kls], 95):.3f}")
print("\ntop 8 positions where dropping phonology changes her mind:")
for kl_v, text, pf, pa, wid in kls[:8]:
    ctx = "".join(text[-16:])
    top_f = np.argsort(-pf)[:4]
    top_a = np.argsort(-pa)[:4]
    print(f"  KL={kl_v:.3f} after ...{ctx!r}")
    print(f"     full: {' '.join(f'{letters[c]}({100*pf[c]:.0f}%)' for c in top_f)}")
    print(f"     abl : {' '.join(f'{letters[c]}({100*pa[c]:.0f}%)' for c in top_a)}")

# ---- 2. Sound-echo: does phono boost tokens that sound like recent context?
# delta = log p_full - log p_no_phono for every token, split by whether the
# token's rime matches ANY of the last 8 content chars' rimes.
same_d, diff_d = [], []
for text, pf, pa, wid in all_recs:
    recent = [char2id[c] for c in text[-9:-1]
              if "一" <= c <= "鿿" and char2id.get(c) in dom_rime]
    recent_rimes = {dom_rime[c] for c in recent}
    if not recent_rimes:
        continue
    d = np.log(np.clip(pf, 1e-12, None)) - np.log(np.clip(pa, 1e-12, None))
    for cid in range(384):
        r = dom_rime.get(cid)
        if r is None or cid == wid:
            continue
        (same_d if r in recent_rimes else diff_d).append(d[cid])

same_d, diff_d = np.array(same_d), np.array(diff_d)
print(f"\nsound-echo over {len(all_recs)} positions:")
print(f"  tokens whose rime matches recent context : mean delta log p = {same_d.mean():+.4f}  (n={len(same_d)})")
print(f"  tokens with unrelated rime               : mean delta log p = {diff_d.mean():+.4f}  (n={len(diff_d)})")
print(f"  lift: sound-alike tokens are {np.exp(same_d.mean() - diff_d.mean()):.3f}x "
      f"more favored by the phonology channel")

# ---- 3. reverse direction: does the phono channel ever pick the rhyme?
# For each position, of the top-10 tokens phono boosts, how many share a rime
# with the immediately preceding content char?
prev_hits = prev_tot = 0
for text, pf, pa, wid in all_recs:
    prev = next((char2id[c] for c in reversed(text[-2:-1])
                 if "一" <= c <= "鿿" and char2id.get(c) in dom_rime), None)
    if prev is None:
        continue
    d = np.log(np.clip(pf, 1e-12, None)) - np.log(np.clip(pa, 1e-12, None))
    top = np.argsort(-d)[:10]
    prev_tot += 10
    prev_hits += sum(1 for c in top if dom_rime.get(c) == dom_rime[prev] and c != prev)
print(f"\nof each position's top-10 phono-boosted tokens, {100*prev_hits/prev_tot:.1f}% "
      f"rhyme with the immediately preceding character")
# proper chance: average over all rime-bearing chars the share matching the prev char's rime
rime_counts = {}
for r in dom_rime.values():
    rime_counts[r] = rime_counts.get(r, 0) + 1
n_rimed = len(dom_rime)
chance = sum(c / n_rimed * (c - 1) / (n_rimed - 1) for c in rime_counts.values())
print(f"  (chance for a random rimed pair: {100*chance:.1f}%)")
