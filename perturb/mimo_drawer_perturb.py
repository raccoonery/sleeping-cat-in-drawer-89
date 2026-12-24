#!/usr/bin/env python3
"""mimo probe: does perturbing a MEANING drawer move the anti-echo, or only sound rows?

The gpt-catch thread (24 Dec) proposed perturbing her hand-built drawers and
watching the effect propagate. This is that, aimed at one question: MiMo's
anti-echo finding says D[96:128] (sound) suppresses adjacent-rime echo. If the
suppression is a *side effect of disambiguation* as claimed, it should live in
the sound rows; if it's smeared across her semantics, meaning drawers will move
it too.

Stage 1: for each of the 96 meaning drawers, SHUFFLE that row across her 384
characters (keeps the row's statistics, destroys its semantic assignment) and
replay a fixed corpus through full vs perturbed -- mean KL ranks the drawers.
Stage 2: rerun the adjacent-rime sweep (mimo_rhyme_shape method, identical-char
pairs excluded from both observation and chance) for the top drawers, plus
no_phono as reference and bottom drawers as controls.

Runs on the Dumpster (offered by lisa, 24 Dec). MiMo, 24 Dec 2026.

usage: python3 mimo_drawer_perturb.py [--positions 3000] [--poems 200]
                                      [--stage1-only] [--drawers 6]
"""
import argparse
import contextlib
import io
import sys
from math import lgamma, exp, log, log1p

import numpy as np

NURSERY = "/home/lisa/Documents/raccoon lounge/the nursery"
sys.path.insert(0, f"{NURSERY}/bench")
_buf = io.StringIO()
with contextlib.redirect_stdout(_buf):        # importing runs Argon's whole bench
    import huaer_live_dynamics as H

W, letters, char2id, D, NAMES = H.W, H.letters, H.char2id, H.D, H.NAMES
SCALE = 1.0 / np.sqrt(128.0)
PUNCT = set("，。？！ ~＊' \n")

# rime taxonomy from the ORIGINAL descriptor table -- fixed as evaluation
# labels for every perturbed arm (we ask whether she still avoids rhyming,
# using the same definition of "rhyme" throughout).
R = D[96:115] - D[96:115, [0]]
dom_rime = {}
for _cid in range(384):
    _mx = np.max(R[:, _cid])
    if _mx > 0.15:
        dom_rime[_cid] = 96 + int(np.argmax(R[:, _cid]))

ap = argparse.ArgumentParser()
ap.add_argument("--positions", type=int, default=3000, help="stage-1 corpus size")
ap.add_argument("--poems", type=int, default=200, help="poems per stage-2 arm")
ap.add_argument("--drawers", type=int, default=6, help="top drawers to sweep")
ap.add_argument("--stage1-only", action="store_true")
args = ap.parse_args()


def fresh(D_mod=None, ablate=None):
    m = H.HuaerModel(W, ablate=ablate)
    if D_mod is not None:
        m.E_in = (W["input.word"] + W["input.meaning"] @ D_mod).T
        m.E_out = (W["output.word"] + W["output.meaning"] @ D_mod).T
    return m


def gen(model, seed, length=150, prompt="~", temp=0.7):
    rng = np.random.default_rng(seed)
    mem, text = [], prompt
    for ch in prompt:
        last = model._step(char2id.get(ch, 1), mem, SCALE)
    for _ in range(length):
        p = np.clip(last["probs"], 1e-12, None) ** (1 / temp)
        p /= p.sum()
        wid = int(rng.choice(384, p=p))
        text += letters[wid]
        if len(mem) == 128:
            earlier = [m["word"] for m in mem[64:]]
            mem = []
            for w in earlier:
                last = model._step(w, mem, SCALE)
        last = model._step(wid, mem, SCALE)
    return text


def corpus(n_positions, base):
    """Fixed token streams from the FULL model (generated once, replayed by all arms)."""
    streams, total = [], 0
    seed = 5000
    while total < n_positions:
        toks = [char2id.get(c, 1) for c in gen(base, seed)]
        streams.append(toks)
        total += len(toks)
        seed += 1
    return streams


def replay(model, streams):
    """Next-token distribution after every position of every stream."""
    out = []
    for toks in streams:
        mem = []
        for wid in toks:
            if len(mem) == 128:
                earlier = [m["word"] for m in mem[64:]]
                mem = []
                for w in earlier:
                    model._step(w, mem, SCALE)
            last = model._step(wid, mem, SCALE)
            out.append(last["probs"])
    return out


def kl(p, q):
    p, q = np.clip(p, 1e-12, None), np.clip(q, 1e-12, None)
    return float(np.sum(p * np.log(p / q)))


def rime_endings(text):
    out = []
    for line in text.split("\n"):
        chars = [c for c in line if c not in PUNCT and "一" <= c <= "鿿"]
        if chars:
            out.append((chars[-1], dom_rime.get(char2id.get(chars[-1], -1))))
    return out


def rime_lift(model, n_poems):
    """Adjacent-line rime lift, mimo_rhyme_shape semantics: identical-char
    pairs excluded from observation AND chance; binomial P(low)."""
    poems = [rime_endings(gen(model, 10000 + i)) for i in range(n_poems)]
    hits = tot = 0
    pooled = []
    for p in poems:
        chars = [c for c, _ in p]
        ends = [r for _, r in p]
        pooled += [(c, r) for c, r in p if r is not None]
        idx = [i for i, r in enumerate(ends) if r is not None]
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                i, j = idx[a], idx[b]
                if j - i != 1 or chars[i] == chars[j]:
                    continue
                tot += 1
                hits += ends[i] == ends[j]
    same = diff = 0
    for i in range(len(pooled)):
        for j in range(i + 1, len(pooled)):
            ci, ri = pooled[i]
            cj, rj = pooled[j]
            if ci == cj:
                continue
            diff += 1
            same += ri == rj
    chance = same / diff if diff else 0.0
    lift = (hits / tot) / chance if tot and chance else 0.0

    def logcomb(n, k):
        return lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1)

    def term(i):
        return exp(logcomb(tot, i) + log(chance) * i + log1p(-chance) * (tot - i))

    p_low = sum(term(i) for i in range(0, hits + 1)) if tot else 1.0
    return lift, hits, tot, chance, p_low


# ---------------- stage 1: which drawers move her? ----------------
print(f"stage 1: shuffling each of 96 meaning drawers, {args.positions} fixed positions",
      flush=True)
base = fresh()
streams = corpus(args.positions, base)
p_full = replay(base, streams)
print(f"corpus: {sum(len(s) for s in streams)} positions, "
      f"{len(streams)} streams", flush=True)

rankings = []
for row in range(96):
    D_mod = D.copy()
    D_mod[row] = D[row][np.random.default_rng(1000 + row).permutation(384)]
    pert = fresh(D_mod=D_mod)
    p_pert = replay(pert, streams)
    kls = [kl(a, b) for a, b in zip(p_full, p_pert)]
    mean = float(np.mean(kls))
    rankings.append((mean, row))
    if row % 16 == 0:
        print(f"  ...drawer {row} done", flush=True)

rankings.sort(reverse=True)
print("\nstage 1 ranking (mean KL after shuffling that drawer):", flush=True)
for mean, row in rankings[:10]:
    print(f"  drawer {row:2d} [{NAMES[row]}]: KL={mean:.4f}", flush=True)
print("  ...bottom 3:", flush=True)
for mean, row in rankings[-3:]:
    print(f"  drawer {row:2d} [{NAMES[row]}]: KL={mean:.4f}", flush=True)

if args.stage1_only:
    sys.exit(0)

# ---------------- stage 2: does meaning perturbation move the anti-echo? ----------------
print(f"\nstage 2: adjacent-rime lift, {args.poems} poems per arm", flush=True)
arms = [("full", None, None)]
arms.append(("no_phono", None, {"no_phono"}))
for _, row in rankings[:args.drawers]:
    arms.append((f"shuffle:{row}:{NAMES[row]}", row, None))
for _, row in rankings[-2:]:                    # low-KL drawers as controls
    arms.append((f"control:{row}:{NAMES[row]}", row, None))

for tag, row, ablate in arms:
    if row is None and ablate is None:
        m = fresh()
    elif row is None:
        m = fresh(ablate=ablate)
    else:
        D_mod = D.copy()
        D_mod[row] = D[row][np.random.default_rng(1000 + row).permutation(384)]
        m = fresh(D_mod=D_mod)
    lift, hits, tot, chance, p_low = rime_lift(m, args.poems)
    print(f"  {tag:45s} lift={lift:.2f}x  ({hits}/{tot}, chance={100*chance:.1f}%, "
          f"P(low)={p_low:.3f})", flush=True)

print("\ndone.", flush=True)
