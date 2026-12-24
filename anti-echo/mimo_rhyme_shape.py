#!/usr/bin/env python3
"""mimo probe: what SHAPE of rhyming does 花兒 do, if any?

Wild generation shows rime agreement BELOW pooled chance (~0.75x), which is
weird for a poem model. Classical Chinese rhyme (ABCB) needs line 4 to return
to line 2's rime while line 3 does something else -- an anti-echo in between.
So: match rate by GAP between line positions (adjacent vs gap-2 vs ABCB),
against a shuffle baseline that preserves the rime marginal, for the full model
and no_phono. If adjacent is suppressed but ABCB elevated, she rhymes the
classical way and the phonology channel is the anti-echo engine.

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
PUNCT = set("，。？！ ~＊' \n")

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


def gen(model, seed, length=160, prompt="~", temp=0.7):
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


def rime_endings(text):
    """Rime id of each line's final content char (None if unrimeable)."""
    out = []
    for line in text.split("\n"):
        chars = [c for c in line if c not in PUNCT and "一" <= c <= "鿿"]
        if chars:
            r = dom_rime.get(char2id.get(chars[-1], -1))
            out.append((chars[-1], r))
    return out


def measure(model, tag, n_poems=120):
    poems = [rime_endings(gen(model, 10000 + i)) for i in range(n_poems)]
    # observed match rate by gap
    obs = {1: [0, 0], 2: [0, 0], "slot": [0, 0], "noslot": [0, 0]}   # [hits, total]
    pooled = []
    for p in poems:
        chars = [c for c, _ in p]
        ends = [r for _, r in p]
        pooled += [r for r in ends if r is not None]
        idx = [i for i, r in enumerate(ends) if r is not None]
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                i, j = idx[a], idx[b]
                if chars[i] == chars[j]:
                    continue          # identical chars excluded everywhere
                key = j - i
                if key in (1, 2):
                    obs[key][1] += 1
                    obs[key][0] += ends[i] == ends[j]
        # classical ABCB: for quatrains, lines 2&4 (idx 1,3) SHOULD rhyme,
        # lines 1&3 (idx 0,2) should not. Same gap, different slot.
        if len(ends) >= 4 and all(ends[k] is not None for k in (0, 1, 2, 3)):
            for key, (a, b) in (("slot", (1, 3)), ("noslot", (0, 2))):
                if chars[a] != chars[b]:
                    obs[key][1] += 1
                    obs[key][0] += ends[a] == ends[b]

    # chance on the SAME footing as observed: P(same rime | different char),
    # over all unordered pairs of pooled line-endings
    from collections import Counter
    pooled_pairs = [(c, r) for p in poems for c, r in p if r is not None]
    same = diff = 0
    for i in range(len(pooled_pairs)):
        for j in range(i + 1, len(pooled_pairs)):
            ci, ri = pooled_pairs[i]
            cj, rj = pooled_pairs[j]
            if ci == cj:
                continue
            diff += 1
            same += ri == rj
    exact = same / diff if diff else 0
    n = len(pooled_pairs)

    print(f"  {tag:9s} poems={n_poems}  pooled rimed endings={n}  chance(exact)={100*exact:.1f}%")
    for key, name in ((1, "adjacent lines"), (2, "gap-2 (1,3)"),
                      ("slot", "lines 2&4 (ABCB rhyme slot)"),
                      ("noslot", "lines 1&3 (non-rhyme slot)")):
        h, t = obs[key]
        if t:
            from math import lgamma, exp, log, log1p
            def logcomb(n, k):
                return lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1)
            def term(i):   # P(X = i) in log space, then sum
                return exp(logcomb(t, i) + i * log(exact) + (t - i) * log1p(-exact))
            lo = sum(term(i) for i in range(0, h + 1))   # P(X <= h): suppression
            hi = sum(term(i) for i in range(h, t + 1))   # P(X >= h): elevation
            print(f"     {name:31s}: {h}/{t} = {100*h/t:5.1f}%   lift={ (h/t)/exact:.2f}x"
                  f"   P(low)={lo:.4f} P(high)={hi:.4f}")
    return exact


print("shape of rhyme in free generation:")
measure(H.HuaerModel(W), "full", n_poems=400)
measure(H.HuaerModel(W, ablate={"no_phono"}), "no_phono", n_poems=400)
