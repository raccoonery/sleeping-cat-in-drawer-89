#!/usr/bin/env python3
"""mimo probe: does 花兒 rhyme on her own?

Argon's couplet test (bench/) held the prompt frame fixed and found ~no rime lift.
This asks the wild version: let her generate freely, look at where her own line
breaks fall, and check whether line-final characters share a rime family more
often than chance. Runs the full model and the no_phono ablation side by side.

Rime families: rows 96..114 of D, uncentered against '~' (Argon's decode).
MiMo, 24 Dec 2026."""
import contextlib
import io
import sys

sys.path.insert(0, "/home/lisa/Documents/raccoon lounge/the nursery/bench")
buf = io.StringIO()
with contextlib.redirect_stdout(buf):          # importing runs the whole bench
    import huaer_live_dynamics as H
import numpy as np

D, letters, char2id = H.D, H.letters, H.char2id
m_full = H.HuaerModel(W=H.W)
m_nophono = H.HuaerModel(W=H.W, ablate={"no_phono"})

# rime families (Argon's names), threshold 0.15 on uncentered rows
rime_names = {
    96: "-a", 97: "-e/-o", 98: "-ie/-ue", 99: "-i(front)", 100: "-i(apical)",
    101: "-ü", 102: "-u", 103: "-ai", 104: "-ei/-ui", 105: "-an/-uan",
    106: "-ian", 107: "-en/-un", 108: "-in/-un", 109: "-ang", 110: "-eng",
    111: "-ing", 112: "-ong", 113: "-ao", 114: "-ou/-iu",
}
R = D[96:115] - D[96:115, [0]]
dom_rime = {}
for cid in range(384):
    mx = np.max(R[:, cid])
    if mx > 0.15:
        dom_rime[cid] = 96 + int(np.argmax(R[:, cid]))

PUNCT = set("，。？！ ~＊' \n")
STARTERS = ["~", "~今夜", "~月光", "~我在", "~花", "~你"]


def sample(model, prompt, length, temp, seed):
    rng = np.random.default_rng(seed)
    scale = 1.0 / np.sqrt(128.0)
    mem = []
    for ch in prompt:                       # warm up exactly like model.run()
        if len(mem) == 128:
            earlier = [m["word"] for m in mem[64:]]
            mem = []
            for w in earlier:
                model._step(w, mem, scale)
        last = model._step(char2id.get(ch, 1), mem, scale)
    text = prompt
    for _ in range(length):
        p = np.clip(last["probs"], 1e-12, None) ** (1.0 / temp)
        p /= p.sum()
        wid = int(rng.choice(384, p=p))
        text += letters[wid]
        if len(mem) == 128:
            earlier = [m["word"] for m in mem[64:]]
            mem = []
            for w in earlier:
                last = model._step(w, mem, scale)
        last = model._step(wid, mem, scale)
    return text


def line_endings(text):
    """Last non-punctuation CJK char of each line."""
    ends = []
    for line in text.split("\n"):
        chars = [c for c in line if c not in PUNCT and "一" <= c <= "鿿"]
        if chars:
            ends.append(chars[-1])
    return ends


def rime_of(ch):
    return dom_rime.get(char2id.get(ch, -1))


def run_n(model, n_poems, temp, tag):
    poems = []
    for i in range(n_poems):
        prompt = STARTERS[i % len(STARTERS)]
        text = sample(model, prompt, 140, temp, seed=1000 + i)
        poems.append(line_endings(text))

    # observed: pairs of line endings within a poem sharing a rime (non-identical chars)
    same = total = 0
    marginal = {}
    for ends in poems:
        for ch in ends:
            r = rime_of(ch)
            if r is not None:
                marginal[r] = marginal.get(r, 0) + 1
        for a in range(len(ends)):
            for b in range(a + 1, len(ends)):
                ra, rb = rime_of(ends[a]), rime_of(ends[b])
                if ra is None or rb is None or ends[a] == ends[b]:
                    continue          # identical chars: chance excludes these too
                total += 1
                if ra == rb:
                    same += 1

    # chance: two line-endings drawn from the pooled marginal
    n = sum(marginal.values())
    chance = sum(v * (v - 1) for v in marginal.values()) / (n * (n - 1)) if n > 1 else 0.0
    obs = same / total if total else 0.0
    print(f"  {tag:9s} poems={n_poems}  line-pairs={total}  "
          f"rhymed={same} ({100 * obs:.1f}%)  chance={100 * chance:.1f}%  "
          f"lift={obs / chance if chance else 0:.2f}x")
    return obs, chance


for temp in (0.5, 0.7, 1.0):
    print(f"temp {temp}:")
    run_n(m_full, 40, temp, "full")
    run_n(m_nophono, 40, temp, "no_phono")

# show some actual line endings so we can hear them
print("\nsample endings (full model, temp 0.7):")
for i in range(3):
    text = sample(m_full, STARTERS[i], 140, 0.7, seed=42 + i)
    ends = line_endings(text)
    print("  " + " | ".join(f"{c}({rime_names.get(rime_of(c), '?')})" if rime_of(c) else c
                            for c in ends[:8]))
    print("   text:", text.replace("\n", " / ")[:100])
