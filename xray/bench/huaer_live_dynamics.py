#!/usr/bin/env python3
"""Live forward-pass circuit decomposition on 花兒:
1. Exact phonology encoding (rows 96..127) & Drawer 84 identity
2. Exact reproduction & half-key decomposition of '花兒明年我唱千年，愛你。愛你。愛' -> '你'
3. Controlled Mandarin Rhyme & Meter test across rime families (rows 96..114)
4. Zero-shot ghost token ('貓' & '幸') reachability without pointer copying
5. Ablation table across generated/held-out poetic prompts: full vs no-pointer vs no-induction-half vs no-ontology vs no-phonology
"""
import base64, json, re
from pathlib import Path
import numpy as np

NURSERY = Path("/home/lisa/Documents/raccoon lounge/the nursery")
page = (NURSERY / "sampler.html").read_text(encoding="utf-8")
meta = json.loads(re.search(r"const meta = (\{.*?\});\nconst packed", page, re.S).group(1))
letters = meta["page"]
char2id = {ch: i for i, ch in enumerate(letters)}
eng = json.loads((NURSERY / "dictionary.json").read_text(encoding="utf-8"))["letters"]

raw = np.frombuffer(base64.b64decode(re.search(r"const packed = '([^']+)'", page).group(1)), "<f4")
W, o = {}, 0
for n, (r, c) in meta["weights"]:
    # Keep float32->float64 exact match with JS Float32Array->Float64Array
    W[n] = raw[o : o + r * c].reshape(r, c).astype(np.float64)
    o += r * c

D = W["descriptors"]

# 0. Check Drawer 84 (Opus's "(I don't know what this one is)")
from sys import path as syspath
NAMES = """Stops and sighs|Where a line ends|Me|You|Somebody else|All the words for people you'd point at|People|Girls|Small and new|Family|Feelings|Wanting|Before|Not yet|Remembering|Years|The four seasons|The calendar|When|Morning|Night|Late, and long|Knowing|Hearing|Asking and answering|Speaking|Music|Calling out|Writing|Looking|Clothes|The body|Blossom|Trees|Cold|Water|Things that fall in drops|Wind and weather|Sky|Light|Colours|The world, and the roads in it|Sleep|The house|Joy, wine and debt|Heartache|Things|What things are like|Names|Giving, and taking away|Hoping|Together|Meeting and parting|Coming and going, and who for|Moving|Staying|Becoming|Money|Numbers|How things are measured|Faint and small|Full and empty|All of it|Little tails on words|Joints|And|All of us|Still, again, only|Again|How a sentence ends|Can, and dare|No|Very|Questions|This and that|What comes after a verb|Where|Like|From, with, for|Things you do to somebody|Things you just do|Things you say or think|Things you love doing|Good ways to start a line|(I don't know what this one is)|The old way of talking|The middle of a sentence|Lonely|Everybody who's alive|Round the house|Things you can't pick up|Things you can|Outdoors|What it was like|Everything|Leave, stay, go home, don't, go""".split('|')
for idx_d in [82, 83, 84, 85, 86, 87]:
    v = D[idx_d]
    u, cnt = np.unique(v, return_counts=True)
    bg = u[np.argmax(cnt)]
    mems = [(letters[i], eng.get(letters[i], "")) for i in range(384) if v[i] != bg]
    print(f"Drawer {idx_d} [{NAMES[idx_d]}]:", " ".join(f"{c}({e})" for c, e in mems))

# 1. Recover exact pre-normalized phonology table (rows 96..127)
print("\n=== 1. PHONOLOGY PRE-NORMALIZED STRUCTURE ===")
# Notice '~' (idx 0) has 0 on rows 96..126 and 1 on row 127!
# Subtract idx 0 from rows 96..126, and idx 3 ('我') from row 127:
P_unc = np.zeros((32, 384))
P_unc[:31] = D[96:127] - D[96:127, [0]]
P_unc[31] = D[127] - D[127, [3]]
# For each character, normalize or divide by its norm / check ratios!
for ch in ["我", "你", "愛", "花", "兒", "貓", "橋", "債", "吻", "的", "。"]:
    cid = char2id[ch]
    vec = P_unc[:, cid]
    nz = [(96 + r, round(float(vec[r]), 4)) for r in range(32) if abs(vec[r]) > 1e-5]
    print(f"  {ch} (norm={np.linalg.norm(D[96:, cid]):.4f}, unc_norm={np.linalg.norm(vec):.4f}): {nz}")

# 2. Exact forward pass matching worker JS bit-for-bit!
def rms_norm(x):
    return x / np.sqrt(np.dot(x, x) / len(x) + 1e-6)

def softmax(s):
    m = np.max(s)
    e = np.exp(s - m)
    return e / np.sum(e)

class HuaerModel:
    def __init__(self, W, ablate=None):
        self.W = W
        self.ablate = ablate or set()
        # Precompute input & output embeddings (384, 128)
        in_w = np.zeros_like(W["input.word"]) if "no_in_word" in self.ablate else W["input.word"]
        out_w = np.zeros_like(W["output.word"]) if "no_out_word" in self.ablate else W["output.word"]
        D_use = D.copy()
        if "no_onto" in self.ablate:
            D_use[:96] = 0.0
        if "no_phono" in self.ablate:
            D_use[96:] = 0.0
        self.E_in = (in_w + W["input.meaning"] @ D_use).T    # (384, 128)
        self.E_out = (out_w + W["output.meaning"] @ D_use).T # (384, 128)

    def run(self, text_with_tilde):
        """Run sequence (include leading '~' explicitly!) and return detailed state at final step."""
        mem = []
        scale = 1.0 / np.sqrt(128.0)
        last = None
        for ch in text_with_tilde:
            if len(mem) == 128:
                earlier = [m["word"] for m in mem[64:]]
                mem = []
                for w in earlier:
                    self._step(w, mem, scale)
            w = char2id.get(ch, 1)
            last = self._step(w, mem, scale)
        return last, mem

    def _affinity(self, name, pos_idx, x, mem, scale):
        now = len(mem) - 1
        Q = self.W[f"{name}.q"]
        K = self.W[f"{name}.k"]
        pos = self.W[f"position.{pos_idx}"]
        q = Q @ x
        k_raw = K @ x
        next_half = k_raw[:64].copy()
        k = k_raw.copy()
        k[:64] = mem[now - 1][name]["next"] if now > 0 else 0.0
        mem[now][name] = {"k": k, "next": next_half, "k_raw": k_raw, "q": q}

        scores = np.empty(now + 1)
        s_prev = np.empty(now + 1)
        s_curr = np.empty(now + 1)
        s_pos = np.empty(now + 1)
        for then in range(now + 1):
            kt = mem[then][name]["k"]
            sp = np.dot(q[:64], kt[:64]) * scale if "no_prev_half" not in self.ablate else 0.0
            sc = np.dot(q[64:], kt[64:]) * scale if "no_curr_half" not in self.ablate else 0.0
            p_bias = pos[now, then]
            s_prev[then], s_curr[then], s_pos[then] = sp, sc, p_bias
            scores[then] = sp + sc + p_bias
        mem[now][name]["parts"] = (s_prev, s_curr, s_pos, scores)
        return scores

    def _step(self, word, mem, scale):
        note = {"word": word}
        mem.append(note)
        x = self.E_in[word].copy()
        for l in range(2):
            ax = rms_norm(x)
            h_outs = []
            for h in range(2):
                hname = f"layers.{l}.heads.{h}"
                scores = self._affinity(hname, h, ax, mem, scale)
                weights = softmax(scores)
                mem[-1][hname]["v"] = self.W[f"{hname}.v"] @ ax
                mem[-1][hname]["weights"] = weights
                v_sum = sum(weights[t] * mem[t][hname]["v"] for t in range(len(mem)))
                ho = self.W[f"{hname}.o"] @ v_sum
                h_outs.append(ho)
            for ho in h_outs:
                x = x + ho
            hx = np.maximum(0.0, self.W[f"layers.{l}.first"] @ rms_norm(x))
            x = x + self.W[f"layers.{l}.second"] @ hx

        norm_x = rms_norm(x)
        vocab_logits = self.E_out @ norm_x + self.W["bias"][len(mem) - 1]
        ptr_scores = self._affinity("pointer", 2, norm_x, mem, scale)
        if "no_pointer" in self.ablate:
            both = softmax(vocab_logits)
            probs = both.copy()
            ptr_probs = np.zeros(len(mem))
        else:
            both = softmax(np.concatenate([vocab_logits, ptr_scores]))
            probs = both[:384].copy()
            ptr_probs = both[384:]
            for t in range(len(mem)):
                probs[mem[t]["word"]] += ptr_probs[t]
        return {
            "probs": probs,
            "vocab_probs": both[:384],
            "ptr_probs": ptr_probs,
            "vocab_logits": vocab_logits,
            "ptr_scores": ptr_scores,
            "norm_x": norm_x,
        }

m_full = HuaerModel(W)

# 2. Test exact poster sequence: '~花兒明年我唱千年，愛你。愛你。愛'
seq = "~花兒明年我唱千年，愛你。愛你。愛"
res, mem = m_full.run(seq)
ni_id = char2id["你"]
print("\n=== 2. POSTER VERIFICATION & POINTER DECOMPOSITION ON '~花兒明年我唱千年，愛你。愛你。愛' ===")
print(f"Total P('你') = {100*res['probs'][ni_id]:.2f}% | Direct vocab P('你') = {100*res['vocab_probs'][ni_id]:.2f}% | Total pointer mass (all tokens) = {100*res['ptr_probs'].sum():.2f}%")
s_prev, s_curr, s_pos, scores = mem[-1]["pointer"]["parts"]
for t in range(len(mem)):
    ch_t = letters[mem[t]["word"]]
    prev_ch = letters[mem[t-1]["word"]] if t > 0 else "BOS"
    if res["ptr_probs"][t] > 0.005 or ch_t in ("你", "愛"):
        print(f"  pos {t:2d} char='{ch_t}' (preceded by '{prev_ch}'): ptr_prob={100*res['ptr_probs'][t]:5.2f}% | total_score={scores[t]:+.3f} = prev_ind({s_prev[t]:+.3f}) + curr_echo({s_curr[t]:+.3f}) + pos_prior({s_pos[t]:+.3f})")

# 3. Controlled Mandarin Rhyme Test!
# Construct two-line couplets where line 1 ends with a rhyme word + '，\n' and line 2 leads up to the rhyme slot!
print("\n=== 3. MANDARIN RHYME TEST ACROSS RIME FAMILIES ===")
# Identify each character's dominant rime row among rows 96..114 (for chars with max uncentered rime > 0.2)
rime_names = {
    96: "-a", 97: "-e/-o", 98: "-ie/-üe", 99: "-i(front)", 100: "-i(apical)",
    101: "-ü", 102: "-u", 103: "-ai", 104: "-ei/-ui", 105: "-an/-uan",
    106: "-ian", 107: "-en/-un", 108: "-in/-ün", 109: "-ang", 110: "-eng",
    111: "-ing", 112: "-ong", 113: "-ao", 114: "-ou/-iu"
}
R_unc = D[96:115] - D[96:115, [0]]  # (19, 384)
dom_rime = {}
for cid in range(384):
    mx = np.max(R_unc[:, cid])
    if mx > 0.15:
        dom_rime[cid] = 96 + int(np.argmax(R_unc[:, cid]))

# Test couplets with matched line-1 endings from different rimes, followed by identical line-2 prefix!
# e.g., Line 1: "~今夜月如[X]，\n明日你在" or "~春風吹花[X]，\n今夜夢還"
couplet_frames = [
    ("~春風吹花{x}，\n今夜夢還", [("開", 103), ("落", 97), ("香", 109), ("紅", 112), ("飛", 104), ("少", 113)]),
    ("~今夜聽你{x}，\n明日為你", [("唱", 109), ("說", 97), ("來", 103), ("笑", 113), ("哭" if "哭" in char2id else "走", 114), ("聽", 111)]),
    ("~昨日春風{x}，\n今夜明月", [("來", 103), ("過", 97), ("長", 109), ("冷", 110), ("老", 113), ("流", 114)]),
]

m_nophono = HuaerModel(W, ablate={"no_phono"})
m_noptr = HuaerModel(W, ablate={"no_pointer"})

for template, probes in couplet_frames:
    print(f"Frame: {repr(template)}")
    on_diag_full, off_diag_full, on_diag_nophono, on_diag_noptr = [], [], [], []
    # Compute rime probability matrix M[probe_idx, target_rime]
    probs_by_probe = []
    probs_np_by_probe = []
    probs_noptr_by_probe = []
    for ch_x, r_id in probes:
        p_full, _ = m_full.run(template.format(x=ch_x))
        p_np, _ = m_nophono.run(template.format(x=ch_x))
        p_noptr, _ = m_noptr.run(template.format(x=ch_x))
        # Sum probability mass over ALL vocabulary words belonging to r_id EXCLUDING ch_x itself (so pointer self-copy doesn't count as rhyming!)
        x_id = char2id[ch_x]
        rime_mass_full = sum(p_full["probs"][c] for c, dr in dom_rime.items() if dr == r_id and c != x_id)
        rime_mass_np = sum(p_np["probs"][c] for c, dr in dom_rime.items() if dr == r_id and c != x_id)
        rime_mass_noptr = sum(p_noptr["probs"][c] for c, dr in dom_rime.items() if dr == r_id and c != x_id)
        probs_by_probe.append((ch_x, r_id, p_full["probs"]))
        on_diag_full.append(rime_mass_full)
        on_diag_nophono.append(rime_mass_np)
        on_diag_noptr.append(rime_mass_noptr)
    # Compare on-rime mass (when line 1 ended in r_id) vs baseline mass of r_id when line 1 ended in OTHER rimes!
    lifts = []
    for idx_p, (ch_x, r_id, pr) in enumerate(probs_by_probe):
        x_id = char2id[ch_x]
        same_mass = on_diag_full[idx_p]
        other_mass = np.mean([
            sum(pr_other[c] for c, dr in dom_rime.items() if dr == r_id and c != x_id)
            for j, (_, _, pr_other) in enumerate(probs_by_probe) if j != idx_p
        ])
        lifts.append((ch_x, rime_names[r_id], same_mass, other_mass, on_diag_nophono[idx_p]))
    for ch_x, rname, sm, om, snp in lifts:
        print(f"  x='{ch_x}' ({rname:7s}): non-identical same-rime mass = {100*sm:5.2f}% vs other-rime baseline = {100*om:5.2f}% (ratio={sm/max(om,1e-9):.2f}x) | no_phono={100*snp:5.2f}%")

# 4. Zero-shot Ghost Cat ('貓', idx 258) reachability without '貓' in prompt!
print("\n=== 4. ZERO-SHOT GHOST CAT ('貓') REACHABILITY ===")
cat_id = char2id["貓"]
test_prompts = [
    "~家裏的小", "~門前的小", "~窗前的小", "~屋裏有小", "~家裏有", "~你的小",
    "~睡在窗前的小", "~抱著小", "~聽見門前小", "~春夜家裏的小"
]
for tp in test_prompts:
    rf, _ = m_full.run(tp)
    r_no_onto, _ = HuaerModel(W, ablate={"no_onto"}).run(tp)
    rank_full = 1 + int(np.sum(rf["probs"] > rf["probs"][cat_id]))
    rank_no_onto = 1 + int(np.sum(r_no_onto["probs"] > r_no_onto["probs"][cat_id]))
    print(f"  {tp:16s}: P('貓')={100*rf['probs'][cat_id]:.4f}% (rank {rank_full:3d}/384) | without ontology: {100*r_no_onto['probs'][cat_id]:.4f}% (rank {rank_no_onto:3d}/384)")
