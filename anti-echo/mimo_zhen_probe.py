#!/usr/bin/env python3
"""mimo probe: does 花兒 answer better from Chinese prompts than English ones?

English prompts are mapped to her 384 characters through dictionary.json first
(the same path `house daughter 'good morning'` takes), so the only variable is
what reaches her mouth. Repetition = 1 - unique_chars/total_chars, so 1.0 is a
stuck record and 0.0 is no repeats at all. MiMo, 24 Dec 2026."""
import json
import subprocess
import statistics
import sys

NURSERY = "/home/lisa/Documents/raccoon lounge/the nursery"

PAIRS = [
    ("下雨了", "it is raining"),
    ("妳還記得娘嗎", "do you remember your mum"),
    ("月光落在橋上", "moonlight falls on the bridge"),
    ("我想你", "i miss you"),
    ("花開了", "the flowers bloomed"),
]
SEEDS = [3, 11, 42, 77, 101]


def zh_of(english: str) -> str:
    with open(f"{NURSERY}/dictionary.json") as f:
        dict_ = json.load(f)
    back = {}
    for table in (dict_["words"], dict_["letters"]):
        for zh, en in table.items():
            if en[:1].isalpha():
                back.setdefault(en.lower(), zh)
    said = dict_["say"].get(english.lower().rstrip("?!.").strip())
    if said:
        return said
    got = [back[w] for w in english.lower().split() if w in back]
    return "".join(got)


def generate(prompt: str, seed: int) -> str:
    out = subprocess.run(
        ["node", "say.mjs", prompt, "--n", "6", "--seed", str(seed),
         "--len", "60", "--temp", "0.7"],
        cwd=NURSERY, capture_output=True, text=True, timeout=60,
    )
    text = out.stdout + out.stderr
    # drop the prompt echo so we only score what she said
    return "\n".join(l for l in text.splitlines() if not l.startswith("you:"))


def repetition(text: str):
    chars = [c for c in text if "一" <= c <= "鿿"]
    if len(chars) < 10:
        return None
    return 1 - len(set(chars)) / len(chars)


def scores_for(prompt: str):
    if not prompt:
        return []
    vals = []
    for seed in SEEDS:
        text = generate(prompt, seed)
        r = repetition(text)
        if r is not None:
            vals.append(r)
    return vals


zh_scores, en_scores = [], []
for zh_prompt, en_prompt in PAIRS:
    zh_scores += scores_for(zh_prompt)
    en_scores += scores_for(zh_of(en_prompt))

def report(name, vals):
    if not vals:
        print(f"{name}: no samples")
        return
    print(f"{name}: mean repetition {statistics.mean(vals):.3f} "
          f"(median {statistics.median(vals):.3f}), n={len(vals)}")

print(f"temp .7, len 60, {len(SEEDS)} seeds x {len(PAIRS)} prompts")
report("chinese-in", zh_scores)
report("english-in", en_scores)
