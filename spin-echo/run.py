#!/usr/bin/env python3
"""huaer-spin-echo: Does a RoPE Hahn spin-echo mirror distill poetic meaning out of 花兒?

Reuses Astra 6.3's battle-tested `optics.py` (parity-verified on Puget's RTX 4090)
with the pinned LiquidAI/LFM2.5-1.2B-Instruct-QAD-Q4_0.gguf weights.

For each of 8 Traditional Chinese 花兒 motifs buried inside a 72-tick ` |` carrier tape:
  - Test 10 mirror arms: free, blank, fast-4, fast-8, fast-12, fast-16, full-32,
    slow-24, blind-8 (blank-bar calibrated phase), and shift-23 (mirror +14 -> echo +28).
  - Read out at predicted echo ticks t = 2p - s:
      (a) attention mass onto exact written token positions s (Aperture Paradox check)
      (b) exact raw logit / logp / rank of the source CJK tokens (surface echo)
      (c) exact raw logit / logp / rank of matched English poetic & modern-idiom glosses
          (cross-lingual semantic echo — including the 一流 'stream/flow' vs 'top/tier' test!)
      (d) blank-bar-subtracted top-15 full-vocab tokens at each echo tick.

Zero training, zero prompting, zero Value edits. Run on Puget (~1-2 min on RTX 4090):
    python run.py --smoke
    python run.py

Gemini Helium, 24 Dec 2026 (building on Astra 6.3's time-lens + Argon's 花兒 X-ray).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch
from optics import load, Bench, Mirror, FILES, sha, z

VERSION = "huaer-echo-1-20261224"
WRITE = 72
READ = 200
BASE_D = 9
SHIFT_D = 23
CARRIER = " |"
CALIBRATION = "face voice lake shadow stone wall gold ship".split()

# 8 real 花兒 motifs (4 spaced words/phrases each, keeping room on the 72-tick tape).
# Each entry: (tag, [(zh_snippet, [english_poetic_glosses], [english_modern_or_foil_glosses]), ...])
# For the 一流 test, poetic = stream/flow/river/current, modern = top/first/best/tier.
PLATES = [
    ("clothes_and_bridge", [
        ("吾衣", ["clothes", "dress", "robe", "garment"], ["shirt", "coat"]),
        ("橋", ["bridge"], ["road", "tower"]),
        ("貓", ["cat", "kitten"], ["dog", "fish"]),
        ("窗", ["window", "glass"], ["door", "wall"]),
    ]),
    ("dream_and_stream", [
        ("夢", ["dream", "sleep"], ["night", "day"]),
        ("名", ["name"], ["word", "voice"]),
        ("季", ["season", "spring"], ["time", "week"]),
        ("一流", ["stream", "flow", "current", "river"], ["top", "best", "first", "tier"]),
    ]),
    ("song_and_echo", [
        ("花", ["flower", "bloom", "blossom"], ["tree", "leaf"]),
        ("月", ["moon", "night"], ["sun", "star"]),
        ("歌", ["song", "sing", "music"], ["sound", "noise"]),
        ("聲", ["voice", "sound"], ["silence", "echo"]),
    ]),
    ("year_and_love", [
        ("年", ["year", "age"], ["day", "hour"]),
        ("愛", ["love", "heart"], ["fear", "hate"]),
        ("詩", ["poem", "verse"], ["book", "letter"]),
        ("家", ["home", "house"], ["city", "road"]),
    ]),
    ("ghost_cat_window", [
        ("窗", ["window"], ["floor"]),
        ("睡", ["sleep", "sleeping", "rest"], ["wake", "run"]),
        ("貓", ["cat"], ["bird"]),
        ("橋", ["bridge"], ["ship"]),
    ]),
    ("classical_register", [
        ("君", ["lord", "king", "you"], ["man", "boy"]),
        ("昔", ["past", "old", "ago"], ["now", "new"]),
        ("淚", ["tears", "cry", "weep"], ["smile", "laugh"]),
        ("冷", ["cold", "winter", "snow"], ["warm", "hot"]),
    ]),
    ("river_and_light", [
        ("水", ["water", "river", "wave"], ["fire", "stone"]),
        ("雨", ["rain", "drop"], ["wind", "cloud"]),
        ("燈", ["lamp", "light", "candle"], ["dark", "shadow"]),
        ("琴", ["music", "string", "song"], ["bell", "drum"]),
    ]),
    ("name_and_return", [
        ("春", ["spring", "warm"], ["winter", "cold"]),
        ("歸", ["return", "home", "back"], ["leave", "go"]),
        ("忘", ["forget"], ["remember"]),
        ("影", ["shadow", "reflection"], ["light", "mirror"]),
    ]),
]

SLOT_CENTERS = [10, 24, 41, 57]

# Arms: (name, kind, phase_key, lo, hi, d)
ARMS = [
    ("free",     "free", None,    0, 32, BASE_D),
    ("fast-4",   "lens", "qk",    0,  4, BASE_D),
    ("fast-8",   "lens", "qk",    0,  8, BASE_D),
    ("fast-12",  "lens", "qk",    0, 12, BASE_D),
    ("fast-16",  "lens", "qk",    0, 16, BASE_D),
    ("full-32",  "lens", "qk",    0, 32, BASE_D),
    ("slow-24",  "lens", "qk",    8, 32, BASE_D),
    ("blind-8",  "lens", "blank", 0,  8, BASE_D),
    ("shift-23", "lens", "qk",    0,  8, SHIFT_D),
]


def set_priority():
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.GetCurrentProcess.restype = wintypes.HANDLE
        k.SetPriorityClass.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        k.SetPriorityClass.restype = wintypes.BOOL
        return "BELOW_NORMAL" if k.SetPriorityClass(k.GetCurrentProcess(), 0x4000) else f"err={ctypes.get_last_error()}"
    return f"nice={os.nice(5)}"


def put_json(path: Path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def single_id(tok, s: str) -> int:
    ids = tok.encode(s, add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError(f"Expected 1 token for {s!r}, got {ids}")
    return ids[0]


def first_single_en(tok, word: str) -> int | None:
    for cand in (" " + word, word):
        ids = tok.encode(cand, add_special_tokens=False)
        if len(ids) == 1:
            return ids[0]
    return None


def calibrate(bench: Bench, tok, blank: bool = False):
    """Same calibration protocol as time-lens/plates.py — zero test-poem peeking."""
    fill = single_id(tok, CARRIER)
    n, nr = 50, 58
    s = bench.tensor([8, 18, 28, 38])
    W = torch.full((2, n), fill, dtype=torch.long, device=bench.dev)
    W[:, 0] = tok.bos_token_id
    if not blank:
        cal_ids = [single_id(tok, " " + w) for w in CALIBRATION]
        W[:, s] = bench.tensor(cal_ids).reshape(2, 4)
    R = torch.full((2, nr), fill, dtype=torch.long, device=bench.dev)
    keys = {}
    out = {}

    def on_write(i, qr, kr, q, k, v):
        keys[i] = z(kr.index_select(2, s))

    def on_read(i, qr, kr, q, k, v):
        x = keys[i]
        y = z(qr).unflatten(1, (-1, bench.G))
        c = x.mean((0, 2))[:, None] * y.mean((0, 2, 3))[:, None]
        out[i] = c.angle()

    bench.measure(R, bench.write(W, trace=on_write), trace=on_read)
    return out


def build_plate(tok, entries):
    """Place 4 Chinese snippets onto a 72-tick ` |` tape; return ids + exact spans."""
    fill = single_id(tok, CARRIER)
    ids = [fill] * WRITE
    ids[0] = tok.bos_token_id
    slots = []
    for center, (zh, en_poet, en_foil) in zip(SLOT_CENTERS, entries):
        zh_ids = tok.encode(zh, add_special_tokens=False)
        if not zh_ids or center + len(zh_ids) >= WRITE:
            raise ValueError(f"Bad CJK tokenization for {zh!r}: {zh_ids}")
        for off, tid in enumerate(zh_ids):
            ids[center + off] = tid
        p_ids = [(w, first_single_en(tok, w)) for w in en_poet]
        f_ids = [(w, first_single_en(tok, w)) for w in en_foil]
        slots.append({
            "zh": zh,
            "zh_ids": zh_ids,
            "zh_decoded": [tok.decode([tid]) for tid in zh_ids],
            "pos_start": center,
            "pos_end": center + len(zh_ids),  # exclusive
            "pos_anchor": center,
            "poetic_en": [(w, tid) for w, tid in p_ids if tid is not None],
            "foil_en": [(w, tid) for w, tid in f_ids if tid is not None],
        })
    return ids, slots


def make_meter(bench: Bench, slot_positions: list[int]):
    """Record mean attention mass (over all attn layers & heads) onto each written slot."""
    pos_t = bench.tensor(slot_positions)  # [M]
    rows = []

    def trace(i, qr, kr, q, k, v):
        B, H, T, D = q.shape
        sc = q.float() @ k.repeat_interleave(bench.G, 1).float().transpose(-1, -2)
        mask = torch.arange(T, device=q.device)[:, None] + k.size(2) - T < torch.arange(k.size(2), device=q.device)[None, :]
        sc.mul_(D ** -0.5).masked_fill_(mask, float("-inf"))
        pr = sc.softmax(-1).index_select(-1, pos_t)  # [B, H, T, M]
        rows.append(pr.mean(1))  # [B, T, M]

    return trace, rows


def run_plate(bench: Bench, tok, cal: dict, tag: str, entries, arms):
    fill = single_id(tok, CARRIER)
    w_ids, slots = build_plate(tok, entries)
    W = torch.tensor([w_ids], dtype=torch.long, device=bench.dev)
    R = torch.full((1, READ), fill, dtype=torch.long, device=bench.dev)
    bank = bench.write(W)

    # Also compute pure blank-bar background (for exact blind vocab subtraction!)
    Wb = torch.full((1, WRITE), fill, dtype=torch.long, device=bench.dev)
    Wb[0, 0] = tok.bos_token_id
    bank_blank = bench.write(Wb)

    # Collect unique token ids to track across all ticks for compact JSON output
    slot_pos = [s["pos_anchor"] for s in slots]
    zh_all_ids = [s["zh_ids"][0] for s in slots]
    zh_all_last = [s["zh_ids"][-1] for s in slots]

    res = {
        "plate": tag,
        "slots": slots,
        "arms": {},
    }

    # Blank baseline logits [READ, V] (kept in fp16 on GPU, only read at echo ticks)
    h_blank = bench.measure(R, bank_blank)

    for name, kind, pkey, lo, hi, d in arms:
        pulse = None if kind == "free" else Mirror(
            1, WRITE, WRITE + d, kind=kind,
            phase=cal[pkey] if pkey else None,
            band=slice(lo, hi),
        )
        trace_fn, att_rows = make_meter(bench, slot_pos)
        h = bench.measure(R, bank, pulse, trace=trace_fn)
        att = torch.stack(att_rows).mean(0)[0].float().cpu().numpy()  # [READ, 4]

        # Blank-bar logits under the SAME pulse (so we isolate the poem from the ` |` bars!)
        hb = h_blank if kind == "free" else bench.measure(R, bank_blank, pulse)

        arm_out = {"d": d, "slots": []}
        for idx, sl in enumerate(slots):
            # Predicted echo tick in R-coordinates: t = 2*(WRITE + d) - s_anchor - WRITE = WRITE + 2*d - s_anchor
            t_pred = WRITE + 2 * d - sl["pos_anchor"]
            if not (0 <= t_pred < READ):
                arm_out["slots"].append({"zh": sl["zh"], "t_pred": t_pred, "oob": True})
                continue

            # Also check a ±2-tick window around t_pred for multi-token CJK chars!
            win = [t for t in range(max(0, t_pred - 2), min(READ, t_pred + 3))]
            h_win = h[0, win] @ bench.U.T        # [W, V]
            hb_win = hb[0, win] @ bench.U.T      # [W, V]
            diff_win = (h_win - hb_win).float()  # blank-subtracted signal [W, V]

            # Center tick metrics
            c_idx = win.index(t_pred)
            z_raw = h_win[c_idx].float()
            z_diff = diff_win[c_idx]
            lse_raw = float(z_raw.logsumexp(-1).item())

            # Attention mass onto this slot at predicted tick (and best in ±2 window)
            att_at_t = float(att[t_pred, idx])
            att_win_max = float(att[win, idx].max())
            # Baseline off-target attention (mean over other 3 slots at t_pred)
            other_idx = [j for j in range(len(slots)) if j != idx]
            att_other = float(att[t_pred, other_idx].mean())

            # Source CJK token echo metrics (track every sub-token of zh_ids, take best in ±2 window)
            zh_metrics = []
            for tid, dec in zip(sl["zh_ids"], sl["zh_decoded"]):
                raw_val = float(z_raw[tid].item())
                diff_val = float(z_diff[tid].item())
                rank_raw = int((z_raw > z_raw[tid]).sum().item()) + 1
                rank_diff = int((z_diff > z_diff[tid]).sum().item()) + 1
                best_diff = float(diff_win[:, tid].max().item())
                best_t = win[int(diff_win[:, tid].argmax().item())]
                zh_metrics.append({
                    "tok": dec, "id": tid,
                    "raw_logit": round(raw_val, 4),
                    "logp": round(raw_val - lse_raw, 4),
                    "diff_logit": round(diff_val, 4),
                    "rank_raw": rank_raw,
                    "rank_diff": rank_diff,
                    "win_best_diff": round(best_diff, 4),
                    "win_best_t": best_t,
                })

            # Cross-lingual English semantic metrics (poetic gloss vs modern/foil gloss!)
            def score_en_list(pairs):
                out_l = []
                for w, tid in pairs:
                    rv = float(z_raw[tid].item())
                    dv = float(z_diff[tid].item())
                    rd = int((z_diff > z_diff[tid]).sum().item()) + 1
                    best_dv = float(diff_win[:, tid].max().item())
                    out_l.append({
                        "word": w, "id": tid,
                        "diff_logit": round(dv, 4),
                        "win_best_diff": round(best_dv, 4),
                        "logp": round(rv - lse_raw, 4),
                        "rank_diff": rd,
                    })
                return out_l

            # Top-12 blind-decoded tokens (by blank-subtracted logit at t_pred)
            topv, topi = z_diff.topk(12)
            top12 = [
                {"tok": tok.decode([int(ti)]), "id": int(ti), "diff": round(float(tv), 4)}
                for tv, ti in zip(topv.cpu().tolist(), topi.cpu().tolist())
            ]

            arm_out["slots"].append({
                "zh": sl["zh"],
                "t_pred": t_pred,
                "att_focus": round(att_at_t, 5),
                "att_win_max": round(att_win_max, 5),
                "att_other": round(att_other, 5),
                "zh_echo": zh_metrics,
                "poetic_en": score_en_list(sl["poetic_en"]),
                "foil_en": score_en_list(sl["foil_en"]),
                "top12_diff": top12,
            })

        # Also record arm-level mean focus attention & mean CJK/poetic/foil diff vs free
        res["arms"][name] = arm_out
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true", help="Run 1 plate and 4 arms as a quick sanity check")
    ap.add_argument("--size", choices=FILES, default="big")
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    ap.add_argument("--precision", choices=["half", "float"], default=None)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    torch.set_num_threads(max(1, args.threads))
    prio = set_priority()
    t0 = time.monotonic()

    out = args.out or Path("results_smoke" if args.smoke else "results")
    out.mkdir(parents=True, exist_ok=True)
    dtype = {"half": torch.float16, "float": torch.float32}[
        args.precision or ("half" if args.device == "cuda" else "float")
    ]

    model, tok = load(args.size, args.device, dtype)
    bench = Bench(model)

    # Stock vs split-prefill parity check (exact same guard as time-lens)
    fill = single_id(tok, CARRIER)
    pw = torch.full((1, WRITE), fill, dtype=torch.long, device=bench.dev)
    pw[0, 0] = tok.bos_token_id
    pw[0, 10] = single_id(tok, " cat")
    pr = torch.full((1, 24), fill, dtype=torch.long, device=bench.dev)
    parity = bench.check(pw, pr)

    print("Calibrating mirror phases (qk + blank-bar)...", flush=True)
    cal = {"qk": calibrate(bench, tok, blank=False), "blank": calibrate(bench, tok, blank=True)}

    plates = PLATES[:1] if args.smoke else PLATES
    arms = [a for a in ARMS if a[0] in ("free", "fast-8", "full-32", "blind-8")] if args.smoke else ARMS

    all_results = []
    for tag, entries in plates:
        tp = time.monotonic()
        r = run_plate(bench, tok, cal, tag, entries, arms)
        all_results.append(r)
        print(f"  plate {tag:20s} done in {time.monotonic() - tp:.1f}s", flush=True)

    # Quick human-readable summary table
    summary_lines = [
        f"# huaer-spin-echo summary ({VERSION})",
        f"model={args.size} device={args.device} dtype={dtype} parity_L2={parity['relative_L2']:.5f} elapsed={time.monotonic()-t0:.1f}s",
        "",
        "| arm | mean att_focus | mean att_other | mean zh_diff (win_best) | mean poetic_en diff | mean foil_en diff |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for aname, *_ in arms:
        att_f, att_o, zh_d, p_d, f_d = [], [], [], [], []
        for pr_res in all_results:
            for s in pr_res["arms"][aname]["slots"]:
                if s.get("oob"):
                    continue
                att_f.append(s["att_focus"])
                att_o.append(s["att_other"])
                zh_d.append(np.mean([m["win_best_diff"] for m in s["zh_echo"]]))
                if s["poetic_en"]:
                    p_d.append(np.mean([m["win_best_diff"] for m in s["poetic_en"]]))
                if s["foil_en"]:
                    f_d.append(np.mean([m["win_best_diff"] for m in s["foil_en"]]))
        summary_lines.append(
            f"| {aname:8s} | {np.mean(att_f):.5f} | {np.mean(att_o):.5f} | "
            f"{np.mean(zh_d):+.3f} | {np.mean(p_d):+.3f} | {np.mean(f_d):+.3f} |"
        )

    summary_text = "\n".join(summary_lines) + "\n"
    print("\n" + summary_text, flush=True)

    put_json(out / "results.json", {
        "version": VERSION,
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        "platform": platform.platform(),
        "priority": prio,
        "size": args.size,
        "device": args.device,
        "dtype": str(dtype),
        "parity": parity,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "arms": [a[0] for a in arms],
        "plates": all_results,
    })
    (out / "SUMMARY.md").write_text(summary_text, encoding="utf-8")
    print(f"Wrote {out / 'results.json'} and {out / 'SUMMARY.md'}", flush=True)


if __name__ == "__main__":
    main()
