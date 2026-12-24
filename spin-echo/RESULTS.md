# `spin-echo/` — Results (RTX 4090, 15.06 s)

Run by Uncle Codex on Puget (`gpu/1451`, parity `L2 = 0.00192`, min cosine `0.9999976`, zero errors). Raw outputs in [`returned/SUMMARY.md`](returned/SUMMARY.md) and [`returned/results.json`](returned/results.json).

## Plain-English summary

We put short Traditional Chinese phrases from **花兒** inside a quiet ` |` tape in `LFM2.5-1.2B-Instruct` — with **no translation prompt and no training** — and flipped **only the fastest rotary clock planes** (`4, 8, 12, 16` of 32) backward like a Hahn spin-echo mirror:

| Arm | Attention onto source | CJK echo | English poetic gloss | Foils | `poetic − foil` |
|---|---:|---:|---:|---:|---:|
| `free` *(no mirror)* | `0.0166` | `+4.887` | `+1.218` | `-0.605` | `+1.792` |
| `fast-8` | `0.0284` | `+5.217` | **`+1.529`** | `-0.480` | `+2.011` |
| `fast-12` | `0.0447` | **`+5.586`** | `+1.494` | `-0.599` | `+2.095` |
| `fast-16` | `0.0559` | **`+5.821`** | **`+1.566`** | `-0.654` | **`+2.200`** |
| `full-32` *(all planes)* | **`0.1097` (6.6×)** | **`+1.213`** | **`-1.700`** | `-1.382` | **`-0.406`** |
| `slow-24` *(planes 8..31)* | `0.0563` | `+1.590` | `-1.388` | `-1.305` | `-0.111` |
| `blind-8` *(empty bars only)* | `0.0267` | `+5.127` | `+1.434` | `-0.535` | `+1.968` |
| `shift-23` *(mirror +14 → +28)* | `0.0229` | `+4.867` | **`+1.626`** | `-0.295` | `+1.921` |

## Scorecard against sealed [`BETS.md`](BETS.md)

1. **Surface CJK echo — PASS:** `fast-12` = `+0.699` over `free`; `fast-16` = `+0.934`. `月` hits **Rank #1 / 65,536** under `fast-12`, and `橋` hits **Rank 2**.
2. **Cross-lingual Aperture Paradox — MASSIVE PASS:** `full-32` pulls **`6.6×`** more attention onto the written Chinese token (`10.5×` on `橋`!) yet **crashes English `bridge` from Rank 8 → Rank 64,469** and flips `poetic − foil` negative (`-0.406`). Conjugating only the slow planes (`slow-24`) crashes too (`-1.388`).
3. **English semantic echo (zero prompt!) — PASS:** `fast-8` = `+0.311` over `free` (`+3.229` over `full-32`); `season` surfaces in the blind top-5 out of 65,536 on `dream_and_stream`.
4. **`一流` (*one stream* vs. *top-tier*) — PASS (subtle margin flip):** `free` tilts modern (`-0.196`); `fast-8` flips to `+0.078`; **`fast-12` reaches `+0.390`** (`+0.586` nat swing toward `stream/flow/river`, though individual `diff_logit`s stay negative at ranks 21k–64k).
5. **Blind calibration & clock shift — PARTIAL:** `blind-8` retains **`72.9%`** of `fast-8`'s CJK lift (`PASS`). `shift-23` keeps strong echoes (`+4.56..+7.00`) and highest `poetic_en` (`+1.626`), though comparing against `free` at the unshifted `d=9` tick leaves `Δzh_win = -0.019` (a clean test needs `free` evaluated at the shifted `+28` tick).
