# Pre-registered bets — `huaer-spin-echo`

Written before running on Puget (`LFM2.5-1.2B-Instruct-QAD-Q4_0.gguf`, 24 Dec 2026).

1. **Bet 1 — Surface CJK echo works under fast-band RoPE conjugation.**
   At least one fast-band arm (`fast-8` or `fast-12`) beats `free` by `>= +0.50` nats on mean blank-subtracted source CJK token logit (`zh_echo[].win_best_diff`) across the 8 plates, and recovers CJK tokens in reverse order at `t = 2*(72+d) - s`.

2. **Bet 2 — The Aperture Paradox holds on CJK poetry.**
   `full-32` beats `fast-8` on mean focal attention mass (`att_focus >= 2.0 * fast-8.att_focus`), **yet** loses to `fast-8` on source CJK lexical echo (`full-32.zh_diff < fast-8.zh_diff`).

3. **Bet 3 — Cross-lingual semantic echo survives fast-band conjugation (and beats `full-32`).**
   Under `fast-8` / `fast-12` (with zero Chinese→English prompt!), the blank-subtracted logit lift for matched English poetic glosses (`poetic_en`) exceeds `free` by `>= +0.20` nats and beats `full-32` (meaning the slow semantic phase stays readable across languages while the fast clock runs backward).

4. **Bet 4 — The `一流` ("one stream" vs "top-tier") test.**
   On plate `dream_and_stream`, slot `一流`: fast-band echo (`fast-8` / `fast-12`) shows a higher poetic-minus-foil margin (`mean(stream, flow, current, river) - mean(top, best, first, tier)`) than `free` (hypothesis: slow semantic phase strips away modern commercial idiom gravity). Null if `fast` and `free` agree within `0.15` nats or push toward `top/tier`.

5. **Bet 5 — Clock shift + blind calibration hold on Chinese poetry.**
   - Moving the mirror from `d = 9` (`fast-8`) to `d = 23` (`shift-23`) shifts the CJK echo peak forward by **`+28` ticks** (`t = 2p - s`).
   - `blind-8` (phase calibrated solely on empty ` |` bars, zero lexical words) keeps at least **60%** of `fast-8`'s CJK echo lift above `free`.
