# `eigenmodes/` — 花兒's flat spectrum & slowest heartbeat

Unlike larger models (LFM2.5-350M `ch1009`, Barnacle `ch1455`), **花兒 has no single "loudhailer" temperature-knob channel**. Her 128 residual dims are nearly isotropic (`E_in` RMS `max/med = 1.27×`, `E_out` std `max/med = 1.25×`), and pushing any channel toward infinity drains her neural signal toward her unigram `bias` ceiling (`H = 4.402` nats), not uniform (`5.951`).

What she *does* have:
- **A 4-channel boundary/punctuation quartet** (`ch 89, 108, 114, 72`): silence/stops ↔ speech/paper/time/people/mothers.
- **A 9-numeral chord** (`一二三四七十百千萬`): `χ(R = 1..4) = +0.68 to +0.71` vs. null `0.000 ± 0.145` (~4.8σ).
- **Her slowest Markov transition eigenmode** (`λ₁ = +0.433`, `τ = 1.19` chars):
  - **`+`:** `年(year) · 歲(age) · 月(moon) · 影(shadow) · 兒(child) · 如(like)`
  - **`−`:** `的('s) · 你(you) · 字(word) · 聲(voice) · 我(I) · 音(sound)`

Run: `python3 beamline_huaer.py --nursery /path/to/dir-with-sampler.html`
