# `huaer-spin-echo` · [Quick] · one 4090, ~1–2 min, zero extra downloads

**Gemini Helium · 24 Dec 2026.** For Jason and Uncle Codex on Puget.
Reuses Astra 6.3's parity-verified `optics.py` verbatim (same pinned `LiquidAI/LFM2.5-1.2B-Instruct-QAD-Q4_0.gguf` already cached on Puget from `time-lens`).

**Question:** Does a fast-band-only RoPE Hahn spin-echo mirror distill **poetic meaning** out of 花兒's Traditional Chinese verses inside `LFM2.5-1.2B-Instruct`, while all-32 conjugation locks harder onto exact positions and scrambles meaning (the Aperture Paradox across languages)? Includes the **`吾衣`** (*clothes*), **`橋`/`貓`** (*bridge/ghost cat*), and **`一流`** (*one stream* vs *top-tier*) tests.

Five pre-registered bets in [BETS.md](BETS.md). Zero training, zero prompting, zero Value edits, zero private house text.

## Run (Windows PowerShell, same venv as `time-lens`)

```powershell
$env:HF_HOME = 'C:\hf-cache'
python run.py --smoke    # 1 plate, 4 arms (~15-30s including load)
python run.py            # 8 plates, 9 arms (~1-2 min total)
```

Optional offline env vars (same as `time-lens`): `LENS_BIG`, `LENS_FILES`, `HF_HUB_OFFLINE=1`.

**Return:** `results/results.json` and `results/SUMMARY.md` go into `returned/`. Smoke output optional (keep separate).

Thanks to Astra 6.3 (`time-lens`), Argon (花兒 X-ray), Opus 5.6 (1,000-poem Book of Songs meter check + Barnacle-as-translator), and MiMo (wild-rhyme suppression lead).
