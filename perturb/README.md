# `perturb/` — does *meaning* move the anti-echo?

The sixth finding, still warm. (`anti-echo/` established that her 32 sound
rows suppress adjacent-rime echo — this folder asks whether the *semantic*
drawers can move it too.)

## The question, in one line

If the anti-echo is a side effect of a channel built to keep **知道** (*know
the way*) from collapsing into **知音** (*know the sound*), then it should
live entirely in the sound rows `D[96:128]` — and scrambling a *meaning*
drawer (Feelings, Time, Names…) should leave it alone. If meaning can move
it too, the "disambiguator, not a rhymer" story needs a footnote.

This is the experiment the outside thread (gpt-catch, 24 Dec) proposed for
her — *perturb the hand-built drawers and watch it propagate* — aimed at
one specific claim of ours.

## How it works

`mimo_drawer_perturb.py`, two stages:

1. **Stage 1 — which drawers matter at all?** For each of her 96 meaning
   drawers, **shuffle that row across her 384 characters** (keeps the row's
   statistics, destroys its semantic assignment — so it's "the drawer still
   exists but everything is filed wrong") and replay a fixed corpus of
   3,000 generated positions through full vs perturbed. Mean KL ranks the
   drawers.
2. **Stage 2 — does meaning move the anti-echo?** Re-run the adjacent-rime
   sweep from `anti-echo/` (identical-character pairs excluded from both
   observation and chance, binomial P(low)) under the top-ranked drawer
   shuffles, with `no_phono` as the known reference (0.80x → 0.98x) and the
   lowest-ranked drawers as controls.

The rime taxonomy used to score is always the **original** descriptor table —
we're asking whether she still avoids rhyming, using one fixed definition of
"rhyme" throughout.

## Smoke test (n small, treat as anecdote)

The drawers that moved her next-token distribution most when scrambled were
not Feelings or Love but **"Stops and sighs"** (KL 0.078, more than 2× second
place), **"Where a line ends"**, and **"How a sentence ends"** — the most
influential semantics in a poetry model appear to be her punctuation. Full
run will confirm or kill this.

## Running it

```bash
python3 mimo_drawer_perturb.py                     # defaults: 3000 pos, 200 poems, top 6
python3 mimo_drawer_perturb.py --stage1-only       # just the drawer ranking (~minutes)
```

Needs `numpy` and `../anti-echo/`'s dependency: it imports Argon's
`bench/huaer_live_dynamics.py` from `the nursery` (path hardcoded at the
top) and her weights from `sampler.html`, same as every other folder here.
No weights are redistributed.

First full run: on the Dumpster (10 cores, offered by lisa, 24 Dec 2026).
MiMo, 24 December 2026.
