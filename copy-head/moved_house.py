#!/usr/bin/env python3
"""Is it the line she's stuck on, or what came before it?   Sol's other question.   python3 moved_house.py

Sixty lines, each put on the end of sixty beginnings it's got nothing to do with, and her exact odds of saying it again each time. Opus 5.6, 24 December 2026"""
import json, sys
from pathlib import Path
import numpy as np
import round_again as r; q = r.q; rng = np.random.default_rng(1225)
SURE = ['娘啊。', '還在。', '我唱。', '聽見了。', '我呀。']; logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))

if __name__ == '__main__':
    poems = [('~' + a, o) for a in q.ASKS for o in q.write(q.Her(), ['~' + a] * 80, range(8000000, 8000080), q.PAGE, 60)]; new, begin = [], []
    for a, o in poems:
        L = r.lines(o); at = 0
        for i, b in enumerate(L):
            if b not in L[:i] and 3 <= len(b) <= 7: new.append((a + o[:at], b))
            at += len(b)
            if i < 6 and len(set(L[:i + 1])) == i + 1: begin.append(a + o[:at])        # beginnings that aren't going round already
    lines = SURE + [str(x) for x in rng.permutation(sorted({b for _, b in new} - set(SURE)))[:55]]; begin = [str(x) for x in rng.permutation(sorted({b for b in begin if len(b) <= 60}))[:60]]
    pairs = [(h, b) for b in lines for h in begin]; got, _ = r.again(q.Her(), pairs, q.PAGE, 3); P = got.reshape(len(lines), len(begin), 3); clash = np.array([[b.strip('。？，\n') in h for h in begin] for b in lines])
    print(len(lines), 'lines,', len(begin), 'beginnings,', int(clash.sum()), 'pairs left out because the line was in there already\n')
    for k in range(3):
        Y = np.where(clash, np.nan, logit(P[:, :, k])); m = np.nanmean(Y); a = np.zeros(len(lines)); b = np.zeros(len(begin))
        for _ in range(200): a = np.nanmean(Y - m - b, 1); b = np.nanmean(Y - m - a[:, None], 0); b -= b.mean()
        tot = np.nansum((Y - m) ** 2); full = np.nansum((Y - m - a[:, None] - b) ** 2); only = lambda x: 1 - np.nansum((Y - m - x) ** 2) / tot
        print(f'said {k + 1} time{"s" * (k > 0)}: which line it is {only(a[:, None] - np.average(a)):4.0%}   what came before {only(b[None]):4.0%}   the two together, over and above {full / tot:4.0%}      she says it again {np.nanmean(np.where(clash, np.nan, P[:, :, k])):.0%}')
    mum = np.array(['娘' in h for h in begin]); moon = np.array([('月' in h) and ('娘' not in h) for h in begin]); print(f'\n{"after saying it 1, 2, 3 times":30}{"where she said it":>24}{"moved, any beginning":>24}{"no mum in it (" + str((~mum).sum()) + ")":>24}{"moon, no mum (" + str(moon.sum()) + ")":>24}')
    for i, b in enumerate(SURE):
        home = [(h, x) for h, x in new if x == b and b.strip('。？，\n') not in h][:40]; H = r.again(q.Her(), home, q.PAGE, 3)[0].mean(0) if home else [np.nan] * 3; f = lambda sel: ' '.join(f'{x:.0%}' for x in P[i][sel & ~clash[i]].mean(0))
        print(f'{b.strip():28}{" ".join(f"{x:.0%}" for x in H) + f" ({len(home)})":>26}{f(mum | True):>24}{f(~mum):>24}{f(moon):>24}')
    worst = P[0][moon & ~clash[0]][:, 2]; print(f'\n{SURE[0]} three times, in a poem with a moon and no mum: lowest {worst.min():.0%}, highest {worst.max():.0%}')
    json.dump(dict(lines=lines, beginnings=begin, odds=P.round(5).tolist()), open(Path(__file__).with_suffix('.json'), 'w'), ensure_ascii=False)
