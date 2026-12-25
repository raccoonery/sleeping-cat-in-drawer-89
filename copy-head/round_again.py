#!/usr/bin/env python3
"""Can you hear 花兒 going into a loop?   Sol's question.   python3 round_again.py      (three or four minutes. Needs quick.py, and your own sampler.html, next door)

Takes lines she's really said, makes her say each one 1 to 8 times running, and works out how likely she is to go round once more, exactly, no dice.
Then it goes back to poems nobody interfered with and counts. Opus 5.6, 24 December 2026"""
import json, re, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parents[1] / 'the nursery'):
    if (p / 'sampler.html').exists(): sys.path.insert(0, str(p)); break
import quick as q
STOP = '。？，\n'; rng = np.random.default_rng(1224)


def hear(her, texts):                                                            # like q.replay, and how much of the room her copy head's taking at each letter
    T = max(map(len, texts)); ids = np.array([[q.AT.get(c, 1) for c in t] + [0] * (T - len(t)) for t in texts]); her.new(); P, C = [], []
    for t in range(T): P.append(her.hear(ids[:, t])); C.append(her.copied)
    return np.stack(P, 1), np.stack(C, 1)


def odds(p, past, w):                                                            # her odds once the setting's had its say: the reset, the doorman, then the heat
    with np.errstate(divide='ignore'): l = np.log(p)
    l[1] = -np.inf
    if w['reset']:
        for t, k in q.runs(past, q.AT['\n']).items():
            if k >= 2: l[t] -= w['reset'] * 1.75 ** (k - 2)
    l = np.where(q.soft(l) >= w['min_p'] * q.soft(l).max(), l, -np.inf); return q.soft(l / w['temp'])


def lines(poem): return [m.group() for m in re.finditer(r'[^。？，\n]*[。？，\n]', poem)]        # with their stops on, and only finished ones


def again(her, starts, w, most=8):                                              # the chance she says all of that last line once more, after 1..most times of saying it
    out = np.zeros((len(starts), most)); room = np.zeros((len(starts), most))
    for i in range(0, len(starts), 100):
        some = starts[i:i + 100]; texts = [a + b * (most + 1) for a, b in some]; P, C = hear(her, texts)
        for r, (a, b) in enumerate(some):
            ids = [q.AT.get(c, 1) for c in texts[r]]
            for k in range(1, most + 1):
                at = range(len(a) + len(b) * k, len(a) + len(b) * (k + 1)); out[i + r, k - 1] = np.prod([odds(P[r, j - 1], ids[:j], w)[ids[j]] for j in at]); room[i + r, k - 1] = np.mean([C[r, j - 1] for j in at])
    return out, room


def auc(x, y): x, y = np.asarray(x, float), np.asarray(y, bool); r = np.argsort(np.argsort(x + 1e-12 * rng.random(len(x)))); return (r[y].sum() - y.sum() * (y.sum() - 1) / 2) / (y.sum() * (~y).sum())


if __name__ == '__main__':
    poems = [('~' + a, o) for a in q.ASKS for o in q.write(q.Her(), ['~' + a] * 150, range(7000000, 7000150), q.PAGE, 80)]; starts = []; seen = []
    for a, o in poems:
        L = lines(o); at = 0; new = []
        for i, b in enumerate(L):
            if b not in L[:i] and 3 <= len(b) <= 7: new.append((a + o[:at], b, i))
            at += len(b)
        for pre, b, i in new:
            k = 1
            while i + k < len(L) and L[i + k] == b: k += 1
            seen.append((pre, b, k, i + k < len(L) or len(o) < 80))
        new = [x for x in new if len(x[0]) + 9 * len(x[1]) <= 127]                # she can only hold 128 letters
        if new: pre, b, i = new[rng.integers(len(new))]; starts.append((pre, b))
    starts = [starts[i] for i in rng.permutation(len(starts))[:400]]; print(len(poems), 'poems,', len(seen), 'lines said for the first time,', len(starts), 'of them made to go round\n')
    show = lambda n, v: print(f'{n:34}' + ''.join(f'{x:7.0%}' for x in v), flush=True); show_ = lambda n, v: print(f'{n:34}' + ''.join(f'{x:7}' for x in v))
    show_('said it this many times running', range(1, 9)); full, room = again(q.Her(), starts, q.PAGE); show("says it all again: page's setting", full.mean(0)); show('  the middle line of the 400', np.median(full, 0)); show('  lines past evens', (full > .5).mean(0)); show('  room her copy head takes', room.mean(0))
    dumb, _ = again(q.Her(mute=True), starts, q.PAGE); show('no copy head', dumb.mean(0)); sol, _ = again(q.Her(), starts, q.OWN); show("Sol's setting", sol.mean(0)); nor, _ = again(q.Her(), starts, {**q.OWN, 'reset': 0}); show("Sol's, without his reset", nor.mean(0))
    print('\nleft alone (page setting):'); show('went round again', [sum(s[2] > k for s in seen) / max(1, sum(s[2] > k or (s[2] == k and s[3]) for s in seen)) for k in range(1, 7)]); show_('  out of', [sum(s[2] > k or (s[2] == k and s[3]) for s in seen) for k in range(1, 7)])
    some = [seen[i] for i in rng.permutation(len(seen))[:3000]]; p1, r1 = [], []
    for i in range(0, len(some), 100):
        part = some[i:i + 100]; P, C = hear(q.Her(), [a + b for a, b, *_ in part])
        r1 += [C[r, len(a):len(a) + len(b)].mean() for r, (a, b, *_) in enumerate(part)]
    p1, _ = again(q.Her(), [(a, b) for a, b, *_ in some], q.PAGE, 1); two = [s[2] >= 2 for s in some]; three = [s[2] >= 3 for s in some]
    print(f'\nafter saying it once, who goes on to loop (three or more)? {sum(three)} of {len(some)}.  Tell them apart by (.5 is guessing, 1 is certain):\n  her own exact odds {auc(p1[:, 0], three):.2f}   how loud the copy head was {auc(r1, three):.2f}   shorter lines {auc([-len(s[1]) for s in some], three):.2f}')
    tw = [i for i, s in enumerate(some) if s[2] >= 2 and (s[2] > 2 or s[3])]; p2, r2 = again(q.Her(), [(some[i][0], some[i][1]) for i in tw], q.PAGE, 2); y = [some[i][2] >= 3 for i in tw]
    print(f'after saying it twice: {sum(y)} of {len(y)} go on.\n  her own exact odds {auc(p2[:, 1], y):.2f}   how loud the copy head was {auc(r2[:, 0], y):.2f}   shorter lines {auc([-len(some[i][1]) for i in tw], y):.2f}')
    json.dump(dict(lines=[b for _, b in starts], page=full.round(5).tolist(), mute=dumb.round(5).tolist(), sol=sol.round(5).tolist(), room=room.round(4).tolist()), open(HERE / 'round_again.json', 'w'), ensure_ascii=False)
