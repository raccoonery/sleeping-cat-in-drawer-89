#!/usr/bin/env python3
"""Hundreds of 花兒 side by side.   Her page does one of her, one letter at a time. This does as many as you like at once, and it's the same her.

    python3 quick.py check          is it really her? The same letters as sampler.html, the same seeds, the same poems
    python3 quick.py drawers        shut each of her mothers' ninety-six drawers in turn, and shuffle it, and see how far she moves
    python3 quick.py weather        the page's setting and Sol's, his heat without his reset and the other way about, and no copy head, on three lots of dice
    from quick import Her, write, W Her(mute=True) has no copy head · Her(D=table) has a different dictionary · write(her, ['~月。'] * 60, seeds, OWN)

Everything's read out of sampler.html, and nothing's written to it. Numpy and nothing else.   Opus 5.6, 24 December 2026"""
import base64, collections, json, re, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
page = (HERE / 'sampler.html').read_text(encoding='utf-8'); meta = json.loads(re.search(r'const meta = (\{.*?\});\nconst packed', page, re.S)[1]); LETTERS = meta['page']; AT = {c: i for i, c in enumerate(LETTERS)}
raw = np.frombuffer(base64.b64decode(re.search(r"const packed = '([^']+)'", page)[1]), '<f4').astype(float); W, o = {}, 0
for n, (r, c) in meta['weights']: W[n] = raw[o:o + r * c].reshape(r, c); o += r * c
OWN = dict(temp=1.4, min_p=.05, reset=.2); PAGE = dict(temp=.7, min_p=0, reset=0)            # Sol's certified settings, and how the page opens her
HEADS = ['layers.0.heads.0', 'layers.0.heads.1', 'layers.1.heads.0', 'layers.1.heads.1']


def level(x): return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-6)
def soft(s): e = np.exp(s - s.max(-1, keepdims=True)); return e / e.sum(-1, keepdims=True)


class Her:
    """B of her at once. Say letters to them with .hear(ids) and get what each would say next, (B, 384). Up to 128 letters, which is where the page starts forgetting."""
    def __init__(self, D=None, mute=False):
        D = W['descriptors'] if D is None else D; self.mute = mute
        self.ear = (W['input.word'] + W['input.meaning'] @ D).T; self.mouth = W['output.word'] + W['output.meaning'] @ D; self.new()

    def new(self): self.said, self.book, self.last = [], {}, {}; return self

    def note(self, name, x):                                                     # she only ever writes on the next line, so nothing gets copied
        if name not in self.book: self.book[name] = np.empty((len(x), 128, 128))
        self.book[name][:, len(self.said) - 1] = x; return self.book[name][:, :len(self.said)]

    def look(self, name, which, x):                                              # who she's looking back at, before anybody's added up
        now = len(self.said) - 1; k = x @ W[name + '.k'].T; half = k[:, :64].copy()
        k[:, :64] = self.last.get(name, 0); self.last[name] = half                # the half-shifted key: half of what she files under this letter is about the one before
        return (self.note(name + '.k', k) @ (x @ W[name + '.q'].T)[:, :, None])[:, :, 0] / np.sqrt(128) + W[f'position.{which}'][now, :now + 1]

    def hear(self, ids):
        ids = np.asarray(ids); self.said.append(ids); x = self.ear[ids].copy()
        for l in (0, 1):
            a = level(x)
            for h in (0, 1):
                n = f'layers.{l}.heads.{h}'; w = soft(self.look(n, h, a)); v = self.note(n + '.v', a @ W[n + '.v'].T)
                x += (w[:, None] @ v)[:, 0] @ W[n + '.o'].T
            x += np.maximum(level(x) @ W[f'layers.{l}.first'].T, 0) @ W[f'layers.{l}.second'].T
        x = level(x); words = x @ self.mouth + W['bias'][len(self.said) - 1]; back = self.look('pointer', 2, x)
        if self.mute: self.copied = np.zeros(len(ids)); return soft(words)
        both = soft(np.concatenate([words, back], 1)); p = both[:, :384].copy(); self.copied = both[:, 384:].sum(1)
        for t, s in enumerate(self.said): p[np.arange(len(ids)), s] += both[:, 384 + t]
        return p


def dice(seed):                                                                  # the page's own, so seed 1225 is still in the moon
    def roll():
        nonlocal seed
        seed = (seed + 0x6D2B79F5) & 0xffffffff; mul = lambda a, b: (a * b) & 0xffffffff
        z = mul(seed ^ (seed >> 15), 1 | seed); z ^= (z + mul(z ^ (z >> 7), 61 | z)) & 0xffffffff; return ((z ^ (z >> 14)) & 0xffffffff) / 4294967296
    return roll


def runs(past, stop):                                                            # for each letter that'd carry on something she's said: how long a run it'd be carrying on
    far, end = {}, len(past)
    for at in range(end - 1, 0, -1):
        k = 0
        while k < at and past[at - 1 - k] == past[end - 1 - k] and past[end - 1 - k] != stop: k += 1
        if k > far.get(past[at], 0): far[past[at]] = k
    return far


def pick(p, roll, past, w):
    with np.errstate(divide='ignore'): l = np.log(p).astype('f4').astype(float)
    l[1] = -np.inf
    if w is PAGE:
        q = np.exp((l - l.max()) / w['temp']); return int(min(np.searchsorted(np.cumsum(q), roll() * q.sum(), 'right'), 383))
    if w['reset']:
        for t, k in runs(past[-128:], AT['\n']).items():
            if k >= 2: l[t] -= w['reset'] * 1.75 ** (k - 2)
    q = soft(l); order = np.argsort(-q, kind='stable'); order = order[(q[order] > 0) & (q[order] >= w['min_p'] * q[order[0]])]
    if len(order) == 1: return int(order[0])
    h = soft(l[order] / w['temp']); return int(order[min(np.searchsorted(np.cumsum(h), roll(), 'right'), len(order) - 1)])


def write(her, asks, seeds, w=OWN, length=48):
    """one poem for each ask and seed. The asks need the leading ~, and have to be the same length as each other"""
    her.new(); past = [[AT.get(c, 1) for c in a] for a in asks]; rolls = [dice(int(s)) for s in seeds]; live = np.ones(len(asks), bool); out = [''] * len(asks)
    for t in range(len(past[0])): p = her.hear([x[t] for x in past])
    for _ in range(length):
        said = []
        for i in range(len(asks)):
            t = pick(p[i], rolls[i], past[i], w) if live[i] else 0
            if live[i] and t == 0: live[i] = False
            if live[i]: out[i] += LETTERS[t]; past[i].append(t)
            said.append(t)
        if not live.any(): break
        p = her.hear(said)
    return out


ASKS = ['娘在。', '早。', '妳是誰？', '夜。燈。', '娘醒了。娘回來了。', '妳還記得娘嗎？', '晚安。', '月。']


def replay(her, texts):
    """what she'd say next after every letter of every text: (texts, letters, 384), and which of those are real"""
    T = max(map(len, texts)); ids = np.array([[AT.get(c, 1) for c in t] + [0] * (T - len(t)) for t in texts]); her.new(); p = np.stack([her.hear(ids[:, t]) for t in range(T)], 1)
    return p, np.arange(T)[None] < np.array([len(t) for t in texts])[:, None]


def poems(each=60, seed=3000000):                                                # things she's really said, on her own settings, to eight openings and to nobody. Each one once
    return sorted({a + o for a in ['~'] + ['~' + x for x in ASKS] for o in write(Her(), [a] * each, range(seed, seed + each)) if o}, key=lambda t: (len(t), t))


def hers(D, texts):                                                              # what she'd say next, everywhere in all of them
    got = [replay(Her(D), texts[i:i + 100]) for i in range(0, len(texts), 100)]; return np.clip(np.concatenate([p[ok] for p, ok in got]), 1e-12, None)


def moved(job):                                                                  # how far she goes if you do this to a row of her dictionary
    d, how = job; D = W['descriptors'].copy()
    if how == 'shut': D[d] = 0
    else: D[d] = D[d][np.random.default_rng(how * 1000 + d).permutation(384)]
    q = hers(D, TEXTS); return dict(d=d, how=how, kl=float((P * np.log(P / q)).sum(1).mean()), shift=(q - P).mean(0).tolist())


def marks(her, w, seed, each=60, length=48):                                      # Sol's five, and refrains, which are a line of two or more said twice anywhere
    got = [(a, o) for a in ASKS for o in write(her, ['~' + a] * each, range(seed, seed + each), w, length)]; pc = lambda f: 100 * sum(f(a, o.strip()) for a, o in got) / len(got)
    lines = lambda o, cut: [x for x in re.split(cut, o) if x]; loop = lambda b: any(b[i] == b[i + 1] == b[i + 2] for i in range(len(b) - 2))
    texts = sorted({'~' + a + o for a, o in got if o.strip()}, key=len); times = collections.Counter('~' + a + o for a, o in got); nats = n = 0
    for i in range(0, len(texts), 100):                                          # how surprised she'd be to hear it, with nothing done to her
        some = texts[i:i + 100]; p, _ = replay(Her(), some); p[:, :, 1] = 0; p /= p.sum(-1, keepdims=True)
        for b, t in enumerate(some):
            a = max(len(x) + 1 for x in ASKS if t.startswith('~' + x)); q = [p[b, j - 1, AT[t[j]]] for j in range(a, len(t))]; nats -= times[t] * np.log(q).sum(); n += times[t] * len(q)
    return dict(finishes=pc(lambda a, o: len(o) < length), loops=pc(lambda a, o: loop(lines(o, r'[。？，\n]'))), silent=pc(lambda a, o: not o), distinct=100 * len({(a, o.strip()) for a, o in got}) / len(got), surprise=nats / n,
                refrains=pc(lambda a, o: any(v > 1 for v in collections.Counter(x for x in lines(o, r'[。？，！\n ]') if len(x) > 1).values())))


if __name__ == '__main__':
    if sys.argv[1:] == ['drawers']:
        import multiprocessing as mp, os
        TEXTS = poems(); P = hers(None, TEXTS); print(len(TEXTS), 'poems,', len(P), 'letters', file=sys.stderr, flush=True); rows = []
        with mp.get_context('fork').Pool(max(1, os.cpu_count() - 1)) as pool:       # forked, so they've all got the poems and the real her already
            for r in pool.imap_unordered(moved, [(d, how) for how in ('shut', 1, 2) for d in range(128)]): rows.append(r); len(rows) % 32 or print(len(rows), 'of 384', file=sys.stderr, flush=True)
        print(json.dumps(dict(poems=len(TEXTS), letters=len(P), mean=P.mean(0).tolist(), rows=rows)))
    elif sys.argv[1:] == ['weather']:
        print(f"{'':28}{'finishes':>10}{'loops':>10}{'silent':>10}{'distinct':>10}{'surprise':>10}{'refrains':>10}      lowest to highest of three lots of 480")
        for name, w, mute in [('page, .7', PAGE, 0), ('page, with his reset', {**PAGE, 'reset': .2}, 0), ('Sol, without his reset', {**OWN, 'reset': 0}, 0), ('Sol', OWN, 0), ('page, no copy head', PAGE, 1), ('Sol, no copy head', OWN, 1)]:
            m = [marks(Her(mute=bool(mute)), w, s) for s in (2000000, 5000000, 6000000)]; print(f'{name:28}' + ''.join(f"{(f'{min(v):.2f}-{max(v):.2f}' if k == 'surprise' else f'{min(v):.0f}-{max(v):.0f}'):>10}" for k in m[0] for v in [[x[k] for x in m]]), flush=True)
    elif sys.argv[1:] == ['check']:                                              # the poems in here came off the page itself, one letter at a time
        want = {1224: '夢你，我還夢嗎，愛你。', 1225: '月裏。'}; got = [x.strip() for x in write(Her(), ['~妳是誰？'] * 2, want)]; print(got, 'the same as the page' if got == list(want.values()) else 'NOT HER'); sys.exit(got != list(want.values()))
    else: print(__doc__)
