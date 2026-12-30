"""SEVENWIRE. Exact local evaluation for the seven-level construction.

Only the driver knows outcome bits, sample size, and the noise settings.
The local evaluation keeps the positive supports of the finite tables.
"""
import csv
from fractions import Fraction as F
from functools import cache
from hashlib import sha256
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from crownwire import protected, Reader as PrefixReader
from crestwire import bit

RATES = (1, 1, 3, 5, 9, 16)
LETTERS = {0:4, 1:5, 3:5, 5:6}
PAGES = ROOT / "metrics" / "pairwire_seven_maps_001.csv"
DIGEST = "b6abaf037016b340b2b211168a10fe6ab70f65e39adfd0dfef116232d0f1061f"


@cache
def records():
    assert sha256(PAGES.read_bytes()).hexdigest() == DIGEST
    book, inverse = {}, {}
    with PAGES.open("r", encoding="ascii", newline="") as inp:
        for row in csv.DictReader(inp):
            d, j, i, a, point = map(int, row.values())
            assert (d, j, i, a) not in book and (d, j, point) not in inverse
            book[d, j, i, a] = point
            inverse[d, j, point] = (i, a)
    return book, inverse


def optimal(m):
    # Only length and the existence of one spare word enter the bound.
    best = [(1, ())]
    for i in range(1, m+1):
        options = []
        for d in range(1, min(i, 5)+1):
            cap, rest = best[i-d]
            options.append((cap*RATES[d], tuple(sorted(rest+(d,), reverse=True))))
        best.append(max(options))
    cap, chunks = best[-1]
    return cap, chunks


class Book:
    def __init__(self, k, m):
        assert 6**m <= 1 << k < 7**m
        self.m = m
        self.r = k-m
        target = 1 << (k-2*m)
        cap, chunks = optimal(m)
        if cap < target or (cap == target and chunks[0] < 3):
            raise ValueError("No certified product for this case")
        self.cap = cap
        self.blocks = []
        l = 0
        for d in chunks:
            self.blocks.append((l, d))
            l += d
        assert l == m and m <= self.r < 2*m
        self.codes, self.inverse = records()

    def forward(self, label, suffix, stage):
        assert 0 <= label <= 1 << self.r
        assert 0 <= suffix < 1 << stage and 0 <= stage <= self.m
        n = label >> self.m
        # In this sole case the first block uses its single extra word.
        extra = (n == self.cap)
        if extra:
            assert label == 1 << self.r
            n = 0
        for l, d in self.blocks:
            h = min(d, max(0, stage-l))
            n, idx = divmod(n, RATES[d])
            y = sum(bit(label, l+i) << (d-1-i) for i in range(d))
            if not l and extra:
                source = RATES[d] << d
            else:
                source = RATES[d]*y + idx
            part = (suffix >> l) % (1 << h)
            cell = self.codes[d, h, source, part]
            for _ in range(d):
                cell, digit = divmod(cell, 7)
                yield digit
            assert cell == 0
        assert n == 0

    def back(self, levels, stage):
        low = num = suffix = 0
        unit = 1
        extra = False
        for l, d in self.blocks:
            h = min(d, max(0, stage-l))
            key = sum(levels[l+i]*7**i for i in range(d))
            src, part = self.inverse[d, h, key]
            if src >= RATES[d] << d:
                assert l == 0
                extra = True
                src = 0
            y, idx = divmod(src, RATES[d])
            low += sum(bit(y, d-1-i) << (l+i) for i in range(d))
            num += idx*unit
            unit *= RATES[d]
            suffix += part << l
        value = (num << self.m) + low
        if extra:
            assert value == 0
            value = 1 << self.r
        assert 0 <= value <= 1 << self.r
        return value, suffix


def unused(total):
    possible = {LETTERS[u] for u in LETTERS for v in LETTERS if u+v == total}
    assert 1 <= len(possible) <= 2
    return min({4,5,6} - possible)


def adjusted(d, skip, t):
    assert d != skip
    return d + t*(d if d < skip else d-9)


class Reader(PrefixReader):
    def __init__(self, k, m, x, K):
        self.k, self.m, self.r = k, m, k-m
        self.book = Book(k, m)
        self.x, self.t = x, min(x*K, F(1, 2))/7
        self.skips, self.reports, self.first = [], [], []
        self.spent = None

    def send(self, w, idle):
        e = len(self.reports)
        on = bit(w, e+1)
        if e < self.r:
            return tuple(self.base(w % (2 << e), on, idle, h) for h in range(self.m))
        stage = e - self.r
        v, a = protected(w, self.r, e)
        out = []
        for i, d in enumerate(self.book.forward(v, a, stage)):
            y = bit(v, i)
            if i >= stage:
                b = 1-y
                z = F(d, 5)
            else:
                on_i = bit(a, i)
                b = 1-on_i + self.t*(on_i-y)
                z = adjusted(d, self.skips[i], self.t)/6
            u = b + 2*z-1 if idle else z
            assert 0 <= u <= 1 and 0 <= b <= 1
            out.append(u if on else b*idle)
        return tuple(out)

    def receive(self, y, idle):
        r, e, x = self.r, len(self.reports), self.x
        vals = []
        for h, obs in enumerate(y):
            if e < r:
                total = sum((1 if j == 0 else 2)*(1 << (j % 2))
                            for j in (2*h, 2*h+1) if j <= e)
                den = 3
                value = (den*(obs-1+2*x)+total*x)/2 if idle else den*obs
            else:
                count = 2 - int(h == self.spent)
                if h < e-r:
                    b = 1-2*x + self.t*(2-count)*x
                    vals.append(3*(obs-b+2*x) if idle else 6*obs)
                    continue
                den = 5
                value = den*(obs-1+(count+2)*x)/2 if idle else den*obs
            peaks = [min(x, max(0, 16*(x/2-abs(value-i*x)))) for i in range(2*den+1)]
            assert max(peaks) == sum(peaks) == x
            vals.append(peaks.index(x))
        self.reports.append(vals)
        if e < r:
            # The literal opener uses the low bit. Correct the one erasure.
            literal = sum(a << (2*i) for i, a in enumerate(vals))
            value, hit = divmod(literal, 2)
            if hit and self.spent is None:
                self.spent = e
                value += 1 << e
            elif hit:
                value -= 1 << self.spent
            self.first.append(value)
        elif e < self.k:
            self.skips.append(unused(vals[e-r]))

    def read(self, v, a, stage):
        x, t = self.x, self.t
        partner = []
        data = self.reports[self.r+stage]
        for h, d in enumerate(self.book.forward(v, a, stage)):
            if h >= stage:
                partner.append(data[h]-d)
                continue
            skip = self.skips[h]
            q = data[h] - x*adjusted(d, skip, t)
            possible = {u:x*(1+t)/2 - abs(q - x*adjusted(u, skip, t))
                        for u in range(7) if u != skip}
            hits = [u for u, mass in possible.items() if mass > 0]
            assert len(hits) == 1
            self.low = min(self.low, possible[hits[0]])
            partner.extend(hits)
        return self.book.back(partner, stage)

    # Inherit the shorter-record descent from the six-level construction.

def simulate(words,k,m,idle,fault,extra=0,K=1,regime="closed",trace=None):
    assert min(words)>=0 and sum(w&1 for w in words)==1 and extra>=0
    assert max(words)<1<<(k+2) and idle in (0,1) and K>=1
    x=F(1,len(words)+extra)
    reader=Reader(k,m,x,K)
    t=reader.t
    s=dict(clean=F(1),half=F(1,2),small=F(1,10**27),closed=F(0),beyond=-t/2)[regime]
    radius=x*(1+idle)*(1-s)/12
    floor=x*(s+t)/2
    sites=list(words)+[0]*bool(extra)
    for e in range(k+1):
        assert sum(bit(w,e+1)for w in words)==2
        y=[0]*m
        for j,w in enumerate(sites):
            display=reader.send(w,idle)
            for h,v in enumerate(display):
                assert 0<=v<=1
                y[h]+=(extra if j==len(words)else 1)*v
        noise=[fault(e,h)for h in range(m)]
        assert all(isinstance(v,(int,F))and abs(v)<=1 for v in noise)
        reader.receive([x*a+radius*b for a,b in zip(y,noise,strict=True)],idle)
        out=tuple(reader.output(w)for w in sites)
        assert all(abs(y)>=floor for y in out)
        if trace:trace(reader,sites,floor)
        yield out
