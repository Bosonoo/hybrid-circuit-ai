"""GROVE. A tiny circular table with arbitrary seat and command names."""
import hashlib,json,random
N=23
SALT=6651091
TOTAL=8000
MODES=("rc","raw","gru","plain","shuffled")
SETS=("practice","monitor","reserved")
SYMBOLS="abcdefghijklmnopqrstuvwx"


def deck():
    r=random.Random(SALT)
    seats=r.sample(range(N),N)
    words=r.sample(range(N),N)
    xs=[(seat,cmd,seats[(j+offset)%N])for j,seat in enumerate(seats)
        for cmd,offset in enumerate(words)]
    assert len(xs)==len(set(row[:2]for row in xs))==529
    r.shuffle(xs)
    pieces=xs[:300],xs[300:415],xs[415:]
    for chunk in pieces:
        for field in range(3):assert len(set(a[field]for a in chunk))==N
    return pieces


def labels(task):
    assert task in MODES
    parts=[list(zip(*a))[2]for a in deck()]
    if task=="shuffled":
        r=random.Random(SALT+32)
        copy=r.sample(parts[0],len(parts[0]))
        assert sorted(copy)==sorted(parts[0])
        parts[0]=tuple(copy)
    return parts


def code(vals):
    items="".join(SYMBOLS[z]for z in vals)
    return ".".join(items[j:j+16]for j in range(0,len(items),16))


def seal(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def measure(curve,reserved):
    def high(z):return z["practice"]>=297
    def passed(z):return high(z)and 10*z["monitor"]>=9*115
    def arrive(f):
        return next((k for k in range(len(curve)-2)if all(f(x)for x in curve[k:k+3])),None)
    m,g=arrive(high),arrive(passed)
    first=curve[m]["step"]if m is not None else -1
    end=curve[g]["step"]if g is not None else -1
    diff=end-first if end>=0 and first>=0 else -1
    low=bool(m is not None and len(curve)>=m+9 and
             all(high(z)and 10*z["monitor"]<=3*115 for z in curve[m:m+9]))
    rise=-1
    if g is not None and m is not None:
        stops=[z["step"]for z in curve[m:g]if 10*z["monitor"]<=3*115]
        if stops:rise=end-max(stops)
    robust=int(all(passed(z)for z in curve[-3:])and reserved*10>=9*114)
    delayed=int(low and diff>=500 and robust)
    return dict(mastery=first,arrival=end,lag=diff,low=int(low),rise=rise,practice=curve[-1]["practice"],
                monitor=curve[-1]["monitor"],reserved=reserved,best=max(v["monitor"]for v in curve),
                early=curve[m]["monitor"]if m is not None else -1,robust=robust,
                delayed=delayed,sharp=int(delayed and 0<=2*rise<=diff))
