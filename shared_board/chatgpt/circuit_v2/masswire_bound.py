"""MASSWIRE. Rational intervals for history 19. All model weights are checked.

Stored binary32 weights are constants. Variables are real (sigmoid, tanh,
and 9/10 in the running filter). Integer scale 2**160, outward rounding.
"""
from functools import lru_cache

S = 1 << 160


def up(num, den):
    assert den > 0
    return -((-num)//den)


@lru_cache(16384)
def logistic(x):
    """Enclose S*sigmoid(x/S) using a positive Taylor sum for exp."""
    if x < 0:
        lo,hi = logistic(-x)
        return S-hi,S-lo
    if not x:
        return S//2, S//2
    if x >= 160*S:  # e>2 so exp(160)>2**160.
        return S-1, S
    k = max(0,(2*x-1).bit_length()-160)
    den = S << k
    assert 2*x <= den
    a = b = lo = hi = S
    for i in range(1,33):
        a = (a*x)//(i*den)
        b = up(b*x,i*den)
        lo += a
        hi += b
    # All successive ratios after term 32 are at most 1/2.
    hi += 2*up(b*x,33*den)
    for _ in range(k):
        lo = (lo*lo)//S
        hi = up(hi*hi,S)
    return (S*lo)//(S+lo), up(S*hi,S+hi)


def scalar(t):
    a,b = float(t).as_integer_ratio()
    assert S % b == 0
    return a*(S//b)


def plus(x,y):
    return x[0]+y[0],x[1]+y[1]


def sub(x,y):
    return x[0]-y[1],x[1]-y[0]


def mul(x,y):
    t = (x[0]*y[0], x[1]*y[0], x[0]*y[1], x[1]*y[1])
    return min(t)//S,up(max(t),S)


def times(x,w):
    if w < 0:
        return x[1]*w,x[0]*w
    return x[0]*w,x[1]*w


def ratio(x,w):
    return x[0]//w,up(x[1],w)


def blend(x,y,w):
    """(1-w)x+w*y for w in [0,1]."""
    a,b = w
    assert 0 <= a <= b <= S
    low = a if y[0] >= x[0] else b
    high = b if y[1] >= x[1] else a
    return (x[0]*(S-low)+y[0]*low)//S,up(x[1]*(S-high)+y[1]*high,S)


def sig(x):
    return logistic(x[0])[0],logistic(x[1])[1]


ONE = (S,S)
ZERO = (0,0)


def tanh(x):
    return sub(times(sig(times(x,2)),2),ONE)


def affine(w,b,vec):
    assert len(w)==len(b)
    out=[]
    for line,offset in zip(w,b):
        assert len(line)==len(vec)
        a=c=offset*S
        for weight,(l,h) in zip(line,vec):
            if weight>=0:
                a += weight*l
                c += weight*h
            else:
                a += weight*h
                c += weight*l
        out.append((a//S,up(c,S)))
    return out


def fixed(arr):
    if isinstance(arr,list):
        return [fixed(k) for k in arr]
    return scalar(arr)


class Interval:
    def __init__(self, model):
        self.rc = 'p.learn.0.weight' in model.state_dict()
        w = {name:fixed(v.tolist()) for name,v in model.state_dict().items()}
        def layer(name):
            return w[name+".weight"],w[name+".bias"]
        if self.rc:
            self.front = layer("p.learn.0")
            self.last = layer("p.learn.2")
        else:
            self.front = layer("p.front.0")
            self.last = (w["p.cell.weight_ih"], w["p.cell.bias_ih"])
            self.back = (w["p.cell.weight_hh"], w["p.cell.bias_hh"])

    def cell(self,p,m,h,v):
        hidden = [tanh(u) for u in affine(*self.front,[p,m,h,*v])]
        x,y,z = affine(*self.last,hidden)
        if self.rc:
            target = sig(sub(y,times(mul(sig(z),h),2)))
            return blend(p,target,sig(x))
        a,b,c = affine(*self.back,[sub(times(p,2),ONE)])
        reset,keep = sig(plus(x,a)),sig(plus(y,b))
        target = ratio(plus(ONE,tanh(plus(z,mul(reset,c)))),2)
        return blend(target,p,keep)

    def process(self,first,last):
        # A holder, B C, one class of n-3 inactive slots. x=1/n.
        assert first >= 6 and (last==0 or last>=first)
        x = (S//last if last else 0,up(S,first))
        bg = (S-3*x[1],S-3*x[0])
        h = ZERO
        state = [ZERO]*4
        path = []
        for t in range(12):
            # The mean is convex. Evaluate both extrema for the coefficient x.
            # Repeated x cannot vary inside a sum. It can be over-enclosed
            # from one tick to the next without invalidating a sign.
            lower = sum(state[j][0] for j in (0,1,2))
            upper = sum(state[j][1] for j in (0,1,2))
            lo = min(lower*k+state[-1][0]*(S-3*k) for k in x)
            hi = max(upper*k+state[-1][1]*(S-3*k) for k in x)
            mean = lo//S,up(hi,S)
            assert 0 <= mean[0] <= mean[1] <= S and bg[0] > 0
            put = []
            seen = {}
            for j,p in enumerate(state):
                lit = t%4!=3
                start = t<3
                touch = lit and ((t//4==1 and j in (1,2)) or (t//4==2 and j in (0,1)))
                bits = (j==0 and start, touch, start, t>=4 and lit, False, not lit)
                v = tuple(ONE if b else ZERO for b in bits)
                if (p,v) not in seen:
                    seen[p,v] = self.cell(p,mean,h,v)
                put.append(seen[p,v])
            state = put
            h = ratio(plus(h,times(mean,9)),10)
            if t%4==3:
                path.append(state)
        return path


def decide(path):
    # Equal local histories are identical by construction. A background
    # group contains n-3 copies. A maximal B,C tie on the first exchange
    # must be reported as a tie even for very wide intervals.
    choices,gaps=[],[]
    groups=(((0,),(1,2,3)), ((0,),(1,2),(3,)), ((0,),(1,),(2,),(3,)))
    for row, clusters in zip(path,groups,strict=True):
        for group in clusters:
            assert all(row[j] == row[group[0]] for j in group)
        best = max(clusters,key=lambda u:row[u[0]][0])
        margin = 12*(row[best[0]][0] - max(x[1] for j,x in enumerate(row) if j not in best))
        choice = best[0] if len(best)==1 and best[0]!=3 else 6
        choices.append(choice if margin*10**6>S else -1)
        gaps.append(margin*10**10//S)
    return tuple(choices),tuple(gaps)


def partition(exam, reverse, first=65, limit=16000):
    todo=[(first,0)]
    seen=0
    output=[]
    while todo:
        low, high = todo.pop()
        if seen>=limit or low>=2**65:
            output.append((low,high,(-1,)*3,(0,)*3))
            continue
        values = exam.process(low,high)
        seen += 1
        y, gaps = decide(values)
        if -1 not in y or low==high:
            output.append((low,high,y,gaps))
        else:
            pivot = 2*low if not high else (2*low*high)//(low+high)
            pivot = max(low,pivot)
            assert not high or pivot<high
            sections = [(low,pivot),(pivot+1,high)]
            todo.extend(sections if reverse else sections[::-1])
    return sorted(output), seen
