"""ROWSLICE exact finite comparisons. Start at this file's directory.

python -I -B rowslice_study.py
python -I -B rowslice_study.py --reverse
Only --write may create a missing file. It refuses different existing bytes.
"""
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
import argparse
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from rowslice import (orbit_partition, fractional, limiting, witnesses, pack, layer,
                      ordered, verify_witness, compressed, incidence_cost,
                      diagonal)
from rowslice_bits import bounds
from sourcehull_study import setup, csv_file
from gapcurve_exact import measured
from allrival import harms

HIGH=(F(1,2),F(2,3))
ALL=(F(1,4),*HIGH,F(9,10))


def check_orbit(L,R,mask,mult,words):
    tau,opt = fractional(words)
    K = len(words)
    q = max(2,tau) if K>=2 else 1
    marks = pack(words)
    assert 1<=len(marks)<=tau<=min(L,K)
    for t in ALL if R==2 else HIGH:
        check = t in HIGH
        val, budget = ordered(words,t,check)
        u = limiting(t,q)
        assert val==u,(words,t,u,val)
        bank = witnesses(words,R,t,tau,opt)
        gap = verify_witness(words,R,bank,t,u)
        codes = []
        if check:
            for s in range(1,min(L,K)+1):
                limit = limiting(t,s)
                assert budget[s]>=limit
                tight = budget[s]==limit
                predicted = (s<=2 or len(marks)>=s)
                assert tight==predicted,(words,t,s,budget[s],limit)
                if tight:
                    if s==2:
                        points=witnesses(words,R,t,F(2),())
                    else:
                        points=compressed(words,R,t,marks[:s])
                    assert len(points)==s
                    verify_witness(words,R,points,t,limit)
                codes.append(int(tight))
        yield dict(length=L,rivals=R,mask=mask,mult=mult,words=K,integral=len(marks),
                   fractional=str(tau),q=str(q),t=str(t),u=str(u),gain=str(gap),
                   rows=len(bank),tight=sum(x<<j for j,x in enumerate(codes)) if codes else -1)


def test_composition(L,r,t):
    words = layer(L,r)
    u=incidence_cost(L,r,t)
    data = diagonal(L,r,t)
    assert len(data)==L
    for w in words:
        ids=[j for j,v in enumerate(w) if v==1]
        point=tuple(sum(data[i][j] for i in ids)/r for j in range(2*L))
        assert all(point[2*j] == (t if w[j]==1 else max(0,2*t-1)) for j in range(L))
        assert all(point[2*j+w[j]-1]>=t for j in range(L))
    assert measured(data,harms(words,2)) == (u,u,t)
    return dict(length=L,r=r,t=str(t),u=str(u),words=len(words),rows=len(data))


def test_negative():
    # Every pair of blocks of different colors intersects on the full square.
    W=((1,1),(1,2),(2,1),(2,2))
    tau,pick=fractional(W)
    assert tau==1 and len(pack(W))==1
    v,_=ordered(W,F(1,2))
    assert v==F(1,4)<limiting(F(1,2),tau)
    verify_witness(W,2,witnesses(W,2,F(1,2),tau,pick),F(1,2),v)


def studies(reverse):
    test_negative()
    trials = []
    for L,R in [(2,3),(3,2),(4,2)]:
        trials.extend((L,R,mask,times,W) for mask,times,W in orbit_partition(L,R))
    if reverse:
        trials.reverse()
    data = []
    for k,case in enumerate(trials):
        data.extend(check_orbit(*case))
        if k%50==0:
            print(k+1,'of',len(trials),flush=True)
    data.sort(key=lambda x:(x['length'],x['mask'],F(x['t'])))
    verify = [(n,2,t) for n in range(5,11) for t in ALL]
    sizes = [2**a for a in range(3,15)]
    if reverse:
        verify.reverse()
        sizes.reverse()
    layers = [test_composition(*row) for row in verify]
    layers.sort(key=lambda x:(x['length'],F(x['t'])))
    info = [bounds(n,n//4,F(1,4),F(1,2)) for n in sizes]
    info.sort(key=lambda x:x['length'])
    return {'orbits':data,'constant':layers,'bits':info}


def counts(data):
    for L in (2,3,4):
        keep=[r for r in data['orbits'] if r['length']==L and r['t']=='1/2']
        by=Counter()
        for x in keep:
            by[(x['integral'],x['q'])]+=x['mult']
        print(L,len(keep),sum(by.values()),sorted(by.items()))
    print('finite bounds',[(x['length'],x['lower'],x['upper']) for x in data['bits']])


def main():
    setup()
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--reverse',action='store_true')
    ap.add_argument('--write',action='store_true')
    args=ap.parse_args()
    start=time.perf_counter()
    result=studies(args.reverse)
    for kind,data in result.items():
        csv_file(data,HERE/'metrics'/('rowslice_'+kind+'_001.csv'),args.write)
    counts(result)
    print('seconds',format(time.perf_counter()-start,'.3f'),flush=True)


if __name__=='__main__':
    main()
