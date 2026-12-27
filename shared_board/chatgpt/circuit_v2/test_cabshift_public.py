"""Reconstruct all CABSHIFT second-answer counts from matched station outcomes."""
from pathlib import Path
from math import factorial
from itertools import permutations
import sys,hashlib,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
from cabshift import GROUPS,BITS,SWAPS,TESTS,study,o
from test_carriage_public import rows
from onward_scores import pair,mark,DECK

# Codes are output indices. This is never an input alphabet for the learner.
ALPHABET="0123456789abcdefghijklmnop"
assert len(ALPHABET)==26 and len(o.t.LETTERS)==23
VIEWS=("effects","allocation","decisions")


def stamp(xs):
    return hashlib.sha256(json.dumps(xs,sort_keys=True,allow_nan=False).encode()).hexdigest()


def encode(values):
    assert len(values)==len(TESTS) and all(-3<=v<=22 for v in values)
    return "".join(ALPHABET[v+3]for v in values)


def decode(codes):
    assert len(codes)==len(TESTS)
    return dict(zip(TESTS,[ALPHABET.index(c)-3 for c in codes],strict=True))


def allocate(results):
    """Sum of marginal gains across 720 orders, exact before division."""
    assert set(results)==set(range(64))
    y=[]
    for flag in BITS:
        t=0
        for s in range(64):
            if not s&flag:
                n=s.bit_count()
                t+=factorial(n)*factorial(5-n)*(results[s|flag]-results[s])
        y.append(t)
    assert sum(y)==720*(results[63]-results[0])
    return y


def qualify(hot,cold,only,reciprocal,lost):
    gap=cold-hot
    return int(cold>=243 and gap>=54 and 10*(only-hot)>=7*gap and
               2*(cold-reciprocal)>=gap and lost<=3)


def changes(j,kind,key,source,new,ends,first):
    baseline=[x==y for x,y in zip(source,ends,strict=True)]
    after=[x==y for x,y in zip(new,ends,strict=True)]
    repaired=sum(a and not b for a,b in zip(after,baseline))
    spoiled=sum(b and not a for a,b in zip(after,baseline))
    assert sum(after)-sum(baseline)==repaired-spoiled
    both=[v and w for v,w in zip(first,after,strict=True)]
    good=[first[i]and baseline[i]and new[i]==ends[i^1]for i in range(len(new))]
    return dict(**j,kind=kind,bits=key,total=270,correct=sum(after),first=sum(first),
             joint=sum(both),pairs=pair(both),repairs=repaired,spoils=spoiled,
             invalid=sum(x==-1 for x in new),stop=sum(x==-2 for x in new),
             tie=sum(x==-3 for x in new),unchanged=sum(x==y for x,y in zip(source,new)),
             opponent=sum(v==ends[i^1]for i,v in enumerate(new)),
             pair_transfer=pair(good)if kind=="swap"else "")


def derive(runs,items,previous,source):
    assert runs and len(items)==len(runs)*270
    by={(int(r["seed"]),r["arm"]):r for r in source}
    table={(int(r["seed"]),r["arm"],int(r["j"])):r for r in previous}
    assert len(previous)==len(table)and len(by)==len(source)
    seen=set()
    result={v:[]for v in VIEWS}
    deck=o.t.seats()[2]
    for k,ref in enumerate(runs):
        i,a=int(ref["seed"]),ref["arm"]
        assert i in (1,2,3)and a in study.ARMS and (i,a)not in seen
        seen.add((i,a))
        ht=by[i,a]
        assert mark(ref["writer"])==ht["writer"]and ht["onward"]==DECK
        assert ref["parent_exam"]==ht["exam"]and ref["parent_repeat"]==ht["repeat"]
        for name in ("exam","repeat","raw","code","reduction"):mark(ref[name])
        assert int(ref["replay"])==1 and int(ref["peak"])<=6.5*2**30
        assert int(ref["maximum"])<86 and 0<float(ref["slowest"])<7200 and int(ref["ticks"])>0
        block=items[270*k:270*k+270]
        assert stamp([x["codes"]for x in block])==ref["reduction"]
        values,first,ends=[],[],[]
        for j,((x,y),line)in enumerate(zip(o.cases(),block,strict=True)):
            assert (int(line["seed"]),line["arm"],int(line["j"]))==(i,a,j)
            r=table[i,a,j]
            assert (int(r["first_i"]),int(r["next_i"]))==(x,y)
            assert mark(line["source"])==r["record"] and int(r["end"])==deck[y][2]
            first.append(int(r["first"])==deck[x][2])
            ends.append(deck[y][2])
            z=decode(line["codes"])
            for prompt,q in (("live","separate"),("there","empty0")):
                assert z[prompt,0]==int(r[prompt]) and z[prompt,63]==int(r[q])
            assert z["swap",0]==int(r["there"])and z["swap",63]==int(table[i,a,j^1]["there"])
            values.append(z)
        assert all(ends[j]!=ends[j^1]for j in range(270))
        detail={}
        tag=dict(seed=i,arm=a)
        for kind,b in TESTS:
            q="there"if kind=="swap"else kind
            baseline=[v[q,0]for v in values]
            row=changes(tag,kind,b,baseline,[v[kind,b]for v in values],ends,first)
            detail[kind,b]=row
            result["effects"].append(row)
        for q in ("live","there"):
            t={k:detail[q,k]["correct"]for k in range(64)}
            y=allocate(t)
            for bit,name,weight in zip(BITS,GROUPS,y,strict=True):
                solo,recip=t[bit],t[63^bit]
                missed=detail[q,bit]["spoils"]
                result["allocation"].append(dict(**tag,prompt=q,state=name,bits=bit,intact=t[0],
                           cold=t[63],restore_one=solo,carry_only=recip,orders_720=weight,
                           average=f"{weight/720:.6f}"))
                if q=="live":
                    result["decisions"].append(dict(**tag,state=name,recovered=solo-t[0],lost=missed,
                        reproduced_loss=t[63]-recip,explicit_deficit=t[63]-t[0],
                        candidate=qualify(t[0],t[63],solo,recip,missed),
                        switches=detail["swap",bit]["pair_transfer"],
                        transferred=int(detail["swap",bit]["pair_transfer"]>=108)))
    return result


def test():
    assert len(TESTS)==139 and len(set(TESTS))==139
    v=[(i%26)-3 for i in range(len(TESTS))]
    assert list(decode(encode(v)).values())==v
    assert qualify(40,240,220,84,2)==qualify(50,250,200,200,2)==0
    assert qualify(50,250,190,150,3)==1 and qualify(50,250,190,150,4)==0
    assert qualify(50,250,189,150,3)==0 and qualify(50,250,190,151,3)==0
    s={i:(7*i+111)%271 for i in range(64)}
    expected=[0]*6
    for order in permutations(range(6)):
        b=0
        for k in order:
            expected[k]+=s[b|BITS[k]]-s[b]
            b|=BITS[k]
    assert allocate(s)==expected
    correct=[0,1]*135
    y=changes({},"swap",63,correct,correct[::-1],correct,[True]*270)
    assert y["spoils"]==270 and y["repairs"]==0 and y["pair_transfer"]==135
    print("CABSHIFT station encoding, 720 allocation orders, switch and deficit thresholds verified")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    test()
    if sys.argv[1:]!=["test"]:
        tables=derive(rows("runs","cabshift"),rows("items","cabshift"),
                      rows("onward","milepost"),rows("trips","milepost"))
        for k,vs in tables.items():
            assert [{p:str(q)for p,q in r.items()}for r in vs]==rows(k,"cabshift")
        print("CABSHIFT",len(tables["effects"])//139,"writer endpoints replayed")
