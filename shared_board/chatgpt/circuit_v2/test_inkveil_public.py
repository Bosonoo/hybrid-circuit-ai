"""Reconstruct INKVEIL interference and donor counters without private tapes."""
import math,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from inkveil import TESTS,MODES,carve
from test_cabshift_public import ALPHABET,changes,rows,mark,stamp
from onward_scores import pair
import cabshift as base
import test_cabshift_public as prior


def encode(values):
    assert len(values)==len(TESTS)and all(-3<=x<23 for x in values)
    return "".join(ALPHABET[v+3]for v in values)


def decode(s):
    assert len(s)==len(TESTS)
    return dict(zip(TESTS,(ALPHABET.index(z)-3 for z in s),strict=True))


def thresholds(empty,aux,mean,resid,half):
    return int(empty>=243 and aux<=27 and mean<=27 and resid>=216 and resid-half>=54)


def derive(runs,items,refs,control,stories):
    table={(int(r["seed"]),r["arm"],int(r["j"])):r for r in stories}
    cells={(int(r["seed"]),r["arm"],int(r["j"])):r for r in control}
    spans={(int(r["seed"]),r["arm"]):r for r in refs}
    assert len(stories)==len(table)and len(cells)==len(control)and len(spans)==len(refs)
    assert runs and len(items)==270*len(runs)
    evidence,grades=[],[]
    seen=set()
    for index,r in enumerate(runs):
        i,a=int(r["seed"]),r["arm"]
        parent=spans[i,a]
        assert (i,a)not in seen and mark(r["writer"])==parent["writer"]
        seen.add((i,a))
        assert mark(r["control"])==parent["raw"]
        for k in ("exam","repeat","proof","code","contacts","average","reduction"):mark(r[k])
        assert int(r["maximum"])<86 and 0<int(r["peak"])<=6.5*2**30 and int(r["ticks"])>0
        assert 0<float(r["slowest"])<7200 and int(r["replay"])==1
        assert 0<=float(r["spread"])<=float(r["power"])<=1 and int(r["distinct"])in range(254)
        assert 0<=float(r["smallest"])<=float(r["separation"])<=math.sqrt(512)
        sample=items[270*index:270*index+270]
        assert stamp([[int(x["same"]),x["codes"]]for x in sample])==r["reduction"]
        first,ends,tapes=[],[],[]
        valid=equal=0
        for j,x in enumerate(sample):
            assert (int(x["seed"]),x["arm"],int(x["j"]))==(i,a,j)
            original=table[i,a,j]
            baseline=prior.decode(cells[i,a,j]["codes"])
            assert mark(x["source"])==original["record"]==cells[i,a,j]["source"]
            first.append(int(original["first"])==int(original["middle"]))
            ends.append(int(original["end"]))
            assert int(x["same"])in (-1,0,1)
            assert (int(x["same"])==-1)==(int(original["first"])<0)
            valid+=int(x["same"])>=0
            equal+=int(x["same"])==1
            z=decode(x["codes"])
            for q in ("live","there"):
                assert z[q,"native",False]==int(original[q])==baseline[q,0]
                for b in (False,True):
                    assert z[q,"sham",b]==z[q,"native",b]
                for k in ("empty","mean"):assert z[q,k,True]==z[q,k,False]
            tapes.append(z)
        tag=dict(seed=i,arm=a)
        scores={}
        for q in ("live","there"):
            for k in MODES:
                hot=[t[q,"native",False]for t in tapes]
                own=[t[q,k,False]for t in tapes]
                donor=[t[q,k,True]for t in tapes]
                fixed=changes(tag,q,k,hot,own,ends,first)
                bound=changes(tag,"swap",k,own,donor,ends,first)
                assert bound["pair_transfer"]<=fixed["pairs"]
                d=dict(**tag,prompt=q,intervention=k,correct=fixed["correct"],both=fixed["joint"],
                       perfect=fixed["pairs"],repairs=fixed["repairs"],spoils=fixed["spoils"],
                       stop=fixed["stop"],invalid=fixed["invalid"],tie=fixed["tie"],
                       same=fixed["unchanged"],opposite=bound["opponent"],
                       swapped_unchanged=bound["unchanged"],switched=bound["pair_transfer"])
                d["access"]=int(q=="there" and d["correct"]>=216 and d["perfect"]>=108 and d["switched"]>=100)
                evidence.append(d)
                scores[q,k]=d
        counts=[scores["live",k]["correct"]for k in ("empty","rest","mean","residual","half")]
        grades.append(dict(**tag,valid=valid,identical=equal,common=thresholds(*counts),
                anchor=scores["live","native"]["correct"],relief=counts[0]-scores["live","native"]["correct"],
                centring=counts[3]-counts[4],access=sum(scores["there",k]["access"]for k in MODES)))
    return dict(effects=evidence,decisions=grades)


def test():
    assert len(TESTS)==40 and len(set(TESTS))==40
    v=[i%26-3 for i in range(40)]
    assert list(decode(encode(v)).values())==v
    assert carve([[1,3,4],[1,2,5,6]],[[1,2,4],[1,7,5,6]])==1
    try:carve([[1,2,4]],[[1,3,5]])
    except ValueError:pass
    else:raise AssertionError("accepted a second change")
    assert thresholds(243,27,27,216,162)==1
    for j,d in enumerate((-1,1,1,-1,1)):
        q=[243,27,27,216,162]
        q[j]+=d
        assert thresholds(*q)==0
    print("INKVEIL intervention masks, exposure and threshold checks passed")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    test()
    if sys.argv[1:]!=["test"]:
        answers=derive(rows("runs","inkveil"),rows("items","inkveil"),
            rows("runs","cabshift"),rows("items","cabshift"),rows("onward","milepost"))
        for k,t in answers.items():
            assert [{p:str(q)for p,q in r.items()}for r in t]==rows(k,"inkveil")
        print("INKVEIL",len(answers["decisions"]),"endpoint(s) verified")
