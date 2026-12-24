"""Interpret bag and coat measurements using names 0 through 5 only."""
import sys,math,re
from collections import defaultdict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_propername_public import table
from test_flyswap_public import answer
from flytaler_cases import pairs

MODES=("hard","cross")
CLOCKS=("ordinary","both")
PANELS=("fresh","broken","after","burst")
NUMBER=dict(raw=0,bag=13,coat=14)
BRANCHES=tuple(a+"_"+b for a in ("bag","coat")for b in NUMBER)+("perfect",)


def facts(side):
    def view(path):return path if side=="bag"else tuple((z+15)%30 for z in path)
    result=[]
    for pair in pairs():
        truth=["".join("abcdef"[answer(j,view(path[:k]))]for path in pair for j in range(6))for k in range(13)]
        result.append("".join(truth)+truth[-1])
    return result


def grade(t):
    base={v["seed"]:v for v in table("flygap","runs")if v["arm"]=="slots"}
    key=lambda v:tuple(v[k]for k in ("seed","mode","clock","panel"))
    block={key(v)+(v["j"],):v for v in table("flygap","blocks")if v["arm"]=="slots"}
    ref={key(v)+(v["j"],):v for v in table("flygap","groups")if v["arm"]=="slots"}
    by={key(v)+(v["j"],):v for v in t["blocks"]}
    assert len(by)==len(t["blocks"])
    err=defaultdict(list)
    for v in t["faults"]:err[key(v)+(v["j"],)].append(v)
    rows=defaultdict(list)
    for v in t["tests"]:rows[key(v)+(v["branch"],)].append(v)
    runs=set()
    targets={s:facts(s)for s in ("bag","coat")}
    for x in t["runs"]:
        i=x["seed"]
        assert i in (1,2,3) and i not in runs
        runs.add(i)
        parent=base[i]
        assert x["source"]==parent["replay"] and x["holder"]==parent["relay"]
        assert all(x[k]==parent[k]for k in ("rc","gru"))
        for mode in MODES:
            for clock in CLOCKS:
                for panel in PANELS:
                    mark=dict(seed=i,mode=mode,clock=clock,panel=panel)
                    k=key(mark)
                    hits=defaultdict(set)
                    counts=defaultdict(set)
                    mistakes=defaultdict(int)
                    kinds=defaultdict(int)
                    for j in range(6):
                        g=k+(j,)
                        a=by.pop(g)
                        z=block[g]
                        assert all(z[f]==a[f]for f in ("reader","levels","judge","seen"))
                        comparisons=err.pop(g)
                        assert [(v["kind"],v["order"])for v in comparisons]==[(i,o)for i in (13,14)for o in (0,1)]
                        record=[ref[k+(n,)]for n in range(j*4,j*4+4)]
                        assert a["opening"]==48-sum(v["opening"]for v in record)
                        assert a["extra"]==sum(v["extra"]for v in record)
                        assert sum(v["n"]for v in comparisons)==576
                        for col,src in (("fault","events"),("miss","kinds"),("people","people")):
                            assert sum(v[col]for v in comparisons)==576-sum(v[src]for v in record)
                        for v in comparisons:
                            assert 0<=v["people"]==v["new"]+v["lost"]+v["both"]<=v["fault"]<=v["n"]
                            assert 0<=v["miss"]<=v["fault"]
                            mistakes[v["kind"]]+=v["people"]
                            kinds[v["kind"]]+=v["miss"]
                    for br in BRANCHES:
                        side="bag"if br.startswith("bag")else"coat"
                        raw=rows.pop(k+(br,))
                        assert [v["j"]for v in raw]==list(range(24))
                        steps=all_steps=final=late=corrected=spoiled=tie=0
                        lags=[0]*14
                        for j,(v,w)in enumerate(zip(raw,targets[side],strict=True)):
                            text=v["choices"]
                            assert re.fullmatch("[abcdefx]{168}",text)
                            if br=="bag_raw":
                                p=ref[k+(j,)]
                                assert p["before"]==text[-24:-12]and p["answer"]==text[-12:]
                            if text[-12:]==w[-12:]:hits[br].add(j)
                            for n in range(12):
                                test=[a==b for a,b in zip(text[n::12],w[n::12])]
                                if test[-1]:counts[br].add((j,n))
                                else:tie+=int(text[-12+n]=="x")
                                lags[test.index(False)if not all(test)else 13]+=1
                                steps+=sum(test)
                                final+=test[-1]
                                late+=test[-2]
                                corrected+=test[-1]and not test[-2]
                                spoiled+=not test[-1]and test[-2]
                                all_steps+=all(test)
                        assert final==len(counts[br])==late+corrected-spoiled
                        origin=side+"_raw"
                        t["summary"].append(dict(**mark,branch=br,whole=len(hits[br]),answers=final,
                            tie=tie,steps=steps,always=all_steps,opening=288-lags[0],early=late,
                            repairs=corrected,spoils=spoiled,new=len(counts[br]-counts[origin]),
                            lost=len(counts[origin]-counts[br]),**{"step"+str(n):lags[n]for n in range(13)},
                            question=lags[-1]-all_steps))
                    n=lambda br:len(hits[br])
                    recover=n("coat_coat")-n("coat_raw")
                    harm=n("bag_raw")-n("bag_coat")
                    delta=n("bag_raw")-n("coat_raw")
                    t["decision"].append(dict(**mark,bag_errors=mistakes[13],coat_errors=mistakes[14],
                        bag_kind=kinds[13],coat_kind=kinds[14],bags=n("bag_raw"),coats=n("coat_raw"),ideal=n("perfect"),
                        gap=delta,repair=recover,harm=harm,direct=n("bag_bag")-n("bag_raw"),
                        specific=int(n("perfect")>=20 and delta>=8 and recover>=8 and harm<=2)))
    assert not (rows or by or err)


def check():
    assert not sys.flags.optimize
    t=defaultdict(list)
    for k in ("runs","blocks","faults","tests"):t[k]=list(table("flylining",k))
    grade(t)
    for k in ("summary","decision"):assert t[k]==list(table("flylining",k)),k
    print("FLYLINING",len(t["runs"]),len(t["tests"]),sum(z["specific"]for z in t["decision"]))


if __name__=="__main__":check()
