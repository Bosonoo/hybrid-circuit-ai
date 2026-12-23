"""Check all WICKER records against the fixed decks. Output only numbers and hashes."""
from collections import defaultdict
import math
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import wicker_cases as cases
import wicker_totals as t

HERE=Path(__file__).resolve().parent
ROOT=report.DATA.resolve()
assert t.FORMS==cases.TESTS and t.ARMS==cases.ARMS


def read(p):return report.read(p.relative_to(ROOT))
def digest(p):return cases.sha(p.read_bytes())


def compare(data,i,arm):
    path=ROOT/f"v2wicker{i}"/arm
    pre,fit,exam,replay=[read(path/(f+".json"))for f in ("pre","fit","exam","replay")]
    u,v=pre["proof"],fit["proof"]
    proof=exam["proof"]
    assert proof==replay["proof"] and proof["trained"]==digest(path/"fit.json")
    assert proof["model"]==v["trained"]!=v["settings"]["start"]
    assert digest(path/"point100.pt")==u["checkpoint"]
    assert digest(path/"model.pt")==v["weight"] and digest(path/"pre.json")==v["origin"]
    for k in ("training","settings","guard","restart"):assert u[k]==v[k]
    assert len(u["trace"])==110 and len(v["trace"])==924 and u["trace"][100:]==v["trace"][:10]
    s=u["settings"]
    assert s["seed"]==i and s["arm"]==arm and s["steps"]==1024 and s["teacher"]==3
    assert s["scripts"]=={k:digest(HERE/f"wicker_{k}.py")for k in ("cases","cell","run")}
    assert u["training"]["sequences"]==16384 and all(u["guard"][k]for k in ("matched","labels","blind"))
    key=dict(seed=i,arm=arm)
    for leg,values in enumerate((u["trace"],v["trace"])):
        for pos,(loss,norm,j,d,e)in enumerate(values,1):
            n=pos+100*leg
            assert math.isfinite(loss) and math.isfinite(norm) and 0<=min(j,d,e)<=max(j,d,e)<=16
            data["steps"].append(dict(**key,leg=leg,n=n,repeated=int(leg and n<=110),
                                     loss=loss,norm=norm,job=j,item=d,signal=e))
    worst=0.
    for p in t.FORMS:
        groups=list(cases.held(p))
        held=proof["held"][p]
        assert held["deck"]==cases.stamp(groups)and held["sequences"]==384
        for j,group in enumerate(groups):
            src=proof["records"][p][str(j)]
            worst=max(worst,src["delta"])
            assert set(src["reads"])==set(t.MODES if arm!="gru"else t.MODES[:1])
            if arm!="gru":assert src["reads"]["ordinary"]==src["reads"]["sham"]
            for k,z in src["reads"].items():
                assert len(z["answer"])==len(z["runner"])==len(z["margin"])==16
                data["receipts"].append(dict(**key,panel=p,j=j,mode=k,record=z["fingerprint"],
                                              proof=cases.stamp(z),serial=src["delta"]))
                for r,(ans,other,margins) in enumerate(zip(z["answer"],z["runner"],z["margin"],strict=True)):
                    answer=dict(zip(t.ROLES,ans,strict=True))
                    for n,a,b,m in zip(t.ROLES,ans,other,margins,strict=True):
                        assert 0<=a<12 and 0<=b<12 and a!=b and math.isfinite(m)and m>=0
                        answer[n+"_tie"]=int(not m)
                    target=group[r^(8 if k=="owner"else 4 if k=="usable"else 0)][1]
                    gold=group[r][1]
                    flags=t.mark(answer,target,gold)
                    data["answers"].append(dict(**key,panel=p,j=j,d=r//4,q=r%4,mode=k,
                            hero=gold[0],working=gold[1],target_job=target[0],target_item=target[1],
                            a=ans[0],b=ans[1],c=ans[2],x=answer["job_tie"],y=answer["item_tie"],z=answer["signal_tie"],
                            **flags))
    assert worst<.001
    data["fits"].append(dict(**key,params=s["params"],state=s["state"],setup=cases.stamp(s),
                  initial=s["start"],author=proof["model"],checkpoint=u["checkpoint"],anchor=u["anchor"],
                  replayed=u["restart"],pre=digest(path/"pre.json"),fit=proof["trained"],weights=v["weight"],
                  exam=digest(path/"exam.json"),replay=digest(path/"replay.json"),maxdiff=worst,
                  timing=pre["elapsed"]+fit["elapsed"],first=u["trace"][0][0],last=v["trace"][-1][0],
                  seconds=exam["elapsed"],repeat=replay["elapsed"],held=cases.stamp(proof["held"]),
                  **u["training"],**u["guard"]))


def emit():
    data=defaultdict(list)
    for i in (1,2,3):
        arms=[a for a in t.ARMS if (ROOT/f"v2wicker{i}"/a/"replay.json").is_file()]
        if arms:
            for a in arms:compare(data,i,a)
            assert len({r["deck"]for r in data["fits"]if r["seed"]==i})==1
            t.summary(data,i,arms)
    for k,values in data.items():
        for n in range(0,len(values),1900):
            report.output("wicker_%s_%02d.csv"%(k,n//1900+1),values[n:n+1900])
    print("WICKER",{k:len(v)for k,v in data.items()})


if __name__=="__main__":emit()
