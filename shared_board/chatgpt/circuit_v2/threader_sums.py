"""THREADER. Public recount of the supervised screen before free language."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from threader_cases import ARMS,COUNT,STEPS
from loom_counts import rows,buckets


def count(data):
    table=defaultdict(list)
    fits=buckets(data["fits"],"seed","arm")
    trials=buckets(data["contacts"],"seed","arm")
    traces=buckets(data["steps"],"seed","arm")
    assert set(fits)==set(trials)==set(traces)=={(i,a)for i in (1,2,3)for a in ARMS}
    for i,a in fits:
        r,=fits[i,a]
        s=trials[i,a]
        v=traces[i,a]
        comp=fits[i,"rc"][0]
        assert all(r[k]==comp[k]for k in ("writer","practice","exposure","schedule","input_hash","probe","source"))
        assert r["updates"]==len(v)==STEPS and r["replay"]==10
        assert r["parameters"]=={"rc":25239,"gru":24635}[a]
        assert [u["j"]for u in v]==list(range(1,1+STEPS))
        assert all(sorted(u["batch"]for u in v[j:j+COUNT])==list(range(COUNT))for j in range(0,len(v),COUNT))
        assert all(u["active"]==20 for u in v)and sum(u["n"]for u in v)==r["exposure"]
        assert len(s)==600 and [q["j"]for q in s]==list(range(600))
        assert all(q["turn"]==target["turn"]and q["expected"]==target["expected"]and q["site"]==target["site"]
                      for q,target in zip(s,trials[i,"rc"],strict=True))
        for q in s:
            assert q["action"]==int(q["out"]==q["expected"]and not q["tie"])
            assert q["focus"]==int(q["site"]<0 or (q["address"]==q["site"]and not q["equal"]))
            assert q["right"]==q["action"]*q["focus"]
        grouped=[s[j:j+25]for j in range(0,600,25)]
        quiet=[g[0]for g in grouped]
        blocks=[g[j:j+6]for g in grouped for j in range(1,25,6)]
        assert len(quiet)==24 and len(blocks)==96
        assert all([q["expected"]for q in x]==[2,3,4,3,1,1]for x in blocks)
        assert all(x[0]["site"]>0 and x[3]["site"]>0 and x[1]["site"]==x[2]["site"]==0 for x in blocks)
        assert all(x["expected"]==0 for x in quiet)
        pick=sum(b[0]["right"]for b in blocks)
        both=sum(b[1]["right"]*b[2]["right"]for b in blocks)
        table["screen"].append(dict(seed=i,arm=a,n=96,both=both,pick=pick,
             word=sum(b[0]["action"]for b in blocks),site=sum(b[0]["focus"]for b in blocks),
             switch=sum(b[3]["right"]for b in blocks),aside=sum(b[4]["action"]for b in blocks),
             end=sum(b[5]["action"]for b in blocks),neutral=sum(e["right"]for e in quiet),
             unwanted=sum(q["out"]>1 for q in s if q["expected"]==1),
             joint=sum(all(j["right"]for j in b)for b in blocks),pass_gate=int(both>=60 and pick>=60)))
    score=sum(u["pass_gate"]for u in table["screen"]if u["arm"]=="rc")
    table["admission"].append(dict(starts=score,test_writer=int(score>=2)))
    return table


def verify():
    data={k:list(rows(k,"threader"))for k in ("fits","contacts","steps")}
    recheck=count(data)
    for k,v in recheck.items():assert v==list(rows(k,"threader")),k
    print("THREADER",len(data["contacts"]),"intended-action checks",recheck["admission"])
    return recheck


if __name__=="__main__":verify()
