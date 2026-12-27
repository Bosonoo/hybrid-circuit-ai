"""MARQUETRY. Full question groups from public diagnostic records."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import marquetry_cases as c
from loom_counts import rows,buckets

PIN="c460a5ececca3deea647f1f4d6721f8829e483988b2aa547787c98b794d60888"
STUDY="marquetry"
COUNTS=("fits","contacts","steps")


def checks(data):
    fits=buckets(data["fits"],"seed","arm")
    steps=buckets(data["steps"],"seed","arm")
    history=buckets(data["contacts"],"seed","arm")
    assert set(fits)==set(steps)=={(i,a)for i in (1,2,3)for a in c.ARMS}
    assert set(history)=={(i,a)for i in (1,2,3)for a in c.FITS}
    deck=c.deck()
    assert c.pin(deck)==PIN
    for key,(fit,)in fits.items():
        i,a=key
        ref=fits[i,"mean"][0]
        assert all(fit[k]==ref[k]for k in
                   ("writer","practice","schedule","exposure","payload","source","exam","repeat"))
        if a=="return":assert fit["initial"]==ref["initial"]and fit["parameters"]==ref["parameters"]
        assert fit["parameters"]==(25243 if a=="gru"else 25911)
        s=steps[key]
        assert len(s)==fit["updates"]==c.STEPS and fit["replay"]==10
        assert [v["j"]for v in s]==list(range(1,c.STEPS+1))
        assert all(sorted(v["batch"]for v in s[j:j+c.COUNT])==list(range(c.COUNT))for j in range(0,c.STEPS,c.COUNT))
        assert all(v["active"]==34 and v["addresses"]<=34 and v["right"]<=48 for v in s)
        assert sum(v["n"]for v in s)==fit["exposure"]and fit["model"]==s[-1]["model"]
    summaries=[]
    groups=[]
    contrasts=[]
    gate=[]
    for i in (1,2,3):
        complete={}
        passed={}
        for a in c.FITS:
            allrows=history[i,a]
            assert len(allrows)==len(deck)*9
            for n,(panel,idx,_,_,order,front,quiz)in enumerate(deck):
                block=allrows[9*n:9*n+9]
                for k,(q,(t,y,w))in enumerate(zip(block,quiz,strict=True)):
                    assert (panel,idx,k,y,w,c.pin(t))==tuple(q[v]for v in ("panel","j","k","label","site","prompt"))
                    assert q["action"]==int(y==q["act"]and not q["tie"])
                    assert q["focus"]==int(w==-1 or (q["where"]==w and not q["equal"]))
                    assert q["right"]==q["action"]*q["focus"]
                    if a=="cut":
                        ref=history[i,"return"][9*n+k]
                        assert all(q[v]==ref[v]for v in ("where","equal","loc","focus"))
                def good(metric):return int(all(q[metric]for q in block[:4]))
                groups.append(dict(seed=i,arm=a,panel=panel,j=idx,order=order,front=front,
                    actions=good("action"),sites=good("focus"),all4=good("right"),
                    matches=sum(z["right"]for z in block[:4]),hush=block[4]["right"],
                    direct=block[5]["right"]*block[6]["right"],ref=block[7]["right"]*block[8]["right"]))
            scores=[]
            for p in c.GROUPS:
                trials=[q for q in groups if q["seed"]==i and q["arm"]==a and q["panel"]==p]
                assert len(trials)==48
                y={name:sum(q[name]for q in trials)for name in
                    ("actions","sites","all4","matches","hush","direct","ref")}
                y["before"]=sum(q["all4"]*q["front"]for q in trials)
                y["after"]=y["all4"]-y["before"]
                complete[a,p]=tuple(q["all4"]for q in trials)
                summaries.append(dict(seed=i,arm=a,panel=p,**y))
                scores.append(y)
            passed[a]=int(scores[0]["all4"]>=24 and scores[1]["all4"]>=12)
            gate.append(dict(seed=i,arm=a,entry=passed[a],
                    accuracy=int(all(s["all4"]>=limit for s,limit in zip(scores[:3],(36,24,24),strict=True))),
                    retention=int(all(s["hush"]>=40 and min(s["ref"],s["direct"])>=32 for s in scores))))
        for p in c.GROUPS:
            current=complete["return",p]
            for a in ("earlier","mean","cut","gru"):
                comparison=complete[a,p]
                gain=sum(n>o for n,o in zip(current,comparison))
                lost=sum(n<o for n,o in zip(current,comparison))
                contrasts.append(dict(seed=i,panel=p,vs=a,gain=gain,lost=lost,net=gain-lost))
    starts={a:sum(t["entry"]for t in gate if t["arm"]==a)for a in ("mean","return")}
    evidence=int(all(y["net"]>=8 for y in contrasts if y["panel"]in ("nouns","wording")and y["vs"]in ("mean","cut")))
    return dict(units=groups,screen=summaries,checks=gate,contrasts=contrasts,
                admission=[dict(average=starts["mean"],selective=starts["return"],
                   admit=int(max(starts.values())>=2),advantage=evidence,
                   passes=int(evidence and all(v["accuracy"]*v["retention"]for v in gate if v["arm"]=="return")))])


def verify():
    report=checks({k:list(rows(k,STUDY))for k in COUNTS})
    for k,t in report.items():assert t==list(rows(k,STUDY)),k
    print("MARQUETRY",report["admission"],len(report["units"]),"bundles")
    return report


if __name__=="__main__":verify()
