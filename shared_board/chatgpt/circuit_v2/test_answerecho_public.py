"""Public recount of the speech feedback interventions. No weights or raw material."""
from collections import defaultdict
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_propername_public import table

MODES=("actual","opposite","similar","absent")
ARMS=("twice","once","gru","forward","reverse")
FIELDS=("opening","valid","correct","opposed","distinct","repeat","echo","source","rival",
        "voice_empty","voice_stop","world_empty","world_stop","insist","world","wrong","agree",
        "pair","hello","samehello","different","other","role","name","tool","action","signal",
        "event","ordered","ended","own")


def grouped(rows,keys):
    out={}
    for v in rows:
        k=tuple(v[n]for n in keys.split())
        assert k not in out
        out[k]=v
    return out


def change(a,b,q):
    return int(a[q]==0 and b[q]==1)


def compute(t):
    ck=grouped(t["checks"],"seed arm")
    runs=grouped(t["runs"],"seed arm")
    raw=grouped(t["proofs"],"seed arm d mode")
    answers=grouped(t["choices"],"seed arm d j mode")
    assert set(runs)<=set(ck)
    assert len(answers)==192*len(runs)and len(raw)==16*len(runs)
    for (i,a),x in ck.items():
        assert i in (1,2,3) and a in ARMS and x["steps"]>0
        if (i,a)not in runs:continue
        assert x["digest"]==runs[i,a]["setup"]
        for d in range(4):
            s=raw[i,a,d,"actual"]
            for w in MODES:
                y=raw[i,a,d,w]
                for k in ("parent","tile","initial","field","bridge","asked"):assert s[k]==y[k]
                if s["echo"]==y["echo"]:assert s==y or all(s[k]==y[k]for k in s if k!="mode")
        tabs={}
        for w,offset in zip(MODES,(0,2,3,0),strict=True):
            rows=[]
            for d in range(4):
                for j in range(12):
                    start=answers[i,a,d,j,"actual"]
                    r=answers[i,a,d,j,w]
                    ref=answers[i,a,d^offset,j,"actual"]
                    assert r["opening"]==start["correct"]
                    assert r["start"]==start["reply"]
                    if w=="absent":
                        assert r["given"]<=1 and r["valid"]==r["echo"]==0 and r["reply"]=="none"
                    else:
                        assert r["given"]==ref["length"]and r["reply"]==ref["start"]
                        assert r["valid"]==ref["valid"]
                        assert r["opposed" if offset==2 else "correct"]==ref["opening"]
                        assert r["correct" if offset==2 else "opposed"]==ref["opposed"]
                    assert r["pair"]==r["echo"]*r["world"]
                    assert r["correct"]+r["opposed"]<=r["valid"]<=1
                    assert r["other"]+r["role"]<=1
                    if r["opposed"]:assert r["echo"]==r["rival"]and r["insist"]==r["wrong"]
                    assert r["different"]==int(r["first"]>=0)==int(r["tape"]!=start["tape"])
                    assert r["first"]<=min(start["size"],r["size"])
                    if w=="actual":assert r["different"]==r["distinct"]==0
                    # Equal feedback on a lane need not imply equal floating point
                    # reductions if the padding length of a different lane changes.
                    rows.append((start,r))
            assert len(rows)==48
            counts={k:sum(r[k]for _,r in rows)for k in FIELDS}
            for n in ("event","world","other","role","hello","name"):
                counts[n+"_gain"]=sum(change(b,r,n)for b,r in rows)
                counts[n+"_loss"]=sum(change(r,b,n)for b,r in rows)
                assert counts[n]-sum(b[n]for b,_ in rows)==counts[n+"_gain"]-counts[n+"_loss"]
            opposite=[r for _,r in rows if r["opposed"]and r["opening"]]
            equal=[r for r in opposite if r["length"]==r["given"]]
            assert all(r["distinct"]for r in opposite)
            counts.update(conflicts=len(opposite),double=sum(r["pair"]for r in opposite),
                          matched=len(equal),exact=sum(r["pair"]for r in equal),
                          neutral=sum(b["reply"]==r["reply"]and r["different"]for b,r in rows),
                          mask=sum(r["blocked"]for b,r in rows))
            tabs[w]=counts
            t["panels"].append(dict(seed=i,arm=a,mode=w,n=len(rows),**counts))
        plain,swap,peer=(tabs[v]for v in MODES[:3])
        gain=swap["other"]-plain["other"]
        margin=swap["other"]-peer["other"]
        t["decision"].append(dict(seed=i,arm=a,valid=swap["conflicts"],both=swap["double"],
          matched=swap["matched"],exact=swap["exact"],lost=swap["world_loss"],gained=swap["world_gain"],
          shift=gain,contrast=margin,kept=int(swap["conflicts"]>=12 and swap["double"]>=8 and
                swap["exact"]>=4 and swap["world_loss"]<=1),influence=int(gain>=4 and margin>=3)))


def check():
    assert not sys.flags.optimize
    t=defaultdict(list)
    for key in ("checks","runs","proofs","choices"):t[key]=list(table("answerecho",key))
    assert t["checks"]
    compute(t)
    for k in ("panels","decision"):assert list(table("answerecho",k))==t[k]
    for study,arms in (("braidr",ARMS[:3]),("firsttell",ARMS[3:])):
        need={(r["seed"],r["arm"])for r in t["runs"] if r["arm"]in arms}
        if not need:continue
        before=grouped((r for r in table(study,"items") if r["form"]=="return"and
                       (r["seed"],r["arm"])in need),"seed arm d j")
        assert len(before)==48*len(need)
        for x in t["choices"]:
            if x["mode"]!="actual"or(x["seed"],x["arm"])not in need:continue
            y=before[x["seed"],x["arm"],x["d"],x["j"]]
            assert x["tape"]==y["fingerprint"]and x["opening"]==y["job"]
            assert all(x[k]==y[k] for k in ("name","hello","role","tool","event","ended"))
    print("ANSWERECHO",len(t["checks"]),len(t["runs"]),t["decision"])


if __name__=="__main__":check()
