"""FRONTSTEP. Check target-blind branches and recount the paired opening comparisons offline."""
from collections import defaultdict
from pathlib import Path
import sys,re,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_propername_public import table

BRANCHES=("usual","say","fresh","ask","quiet")
NAMES=("visible","read","answered","right","delivered","correct","rival","other","quiet",
       "proposed","effect","bad","blank","dry","held","fields","attempts","elapsed")


def group(t):
    turns={}
    for z in t["turns"]:
        key=z["seed"],z["panel"],z["j"],z["branch"]
        assert key not in turns and z["branch"]in BRANCHES
        assert z["seed"]in (1,2,3)and z["panel"]in ("earlier","paired")and z["j"]in range(8)
        raw=z["raw"]
        assert raw in (-1,0,1,2)
        assert int(raw>=0)==z["accepted"]
        probs=[float(z[p])for p in ("resting","saying","drawing")]
        assert all(math.isfinite(x)and 0<=x<=1 for x in probs)
        if raw>=0:
            assert abs(sum(probs)-1)<.000001 and raw==probs.index(max(probs))
        else:assert sum(probs)==0
        for k in ("screen","case_file","layout","before","full","target","heard","actions","delivered_text"):
            assert re.fullmatch("[0-9a-f]{64}",z[k])
        forced=int(z["branch"]in ("say","ask")and raw>=0 and raw!=1)
        assert z["force"]==forced
        if raw>=0:assert z["mode"]==(1 if forced else raw)
        assert z["read"]==int(z["visible"]and z["edge"]==z["accepted"]==1)
        assert z["proposed"]==int(bool(z["active"]or z["speech"]))
        assert z["effect"]==int(bool(z["attempts"]or z["applied"]or z["typed"]or z["submitted"]or z["marks"]))
        assert z["quiet"]==int(z["read"]and not(z["proposed"]or z["effect"]or z["bad"]))
        assert z["bad"]==int(any(z[k]for k in ("opened","held","fields","blocked","missing"))or
                             z["attempts"]!=z["applied"])
        assert z["answered"]==int(z["submitted"]>0)
        assert z["dry"]==int(z["proposed"]and not z["delivered"])
        assert z["blank"]==int(z["read"]and z["mode"]==0 and z["reason"]=="still"and
                                  not z["proposed"]and not z["effect"])
        if z["branch"]!="quiet":
            assert z["correct"]==z["read"]*z["delivered"]*z["right"]*int(z["reason"]!="time"and not z["blocked"])
            assert z["rival"]+z["other"]+z["correct"]==z["delivered"]
        else:assert z["force"]==z["right"]==z["correct"]==z["rival"]==z["other"]==0
        turns[key]=z
    assert len(turns)==len(t["runs"])*80
    for r in t["runs"]:
        i=r["seed"]
        assert sum(v["elapsed"]for k,v in turns.items()if k[0]==i)==r["steps"]
        decks=defaultdict(list)
        for p in ("earlier","paired"):
            for j in range(8):
                sub={b:turns[i,p,j,b]for b in BRANCHES}
                assert len({v["screen"]for v in sub.values()})==3 and len({v["target"]for v in sub.values()})==3
                for x,y in (("usual","say"),("fresh","ask")):
                    a,b=sub[x],sub[y]
                    for k in ("layout","target","screen","before","full","heard","first_cue","decision",
                              "raw","resting","saying","drawing"):
                        assert a[k]==b[k]
                    if not b["force"]:
                        assert all(b[k]==a[k] for k in a if k!="branch")
                for b in BRANCHES:
                    decks[p,b].append(sub[b])
                    decks["all",b].append(sub[b])
        for p in ("earlier","paired","all"):
            for b in BRANCHES:
                rows=decks[p,b]
                k="fresh"if b=="ask"else "usual"
                twins=decks[p,k]
                count=lambda cond:sum(int(cond(x,y))for x,y in zip(twins,rows))
                double=-1
                if p=="paired":
                    field="quiet"if b=="quiet"else"correct"
                    double=sum(u[field]*v[field]for u,v in zip(rows[::2],rows[1::2]))
                t["panels"].append(dict(seed=i,panel=p,branch=b,n=len(rows),
                      **{k:sum(z[k]for z in rows)for k in NAMES},
                      pairs=double,repair=count(lambda x,y:y["correct"]and not x["correct"]),
                      spoil=count(lambda x,y:x["correct"]and not y["correct"]),
                      recovered=count(lambda x,y:x["blank"]and y["correct"]),
                      extra=count(lambda x,y:y["bad"]and not x["bad"])))
        view={(q["panel"],q["branch"]):q for q in t["panels"]if q["seed"]==i}
        old=view["all","usual"]
        said=view["all","say"]
        q=view["all","quiet"]
        assert old["correct"]+old["blank"]==16 and old["blank"]==(10,11,9)[i-1]
        assert old["correct"]==old["answered"]
        short=(said["recovered"]*2>=old["blank"]and not said["spoil"]and not said["extra"])
        both=min(view["paired",b]["pairs"]for b in ("say","ask"))
        t["decisions"].append(dict(seed=i,free=old["correct"],quiet=old["blank"],
             spoke=said["correct"],rescued=said["recovered"],rival=said["rival"],
             other=said["other"],wording=view["all","fresh"]["correct"],changed=view["all","ask"]["correct"],
             weakest=both,illegal=q["proposed"],acted=q["effect"],substantial=int(short),
             strong=int(short and both>=3 and not any(view["all",b]["bad"]or view["all",b]["dry"]
                                                            for b in ("say","ask")))))


def check():
    t=defaultdict(list)
    for k in ("runs","turns"):t[k]=list(table("frontstep",k))
    group(t)
    for k in ("panels","decisions"):assert t[k]==list(table("frontstep",k))
    visits={(v["seed"],v["panel"],v["case"]):v for v in table("homeport","turns")
            if v["arm"]=="off"and v["branch"]=="job"}
    for z in t["turns"]:
        if z["branch"]!="usual":continue
        old=visits[z["seed"],z["panel"],z["j"]]
        assert z["correct"]==old["passed"]and z["delivered_text"]==old["delivered"]
        for k in ("actions","elapsed","mode","target","heard","full","visible","accepted","typed","attempts"):
            assert z[k]==old[k]
    print("FRONTSTEP",len(t["turns"]),t["decisions"])


if __name__=="__main__":
    assert not sys.flags.optimize
    check()
