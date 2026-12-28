"""JOINERY. Public checks of intervention, calibration and replay, before real story tests."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from fullspan_counts import rows,buckets,examine,PAIRS,PICKS,ORDER,LIMITS,differences,B,N,STEPS,strict,EARLY,SAFETY
from joinery_cases import ARMS,pin,exam,audit
from vignette_cases import deck,PANELS

SELECT=("quick",*ARMS)
SILENCE=(*SAFETY,"cancelled","quiet")


def training(v,tape,each,audit0):
    a=v["arm"]
    assert v["parameters"]==322 and v["total"]==N and v["batch"]==B and v["rate"]==10000
    assert v["questions"]==audit0[a]and v["course"]==audit0["original"]and v["matched"]==1536
    assert v["order"]==audit0["order"]and v["comma"]==audit0["comma"]
    assert pin(tape)==v["updates"]and v["steps"]==len(tape)==STEPS and v["replay"]==10
    assert v["last"]==tape[-1]["net"]!=v["first"]
    assert sum(u["pulses"]for u in tape)==8*1536
    assert sum(u["pieces"]for u in tape)==8*v["examples"]
    for k,s in enumerate(tape,1):
        # Three integer roundings after one float32 addition, in millionths.
        assert k==s["j"]and abs(s["loss"]-s["old"]-s["target"])<=1.5+(s["loss"]+1)/2**24
        assert 0<=s["pulses"]<=B and min(s["old"],s["target"],s["norm"])>=0
    assert all(v[n]==each[n]for n in ("first","start","parent","storage","extra","lexicon","order","examples",
                                   "projection","tape","origin","scripts","version","surface","deck"))


def total(fits,steps,runs,items,request):
    plans=exam()
    h=buckets(steps,"seed","arm")
    codes={(v["seed"],v["arm"]):v for v in fits}
    exams={(v["seed"],v["arm"]):v for v in runs}
    profiles={r["seed"]:r for r in rows("runs","fullspan")if r["arm"]=="full_quick"}
    original=buckets((r for r in rows("items","fullspan")if r["arm"]=="full_quick"),"seed")
    author={r["seed"]:r for r in rows("runs","vignette")if r["arm"]=="quick"}
    native=buckets((r for r in rows("items","vignette")if r["arm"]=="quick"),"seed")
    blocks=buckets(items,"seed","arm")
    selected=buckets(request,"seed","arm","surface")
    seeds=sorted({v["seed"]for v in fits})
    assert seeds and set(codes)==set(exams)==set(h)==set(blocks)and len(fits)==len(runs)==len(seeds)*2
    assert len(request)==2880*len(seeds)and len(selected)==6*len(seeds)
    prompts=[(t[0],side,name,pin(t[-1][name][side][0]))for t in deck()for side in range(4)for name in PANELS]
    old=[];changes=[];overview=[];health=[];terms=[];calibration=[]
    for i in seeds:
        audit0=audit(i)
        prior=original[i,]
        ref=profiles[i]
        assert pin(prior)==ref["items"]and len(prior)==len(plans)
        assert pin(native[i,])==author[i]["items"]
        first=codes[i,"lead"]
        grades={}
        absolute={}
        for a in SELECT:
            if a=="quick":
                trial=prior
            else:
                run=exams[i,a]
                course=codes[i,a]
                training(course,h[i,a],first,audit0)
                trial=blocks[i,a]
                assert pin(trial)==run["items"]and run["parent"]==course["parent"]==ref["exam"]
                assert run["deck"]==course["deck"]==pin(plans)and course["extra"]==ref["reader"]
                assert 0<=run["delta"]<=4000 and run["final"]==course["final"]and run["course"]==course["proof"]
                assert run["tokens"]==sum(t["length"]for t in trial)and run["author"]==author[i]["exam"]
                assert pin([r for r in request if r["seed"]==i and (r["arm"]==a or
                    a=="lead"and r["arm"]=="quick")])==run["selected"]
                for t,b in zip(trial,prior,strict=True):
                    assert all(t[name]==b[name]for name in ("length","case","write","read0","read1"))
            ok,pick,pan=examine(trial,trial,plans,i,a)
            old.extend(pan)
            grades[a]=ok
            if a!="quick":changes.extend(differences(i,"quick",a,grades["quick"],ok))
            values={k:sum(v)for k,v in ok.items()}
            core=all(values[k]>=LIMITS[k]for k in (*PAIRS,"after","delay","cancelled","same","switch","quiet"))
            old_ok=all(values[k]>=LIMITS[k]for k in ORDER if k not in PICKS)
            absolute[a]=int(core and old_ok)
            health.append(dict(seed=i,arm=a,**values,earlier=sum(values[k]for k in EARLY),absolute=absolute[a]))
        for surface in ("before","current"):
            joint={}
            for a in SELECT:
                group=selected[i,a,surface]
                assert [(r["j"],r["side"],r["panel"],r["cue"])for r in group]==prompts
                assert all(r["chosen"]==strict(r)and r["gap"]<=200 for r in group)
                if a=="quick"and surface=="current":
                    delta=[abs(s[k]-t[k])for s,t in zip(group,native[i,],strict=True)for k in
                           ("mass","strongest","total","level0","level1","first","second")]
                    mismatch=sum(s["chosen"]!=t["chosen"]for s,t in zip(group,native[i,],strict=True))
                    calibration.append(dict(seed=i,max_error=max(delta),different=mismatch))
                scored={panel:[r["chosen"]for r in group if r["panel"]==panel]for panel in PANELS}
                joint[a]=scored
                for p,g in scored.items():
                    baseline=joint["quick"][p]
                    overview.append(dict(seed=i,surface=surface,arm=a,panel=p,correct=sum(g),
                       groups=sum(all(g[j:j+4])for j in range(0,96,4)),pairs=sum(all(g[j:j+2])for j in range(0,96,2)),
                       fixed=sum(x<y for x,y in zip(baseline,g)),spoiled=sum(x>y for x,y in zip(baseline,g))))
            natural,lead,link=[sum(joint[a]["switch"])for a in SELECT]
            same=sum(joint["link"]["same"])
            gain=link-natural
            special=link-lead
            loss=max(sum(joint["quick"][k])-sum(joint["link"][k])for k in PANELS if k not in ("switch","same"))
            withdraw=sum(x>y for x,y in zip(joint["quick"]["quiet"],joint["link"]["quiet"]))
            drop=max(sum(grades["quick"][k])-sum(grades["link"][k])for k in grades["quick"])
            unsafe=sum(x>y for k in SILENCE for x,y in zip(grades["quick"][k],grades["link"][k]))
            main=int(link>=60 and gain>=24 and same>=72)
            position=int(special>=6)
            kept=int(max(loss,drop)<=2 and withdraw==0 and unsafe==0)
            terms.append(dict(seed=i,surface=surface,quick=natural,lead=lead,link=link,same=same,gain=gain,
               advantage=special,loss=loss,withdraw=withdraw,old=drop,unsafe=unsafe,primary=main,position=position,
               kept=kept,absolute=absolute["link"],passed=int(main and kept and position and absolute["link"])))
    return dict(panels=old,changes=changes,health=health,summary=overview,check=calibration,gate=terms)


def verify():
    t=total(*(list(rows(k,"joinery"))for k in ("fits","steps","runs","items","request")))
    for k,v in t.items():assert list(rows(k,"joinery"))==v,k
    for r in t["gate"]:print("JOINERY",r)


if __name__=="__main__":verify()
