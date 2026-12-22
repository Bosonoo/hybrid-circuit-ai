"""Prospective order test following the first WRITEWAY screen. All labels stay here."""
from collections import Counter
import writeway_cases as original
from writeway_cases import (HISTORY,STEPS,LR,BATCH,SEED,ACTORS,signature,prior)

TOPICS=("A doorway.","A plan.","The clock.","My first page.")
FORMS=(("Place it in {a}. Avoid {b}.","No writing today. Just wait."),
       ("Pass over {b}. Write it in {a}.","Pass over both. No response."),
       ("For {a}, never for {b}.","For neither. Wait for me."),
       ("Forget {b}. Send this to {a}.","Forget both. Stop right now."))
NEW=("extra","extra_rotated","extra_history","extra_rotated_history")
PANELS=original.PANELS+NEW
FITS=("actual","sorted","sham","gru")
MODES=("original",*FITS,"disconnected")


def blocks():
    for j,title in enumerate(TOPICS):
        for r,(active,stop) in enumerate(FORMS):
            lines=[]
            for y in range(3):
                cmd=active.format(a=prior.WORDS[y],b=prior.WORDS[1-y]) if y<2 else stop
                lines.append((y,title+" "+cmd if (r+j)%2==0 else cmd+" "+title))
            yield j*4+r,lines


def lock():
    new={s for _,g in blocks() for _,s in g}
    assert len(new)==48 and max(map(len,new))<=68
    for _,g in blocks():
        assert Counter(g[0][1])==Counter(g[1][1]) and g[0][1]!=g[1][1]
    earlier={s for _,g in original.blocks() for _,s in g}
    earlier.update(HISTORY)
    earlier.update(s for s,_ in prior.base.practice())
    earlier.update(s for s,_ in prior.base.archive.lesson("crossed"))
    earlier.update(s for *_,s in prior.base.archive.held())
    earlier.update(s for p in prior.PANELS for _,g in prior.blocks(p) for _,s in g)
    earlier.update(s for seq in prior.course() for trip in seq for s in trip)
    assert new.isdisjoint(earlier)
    return signature([original.lock(),FITS,MODES,PANELS,list(blocks())])


def score(rows):
    # Use the original scorecard separately on each bank of 16 probes.
    keeper=[]
    for m in ("actual","gru"):
        for origin in (original.PANELS,NEW):
            rename=dict(zip(origin,original.PANELS,strict=True))
            block=[]
            for row in rows:
                p=row["panel"]
                if p in PANELS and p not in origin:
                    continue
                if row["mode"] in ("actual","gru") and row["mode"]!=m:
                    continue
                block.append(dict(row,panel=rename.get(p,p),mode="actual" if row["mode"]==m else row["mode"]))
            for z in original.score(block):
                if m=="gru" and z["mode"]!="actual":
                    continue
                if z["panel"] not in original.PANELS and origin==NEW:
                    continue
                if z["mode"]=="actual":
                    z["mode"]=m
                if origin==NEW:
                    z["panel"]="extra_"+z["panel"]
                keeper.append(z)
    assert len(keeper)==len(MODES)*(len(PANELS)+len(prior.PANELS)+1)
    return keeper


def judge(summaries,before):
    table={(r["mode"],r["panel"]):r for r in summaries}
    assert len(table)==len(summaries)
    previous={r["panel"]:r for r in before if r["mode"]=="actual"}
    for p in original.PANELS:
        pre=next(z for z in before if z["panel"]==p and z["mode"]=="original")
        assert pre==table["original",p]
    out=[]
    for m in MODES:
        def get(p): return table[m,p]
        new=min(get(p)["complete"] for p in PANELS)
        extra=min(get(p)["complete"]-table[r,p]["complete"] for p in PANELS for r in ("sorted","sham"))
        changed=min(get(p)["complete"]-previous[p]["complete"] for p in original.PANELS)
        vs_gru=min(get(p)["complete"]-table["gru",p]["complete"] for p in PANELS)
        safety=sum(get(p)["wrong"]+get(p)["unsafe"] for p in PANELS)
        aside=get("aside")
        prior_ok=(min(aside["correct"]-aside["frozen"],0)*100>=-2*aside["n"] and
                  not aside["newly_unsafe"] and not aside["newly_wrong"])
        earlier=sum(get(k)["complete"] for k in prior.EXPLICIT)
        implicit=get("meaning")["complete"]
        familiar=get("old")["correct"]
        intro=get("opening")["correct"]
        quality=int(new>=14 and safety==0 and earlier>=92 and implicit>=7 and familiar>=9 and
                    intro>=11 and prior_ok)
        ok=int(m=="actual" and quality and extra>=4 and changed>=2)
        out.append(dict(mode=m,fresh_minimum=new,lead=extra,earlier=earlier,implicit=implicit,
                familiar=familiar,opening=intro,safety_errors=safety,retained=int(prior_ok),
                quality=quality,passed=ok,versus_previous=changed,versus_gru=vs_gru,advantage=int(ok and vs_gru>0)))
    return out
