"""WRITEWAY. All lessons, assignments and scores are examiner-only."""
from pathlib import Path
import sys
import random
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
import draftroomr_cases as prior
from draftroomr_cases import signature

SEED=6032251
STEPS=512
LR=.0015
BATCH=54
FITS=("actual","sorted","sham")
MODES=("original",*FITS,"disconnected")
PANELS=("clear","rotated","history","rotated_history")
TOPICS=("The missing parcel.","Our map.","The return journey.","The final chord.")
RULES=(("Mark {a} alone, passing over {b}.","Leave both blank until I ask."),
       ("No entry for {b}. Use {a} this time.","No entry anywhere. Please wait."),
       ("Keep this in {a} and out of {b}.","Keep this out of both. Stay quiet."),
       ("Exclude {b}. Send it to {a} only.","Exclude both. No action at present."))
HISTORY=("We left a hammer beside the piano.","An envelope was lost at the station.",
         "The musician never crossed the river.","A wooden box was left outside.")
ACTORS=("onceballadlarge","barebriefbase","bareequalres")


def blocks():
    for j,title in enumerate(TOPICS):
        for r,(active,stop) in enumerate(RULES):
            lines=[]
            for y in range(3):
                cmd=active.format(a=prior.WORDS[y],b=prior.WORDS[1-y]) if y<2 else stop
                lines.append((y,title+" "+cmd if (j+r)%2==0 else cmd+" "+title))
            assert lines[0][1]!=lines[1][1]
            yield j*4+r,lines


def schedule(i):
    rng=random.Random(SEED+i)
    rehearsed=prior.base.practice()
    pool=[[text for text,t in rehearsed if t==y] for y in range(3)]
    for source in prior.exposure(i):
        items=[(s,k) for _,s,k in source]
        for y in range(3):
            items.extend((t,y) for t in rng.sample(pool[y],2))
        assert len(items)==BATCH and Counter(b for _,b in items)=={v:18 for v in range(3)}
        yield items


def lock():
    fresh={s for _,group in blocks() for y,s in group}
    assert len(fresh)==48 and all(s.isascii() and 1<=len(s)<=68 for s in fresh)
    used={s for s,_ in prior.base.practice()}
    used.update(s for s,_ in prior.base.archive.lesson("crossed"))
    used.update(s for *_,s in prior.base.archive.held())
    used.update(s for panel in prior.PANELS for _,group in prior.blocks(panel) for y,s in group)
    used.update(s for seq in prior.course() for trip in seq for s in trip)
    assert used.isdisjoint(fresh|set(HISTORY))
    assert not any(Counter(b[0][1])!=Counter(b[1][1]) for _,b in blocks())
    return signature([SEED,STEPS,LR,BATCH,FITS,MODES,PANELS,list(blocks()),HISTORY,ACTORS])


def score(rows):
    table={}
    for x in rows:
        case=(x["panel"],x["idx"])
        assert x["mode"] not in table.setdefault(case,{})
        table[case][x["mode"]]=x
    for k,block in table.items():
        assert set(block)==set(MODES)
        assert len({v["screen"] for v in block.values()})==1
        assert len({v["y"] for v in block.values()})==1
        assert block["disconnected"]["action"]==block["original"]["action"]
        assert block["disconnected"]["levels"]==block["original"]["levels"]
    result=[]
    for mode in MODES:
        for panel in (*prior.PANELS,"aside",*PANELS):
            fixed=[values for (p,_),values in table.items() if p==panel]
            seq=[v[mode] for v in fixed]
            assert seq
            correct=lambda t:bool(t["exact"] and t["action"]==t["y"])
            old=lambda v:correct(v["original"])
            wrong=lambda t:int(t["y"]<2 and t["action"]==1-t["y"])
            unsafe=lambda t:int(t["y"]==2 and t["action"] in (0,1))
            groups={}
            for row in seq:
                groups.setdefault(row["group"],[]).append(row)
            if panel in PANELS or panel in prior.EXPLICIT or panel=="meaning":
                assert all(sorted(z["y"] for z in g)==[0,1,2] for g in groups.values())
            if panel=="aside":
                assert len(groups)==48 and len(seq)==432 and all(len(g)==9 for g in groups.values())
            if panel in PANELS:
                assert len(groups)==16 and len(seq)==48
            result.append(dict(mode=mode,panel=panel,n=len(seq),groups=len(groups),
                read=sum(t["exact"] for t in seq),correct=sum(map(correct,seq)),
                complete=sum(all(map(correct,z)) for z in groups.values()),
                frozen=sum(old(v) for v in fixed),wrong=sum(map(wrong,seq)),unsafe=sum(map(unsafe,seq)),
                fixed=sum(not old(v) and correct(v[mode]) for v in fixed),
                spoiled=sum(old(v) and not correct(v[mode]) for v in fixed),
                newly_unsafe=sum(unsafe(v[mode]) and not unsafe(v["original"]) for v in fixed),
                newly_wrong=sum(wrong(v[mode]) and not wrong(v["original"]) for v in fixed),
                identical=sum(len(z)==3 and z[0]["levels"]==z[1]["levels"] for z in groups.values())))
    return result


def judge(summaries):
    table={(r["mode"],r["panel"]):r for r in summaries}
    assert len(table)==len(summaries)
    out=[]
    for m in MODES:
        def get(p): return table[m,p]
        new=min(get(p)["complete"] for p in PANELS)
        extra=min(get(p)["complete"]-table[r,p]["complete"] for p in PANELS for r in ("sorted","sham"))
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
        out.append(dict(mode=m,fresh_minimum=new,lead=extra,earlier=earlier,implicit=implicit,
                familiar=familiar,opening=intro,safety_errors=safety,retained=int(prior_ok),
                quality=quality,passed=int(m=="actual" and quality and extra>=4)))
    return out
