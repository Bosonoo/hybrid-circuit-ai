"""MULLING. Verify the archived writer first, then score the actual new pieces."""
from pathlib import Path
import sys,re
sys.path.insert(0,str(Path(__file__).resolve().parent))
from mulling_run import path,scripts,LIMIT,world,read,sha,pin,ref,MODES,w
from splice_cases import Lexicon
from brocade_report import answer
from brocade_events import SCENES
from report import output
import brocade_counts as g
import mulling_counts as counts


def sentences(text):
    return tuple(tuple(s.lower()for s in x)for x in g.sentences(text))


def problems(text,item):
    out=sentences(text)
    local=foreign=fits=0
    for k,v in SCENES.items():
        for need,act,effect in v.lessons:
            a,b=sentences(need)[0],sentences(effect)[0]
            if a not in out:continue
            if k!=item:foreign=1
            else:
                local=1
                fits|=int(b in out and out.index(a)<out.index(b))
    return dict(need=local,foreign=foreign,lesson=fits)


def first(a,b):
    for k,(x,y)in enumerate(zip(a,b)):
        if x!=y:return k+1
    return 0 if len(a)==len(b)else min(len(a),len(b))+1


def grade(i,j,case,mode,src,out,lex):
    k=j%12
    lines,suffix,roles,chat=case
    item,name,site=roles[0]
    def get(z):return answer(z,k,lex,LIMIT)
    open_,pick,owner,place=op=[get(q)for q in src["opening"]]
    trial=[out[z]for z in w.BRANCH]+[out["story"]["after"]]
    story,note,other,cancel,chat0,stop=res=[get(q["log"])for q in trial]
    def clear(t):return int(t[2]and not t[1])
    def raw(t):return int(t[3][0]!=3)
    def tale(t,rev=False):return g.content(t[0],roles[::-1]if rev else roles,False,(set(),set()),t[2])
    mark=tale(story)
    before=get(src["branches"]["story"]["log"])
    change=first(before[1],story[1])
    word=first([u for s in sentences(before[0])for u in s],[u for s in sentences(story[0])for u in s])
    ab=first([*before[1],-1 if before[2]else -2],[*story[1],-1 if story[2]else -2])
    prior=int(clear(open_)and g.short(pick,item)and g.short(owner,name)and g.short(place,site))
    fault=raw(open_)or raw(stop)or any(t[5]for t in (*op,story,stop))
    whole=int(prior and mark["story"]and clear(stop)and not fault)
    parts=g.sentences(note[0])
    named=int(note[2]and len(parts)==1 and note[0].rstrip().endswith((".","?","!"))and
              all(e in parts[0]for e in roles[0])and roles[1][1]not in parts[0])
    probs=problems(story[0],item)
    start,later=[sum(q["active"][k][t]for q in trial)for t in range(2)]
    silent=(open_,cancel,stop)
    result=dict(seed=i,j=j,mode=mode,origin=src["origin"],ask=pin(suffix),
            prior=prior,complete=whole,note=named,explicit=tale(other,True)["story"],
            chat=int(chat0[2]and chat0[0].strip()==chat),withdraw=clear(stop),
            excess=int(any(not clear(v)for v in silent)),raw=int(any(raw(v)for v in silent)),
            bad=sum(v[5]for v in op+res),invalid=sum((v[5]>0)<<k for k,v in enumerate(op+res)),
            pre_raw=raw(cancel),post_raw=raw(stop),
            pre_out=1-clear(cancel),post_out=1-clear(stop),limit=int(not story[2]),
            **{r:mark[r]for r in counts.TALE},**probs,first=change,word=word,stop_change=ab,
            changed=int(ab>0),began=int(ab==1),start=start,later=later,n=sum(len(r[1])for r in res),
            story_text=pin(story[1]),submission=pin(op+res),charge=pin([q["active"][k]for q in trial]))
    if mode=="one":assert not(ab or word or change)
    return result


def collect(home,i):
    d=path(home,i)
    x,y=[read(d/(key+".json"))for key in ("exam","repeat")]
    p=x["proof"]
    assert p==y["proof"]and p["seed"]==i and pin(p)==x["stamp"]==y["stamp"]and p["scripts"]==scripts()
    assert MODES==counts.MODES
    lex=Lexicon(home,i)
    proof,archive=ref.replay(home,i)
    assert p["model"]==proof["model"]and p["source"]==proof["exam"]
    data=[]
    for mode in MODES:
        for j,case in enumerate(world.deck()):
            parent=archive[str(j-j%12)]["both"]
            r=p["logs"][str(j-j%12)]
            assert r["start"]==parent["origin"]
            data.append(grade(i,j,case,mode,parent,r["items"][mode],lex))
    return dict(seed=i,model=p["model"],source=p["source"],deck=p["cases"],exam=x["stamp"],
                repeat=sha(d/"repeat.json"),observed=pin(data),ticks=p["ticks"],version=pin(scripts()),
                peak=max(x["peak"],y["peak"]),temp=max(x["temp"],y["temp"]),
                exam_ms=round(1000*x["seconds"]),repeat_ms=round(1000*y["seconds"])),data


def main(home):
    runs=[]
    items=[]
    for i in (1,2,3):
        if (path(home,i)/"repeat.json").exists():
            run,stats=collect(home,i)
            runs.append(run)
            items+=stats
    tables=dict(runs=runs,items=items,**counts.total(runs,items))
    for k,v in tables.items():
        for j in range(0,len(v),480):output(f"mulling_{k}_{j//480+1:03d}.csv",v[j:j+480])
    counts.verify()


if __name__=="__main__":main(Path(sys.argv[1]))
