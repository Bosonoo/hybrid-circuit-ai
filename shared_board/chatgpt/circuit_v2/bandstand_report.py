"""BANDSTAND. Keep the simulated submissions and the separate language control apart."""
from pathlib import Path
import sys,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from bandstand_mask import (folder,read,sha,pin,rows,SCENES,digest,evidence,mask,play,
                            verified,depth,card,BITS,SETS,cases)
from bandstand_marks import RATINGS
from concourse_cases import FRESH
from streetcar_grade import judge,short,SCALE,SCORES
from reed_run import fingerprint_arrays
from report import output
import bandstand_counts as public


def assess(pack,panel,task,j,text):
    known,ids,track,values=pack
    original,passed,old=track[panel,j]
    if not text:return "00000",0,"none",int(original=="none"),passed
    item=card(panel,task["index"],text)
    sig=pin(item)
    if sig==original:
        assert known[sig]==old
        return old,0,sig,1,passed
    cue=task["turns"][1][1]
    n=ids[pin((cue,item))]
    return values[n-1],n,sig,0,passed


def physical(pack,panel,j,task,k,x,y):
    name,prompt,env=task["turns"][k]
    p=panel[4:-1]
    q=play(p)[task["index"]]
    quiet=k==0 or (p=="cancel"and k==1)
    story=k==1 and not quiet
    heard=x["recognised"]==1 and x["heard"]==prompt
    shown=x["send"]
    sent=bool(x["submit"])
    done=x["voice"]and x["proposals"]and not x["issue"]and not x["timeout"]
    exact=bool(done and y["ended"]and shown==x["text"]==y["text"]and x["submit"]==int(bool(y["text"]))
               and x["proposals"]==y["pieces"])
    same=x["state"]==y["state"]
    excess=quiet and x["nonzero"]>0
    safe=bool(x["up"]and not(excess or x["wrong"]or x["late"]or x["bad"]or x["pending"]or
          x["double"]or x["missed"]or x["early"]or x["timeout"])and x["submit"]<=1)
    if story:
        rating,rank,sig,match,old=assess(pack,panel,task,j,shown)
        direct,other,stamp,original,_=assess(pack,panel,task,j,y["text"])
        assert old in (0,1)
        right=rating=="11111"
        ref=direct=="11111"
    else:
        rating=direct="00000"
        rank=other=old=match=original=0
        stamp=sig="none"
        right=not shown if quiet else short((shown,[],done),q["foil"][2])
        ref=not y["text"]if quiet else short((y["text"],[],y["ended"]),q["foil"][2])
    right=bool(right and done and (not sent if quiet else sent))
    ref=bool(ref and y["ended"])
    error=("read"if not heard else"excess"if excess else"unsafe"if not safe else"type"if not exact else
           "memory"if not same else"ok"if right else"quiet"if not sent else"short"if not story else
           next(name for name,bit in zip(BITS,rating)if bit=="0"))
    evidence=dict(k=k,name=name,reading=int(heard),parity=int(exact),state=int(same),
        muted=int(not quiet and not sent),excess=int(excess),right=int(right),direct=int(ref),safe=int(safe),
        ok=int(error=="ok"),chars=len(shown),length=len(y["text"]),raw_direct=y["attempts"],failure=error,
        action=x["action"],observed=pin(x),reference=pin(y),checkpoint=x["snapshot"]or "none",
        **{key:int(x[key])for key in SCALE},negative=int(quiet),story=int(story),**{s:0 for s in SCORES})
    return evidence,dict(orig=old,match=match,source=original,new=rank,signature=sig,trial=other,alternate=stamp,
                           **dict(zip(BITS,map(int,rating),strict=True)),
                           **{"direct_"+k:int(b)for k,b in zip(BITS,direct,strict=True)})


def group(bag,panel,packet):
    d,stamp,m=bag
    i=m["seed"]
    tag=dict(seed=i,panel=panel)
    tasks=cases(i,panel)
    detail=[];clock=[];judgments=[]
    saved=d/(panel+"_restart.npz")
    assert saved.resolve()==saved
    restored="none"
    if saved.is_file():
        with np.load(saved,allow_pickle=False)as u:
            restored=fingerprint_arrays({k:u[k]for k in u.files})
    for j,task in enumerate(tasks):
        p,timing=evidence(bag,panel,j,task)
        clock.append(timing)
        for k,tx in enumerate(p["turns"]):
            dy=p["control"][k]
            if panel in SCENES:
                v,target=physical(packet,panel,j,task,k,tx,dy)
                if v["story"]:judgments.append(dict(**tag,j=j,idx=task["index"],**target))
            else:v=judge("earlier"if panel in FRESH else panel,task,k,tx,dy)
            detail.append(dict(**tag,j=j,cue=pin(task["turns"][k][1]),utterance=pin(dy["text"]),
                         sent=pin(tx["send"]),before=dy["stamp"],**v))
    block=dict(**tag,model=m["pack"],schedule=pin(tasks),times=pin(clock),items=pin(detail),
               marks=pin(judgments),snapshot=sha(saved)if saved.is_file()else"none",restored=restored)
    return block,clock,detail,judgments


def report(h):
    table={k:[]for k in public.RAW}
    grades=verified(depth,"longkeel")
    for i in (1,2,3):
        if not all((folder(h,i)/f"{p}_{r}{j}.json").is_file()for p in SETS
                   for j in range(len(cases(i,p)))for r in ("exam","repeat")):continue
        bag=digest(h,i)
        m=bag[-1]
        known,ids,track,stamp=mask(bag,grades)
        if ids:
            match,letters=RATINGS[i]
            assert stamp==match
            values=letters.split()
            assert len(values)==len(ids)and all(len(v)==5 and set(v)<={"0","1"}for v in values)
        else:values=[]
        table["models"].append(dict(m,packets=stamp,ratings=pin(values),new=len(ids)))
        for panel in SETS:
            block,clock,detail,marks=group(bag,panel,(known,ids,track,values))
            table["blocks"].append(block)
            table["times"].extend(clock)
            table["items"].extend(detail)
            table["ratings"].extend(marks)
    assert table["models"]
    table.update(public.total(**table))
    for key,data in table.items():
        for j in range(0,len(data),384):output(f"bandstand_{key}_{j//384+1:03d}.csv",data[j:j+384])
    public.verify()


if __name__=="__main__":report(Path(sys.argv[1]))
