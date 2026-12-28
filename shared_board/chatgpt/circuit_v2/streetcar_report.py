"""STREETCAR. Rebuild the tables from sealed visits and a second independent order."""
from pathlib import Path
import sys,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from streetcar_run import folder,read,sha,pin,pack,code,DECK
from streetcar_cases import cases,check,SETS,deck
from streetcar_grade import judge
import streetcar_counts as public
from reed_run import fingerprint_arrays
import cartpath_run as orig
from switchplate_live_report import Lexicon,output
from brocade_report import answer


def digest(h,i):
    d=folder(h,i)
    rec=read(d/"sealed.json")
    hdr=rec["profile"]
    assert hdr["code"]==pack.code()and hdr["deck"]==DECK==check(i)and hdr["seed"]==i
    assert sha(d/"desk.pt")==rec["sha"]and (d/"desk.pt").stat().st_size==rec["bytes"]
    stamp=read(d/"check.json")
    assert stamp["seed"]==i and stamp["package"]==rec["sha"]and stamp["code"]==code()
    assert stamp["count"]==hdr["count"]and stamp["cases"]==DECK and stamp["model"]==hdr["model"]
    src=orig.confirm(h,i)
    assert stamp["source"]==pin(src)==hdr["source"]and src["model"]["model"]==hdr["model"]
    m=dict(seed=i,pack=rec["sha"],source=hdr["source"],origin=hdr["origin"],count=hdr["count"],
        model=hdr["model"],deck=DECK,visible=stamp["lens_words"],correct=stamp["lens_correct"],
        live=44965,isolation=stamp["isolation"],check=sha(d/"check.json"),scripts=pin(code()),
        size=rec["bytes"],atlas=stamp["ref"],lens=hdr["lens"],hand=hdr["hand"])
    return (d,stamp,src,Lexicon(h,i),m)


def group(bag,panel,paired=True):
    d,stamp,src,lex,m=bag
    i=m["seed"]
    tag=dict(seed=i,panel=panel)
    tasks=cases(i,panel)
    detail=[];clock=[]
    saved=d/(panel+"_restart.npz")
    assert saved==saved.resolve()
    restored="none"
    if saved.is_file():
        with np.load(saved,allow_pickle=False)as u:
            restored=fingerprint_arrays({k:u[k]for k in u.files})
    for j,task in enumerate(tasks):
        a,b=[d/f"{panel}_{key}{j}.json"for key in ("exam","repeat")]
        if not paired and not a.is_file():continue
        x=read(a)
        p=x["proof"]
        assert x["digest"]==pin(p)and p["identity"]==stamp and p["index"]==j and p["panel"]==panel
        assert p["task"]==pin(task)and len(p["control"])==len(task["turns"])
        assert 1<=len(p["turns"])<=len(p["control"])
        if paired:
            y=read(b)
            assert p==y["proof"]and x["digest"]==y["digest"]
            clock.append(dict(**tag,j=j,first=sha(a),repeat=sha(b),data=pin(p),
                             ms=round(1000*x["seconds"]),again=round(1000*y["seconds"])))
        for k,tx in enumerate(p["turns"]):
            dy=p["control"][k]
            v=judge(panel,task,k,tx,dy)
            schedule=original="none"
            archive=0
            if panel.startswith("split")and k==2:
                idx=task["index"]
                u=deck()[idx]
                schedule=pin(u[8]["split"])
                block,n=divmod(idx,12)
                tape=src["data"][str(block)]["cases"]["split"]["output"]
                z=answer(tape,n,lex,orig.LIMIT)
                original=pin(z[1])
                archive=int(dy["text"]==z[0]and dy["ended"]==z[2])
            detail.append(dict(**tag,j=j,cue=pin(task["turns"][k][1]),schedule=schedule,
                          original=original,archive=archive,**v))
    block=dict(**tag,model=m["pack"],schedule=pin(tasks),times=pin(clock),items=pin(detail),
               snapshot=sha(saved)if saved.is_file()else"none",restored=restored)
    return block,clock,detail


def report(h):
    table={k:[]for k in public.RAW}
    for i in (1,2,3):
        if not all((folder(h,i)/f"{panel}_{stage}{j}.json").exists()
          for panel in SETS for j in range(len(cases(i,panel)))for stage in ("exam","repeat")):continue
        bag=digest(h,i)
        table["models"].append(bag[-1])
        for panel in SETS:
            block,clock,detail=group(bag,panel)
            table["blocks"].append(block)
            table["times"].extend(clock)
            table["items"].extend(detail)
    table.update(public.total(**table))
    for key,data in table.items():
        for j in range(0,len(data),384):
            output(f"streetcar_{key}_{j//384+1:03d}.csv",data[j:j+384])
    public.verify()


if __name__=="__main__":report(Path(sys.argv[1]))
