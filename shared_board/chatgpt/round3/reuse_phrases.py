"""R3IR. Post-run grouping of misses. No model calls, fitting or selection."""
import csv
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from reuse_panel import panel,new,COLOURS,N
from intent_report import ROOT,validate


def forms(lines):
    # Recreate the exact wording groups from each signed stimulus set.
    # Treat names for the three colours as the same phrase.
    assert lines[:N]==lines[N:]
    group={}
    for i,text in enumerate(lines[:N]):
        for name in COLOURS:
            text=text.replace(name,"{colour}")
        group.setdefault(text,[]).append(i)
    assert len(group)==8 and all(len(v)==N//8 for v in group.values())
    return group


def group_results(folder):
    for s in range(1,4):
        samples={"original":panel(s,False),"fresh":panel(s,True),"colour":new(s)}
        for a in "CG":
            tag=a+str(s)
            visit=json.loads((folder/(tag+".json")).read_text(encoding="utf8"))
            assert visit["tag"]==tag and visit["sets"]==[v[-1] for v in samples.values()]
            for model,control in visit["controls"].items():
                for name,(_,_,_,lines,_) in samples.items():
                    for time in ("moving","waiting"):
                        events=control[name][time]
                        validate(events)
                        for k,q in (("W","W"),("I","I"),("cancel","W"),("cancel","I")):
                            if k not in events:
                                continue
                            task=events[k]
                            flags,pressed=task["flags"],task["contacts"]
                            n_hits=n_press=0
                            for text,group in sorted(forms(lines[q]).items()):
                                click=sum(flags[i]=="1" for i in group)
                                point=sum(flags[i+N]=="1" for i in group)
                                both=sum(flags[i]==flags[i+N]=="1" for i in group)
                                p=sum(pressed[i]=="1" for j in group for i in [j,j+N])
                                n_hits+=both
                                n_press+=p
                                yield dict(tag=tag,model=a+model,panel=name,timing=time,
                                           event=k,group_by=q,wording=text,n=len(group),
                                           click=click,point=point,both=both,presses=p)
                            assert task["both"]==n_hits and task["touches"]==n_press


if __name__=="__main__":
    place=ROOT/"R3IR"
    rows=list(group_results(place))
    with (place/"phrases.csv").open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print("checked",len(rows))
