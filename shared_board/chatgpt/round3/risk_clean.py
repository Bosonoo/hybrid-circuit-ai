"""Post-hoc sensitivity check. Retain a whole matched world only if
none of its three original pen designs was generated for the decision
training of ANY of the three seeds. No new training, threshold or gate.
This check says nothing about the incidental distractors on test screens.
"""
from pathlib import Path
import sys
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from risk_overlap import training,world,book,unit,load,OUT,CODE,SECOND,SALTS,write
from find_report import score
from sample_cell import TAGS
from sample_metrics import MAIN


def exclude():
    return set.union(*(training(i)[1] for i in range(1,4)))


def cards(w):
    shapes,library=book(True)
    gallery=w.events.pixels[::4,world.AT[2]].view(-1,15,3,15,3).transpose(1,2)
    value,index=(unit(world.dims(gallery).flatten(2))@library.T).max(-1)
    assert value.min()>.9999
    return shapes[index]


def clean(w,seen):
    groups=cards(w).tolist()
    pure=torch.tensor([not any(tuple(t) in seen for t in row) for row in groups])
    return torch.arange(len(w.targets))[pure.repeat_interleave(4)]


def select(obj,idx):
    if isinstance(obj,torch.Tensor):
        return obj[idx]
    return type(obj)(*(select(t,idx) for t in obj))


def traces(raw,branch,keep):
    cut=lambda v:[v[i] for i in keep]
    def hand(a):
        return {k:cut(a[k]) for k in ("code","end","moved","last")}
    x=raw["arms"][branch]
    return dict(peaks=cut(x["peaks"]),arms={branch:dict(ready=hand(x["ready"]),
                                    after=[hand(a) for a in x["after"]])})


def report():
    used=exclude()
    rows=[]
    for code,salts in ((CODE,world.SALTS),(SECOND,SALTS)):
        subset={}
        for s in salts:
            w=world.make_case(s)[0].w
            idx=clean(w,used)
            assert len(idx)>0 and len(idx)%4==0
            pages={k:[world.gallery(w,s,k,t) for t in range(3)] for k in MAIN}
            subset[s]=w,idx,pages
        for tag in TAGS:
            rec=load(OUT/code/(tag+"_test.json"))
            for doc in rec["data"]:
                s=doc["salt"]
                w,idx,pages=subset[s]
                slim=select(w,idx)
                cuts={key:[doc[key][i] for i in idx] for key in ("words","change")}
                for style,views in pages.items():
                    trials=[t for t in doc["trials"] if t["style"]==style]
                    assert [q["page"] for q in trials]==[v.proof() for v in views]
                    images=[select(v,idx) for v in views]
                    for arm in trials[0]["arms"]:
                        data=[traces(t,arm,idx) for t in trials]
                        marks=score(cuts,slim,data,images,arm)
                        right=round(marks["complete"]*len(idx)/100)
                        assert abs(right-marks["complete"]*len(idx)/100)<1.e-6
                        rows.append(dict(experiment=code,model=tag[0]+arm,seed=int(tag[-1]),
                              salt=s,style=style,quartets=len(idx)//4,included=len(idx),
                              correct=right,**marks))
            print(code,tag,flush=True)
    write(OUT/SECOND/"clean_cards.csv",rows)


if __name__=="__main__":
    torch.set_num_threads(1)
    report()
