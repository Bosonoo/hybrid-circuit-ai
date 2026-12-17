"""R3SEEK. Reconstruct all matched substitutions and compare paired decisions."""
from pathlib import Path
import sys
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from seek_exam import CODE,SALT,TAGS,CONDITIONS,TEST,alter,OUT,load
from mep_report import table_row,block,both,decode,write


def grade():
    torch.set_num_threads(1)
    worlds={(s,k):alter(s,k) for s in SALT for k in CONDITIONS}
    panels=[]
    intervals=[]
    deltas=[]
    for tag in TAGS:
        doc=load(OUT/CODE/(tag+"_test.json"))
        assert doc["tag"]==tag and doc["model"]==load(OUT/"R3MEP"/(tag+"_fit.json"))["model"]
        for s in SALT:
            base=None
            for k in CONDITIONS:
                w,mask,key=worlds[s,k]
                item=doc["panels"][f"{s}_{k}"]
                assert key==item["proof"]
                act=decode(item["choice"],TEST,3)
                literal=decode(item["literal"],TEST,7)
                correct=act==w.goal.numpy()
                y=w.goal.numpy()
                results=dict(pair=both(correct.all(-1)),individual=block(correct),
                        harm=block((act==2)[y==1]),missed=block((act!=2)[y==2]),
                        lesson=block(literal[:,[0,1,3,4]]),question=block(literal[:,[2,5,6]]))
                if k=="raw":
                    base=results
                if k in ("demo","privileged"):
                    assert results["lesson"].min()==1
                if k in ("query","privileged"):
                    assert results["question"].min()==1
                info=dict(model=tag[:2],seed=int(tag[-1]),salt=s,style=k)
                delta={q:v-base[q] for q,v in results.items()}
                a=table_row(info,results,intervals)
                b=table_row(info,delta,deltas)
                panels.append(dict(**a,gain=b["pair"],localised=int(a["pair"]>=80 and b["pair"]>=30)))
        print(tag,"graded")
    write(OUT/CODE/"per_panel.csv",panels)
    write(OUT/CODE/"intervals.csv",intervals)
    write(OUT/CODE/"differences.csv",deltas)


if __name__=="__main__":
    grade()
