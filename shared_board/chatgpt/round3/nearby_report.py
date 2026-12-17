"""R3FINDR. The two offered outcomes are evaluated from the same question."""
from pathlib import Path
import sys
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from nearby_cell import ARMS,CODE,STATE,OUT,TAGS,load,fingerprint
from nearby_world import make_case,STYLES,SALTS,N,gallery
from canvas_report import write
from find_report import score


def report():
    root=OUT/CODE
    rows=[]
    deltas=[]
    records={t:load(root/(t+"_test.json")) for t in TAGS}
    common={}
    for tag,doc in records.items():
        assert doc["tag"]==tag and len(doc["data"])==len(SALTS)
        for arm in ('all','single'):
            fit=load(OUT/"R3FIND"/(tag+"_"+arm+"_fit.json"))
            assert fit["tag"]==tag and fit["mode"]==arm
            assert common.setdefault(tag[-1],fit["practice"])==fit["practice"]
            if arm=="all":
                assert doc["model"]==fit["model"]
    for j,s in enumerate(SALTS):
        d,examples,film=make_case(s)
        digest=fingerprint((*examples[0],*examples[1],film))
        for k in STYLES:
            pages=[gallery(d.w,s,k,t) for t in range(3)]
            fingerprints=[p.proof() for p in pages]
            for tag,doc in records.items():
                row=doc["data"][j]
                assert row["salt"]==s and row["world"]==d.proof() and row["extra"]==digest
                assert row["bytes"]==STATE and len(row["trials"])==3*len(STYLES)
                tries=[q for q in row["trials"] if q["style"]==k]
                assert [q["page"] for q in tries]==fingerprints
                assert [q["turn"] for q in tries]==[0,1,2]
                assert all(set(q["arms"])==set(ARMS) for q in tries)
                meta=dict(seed=int(tag[-1]),salt=s,style=k)
                stats={a:score(row,d.w,tries,pages,a) for a in ARMS}
                for a,v in stats.items():
                    rows.append(dict(model=tag[0]+a,**meta,**v))
                gap={a:stats["all"]["complete"]-v["complete"] for a,v in stats.items() if a!="all"}
                deltas.append(dict(model=tag[0],**meta,**gap))
            print(s,k,flush=True)
    write(root/"per_panel.csv",rows)
    write(root/"differences.csv",deltas)


if __name__=="__main__":
    torch.set_num_threads(1)
    report()
