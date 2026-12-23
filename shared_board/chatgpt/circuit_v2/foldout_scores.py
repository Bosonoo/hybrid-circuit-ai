"""FOLDOUT. Aggregate input identity and information loss only."""
from pathlib import Path
from collections import defaultdict,Counter
from hashlib import sha256
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report

H=report.DATA.resolve()
ARMS=("tail","wide","card","shuffled")


def signature(seq):return sha256(json.dumps(seq,sort_keys=True).encode()).hexdigest()


def emit():
    meta=[]
    details=[]
    groups=[]
    for seed in (1,2,3):
        root=Path("v2foldout"+str(seed))
        for face in range(6):
            a=root/("face"+str(face)+".json")
            b=root/("verified"+str(face)+".json")
            if not(H/b).exists():continue
            proof=report.read(b)
            data=report.read(a)
            assert proof==dict(order="reversed",digest=report.FILES[a.as_posix()])
            assert data["face"]==face and data["seed"]==seed
            assert data["keys"][0]==data["keys"][1]!=data["keys"][2]!=data["keys"][3]
            cases=data["cases"]
            assert len(cases)==len({c["goal"]for c in cases})==867
            fit=dict(seed=seed,face=face)
            meta.append(dict(**fit,**data["proof"],card=data["keys"][2],shuffled=data["keys"][3],
                     lens=data["keys"][0],source=proof["digest"],reverse=report.FILES[b.as_posix()],
                     code=signature(data["files"]),n=len(cases),screen=signature([r["screen"]for r in cases])))
            for arm in ARMS:
                for form,n in (("common",384),("novel",384),("retained",96),("later",3)):
                    batch=[c for c in cases if c["form"]==form]
                    assert len(batch)==n
                    agg=Counter()
                    table=defaultdict(dict)
                    panel=dict(**fit,mode=arm,form=form)
                    for row in batch:
                        d=row["arms"][arm]
                        assert d["piece"]==int(d["code"]==row["goal"])>=d["match"]
                        size=row["size"]
                        assert len(d["code"])==64 and 0<=d["correct"]<=d["light"]<=size
                        assert d["light"]==(min(72,size) if arm=="tail"else size)
                        assert d["match"]==int(d["correct"]==size)
                        key=(row["j"],row["q"])
                        assert row["change"]not in table[key]
                        table[key][row["change"]]=d["code"]
                        agg["total"]+=size
                        agg.update({k:v for k,v in d.items()if k!="code"})
                    marks=0
                    merged=0
                    robust=0
                    if n==384:
                        assert len(table)==96
                        for (j,q),codes in table.items():
                            assert set(codes)=={0,1,2,3}
                            slots=len(set(codes.values()))
                            pair=sum(codes[k]!=codes[k^1]for k in (0,2))
                            role=sum(codes[k]!=codes[k^2]for k in (0,1))
                            groups.append(dict(**panel,j=j,q=q,distinct=slots,tool=pair,job=role,
                                               receipt=signature(codes)))
                            merged+=int(slots==1)
                            marks+=1
                            robust+=int(slots==4)
                    details.append(dict(**panel,n=n,quartets=marks,distinct=robust,merged=merged,
                        total=agg["total"],displayed=agg["light"],characters=agg["correct"],
                        exact=agg["match"],pieces=agg["piece"],tested=n if arm!="tail"else 0,
                        unaffected=agg["same"],unsigned=agg["unsigned"],row=agg["row"],crop=agg["truncated"]))
    for name,t in (("runs",meta),("inputs",details),("worlds",groups)):
        for start in range(0,len(t),2500):
            report.output("foldout_%s_%02d.csv"%(name,1+start//2500),t[start:start+2500])


if __name__=="__main__":emit()
