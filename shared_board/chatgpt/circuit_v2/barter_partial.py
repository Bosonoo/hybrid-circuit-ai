"""BARTER. Recover the interrupted 17:39 UTC snapshot separately from the final evaluation.

For this snapshot the cut is fixed by durable case files, even when later
workers finish. A paired comparison requires the same full worlds in both
arms. No missing trial is scored as a pass, error or silence.
"""
from pathlib import Path
import hashlib,json,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from barter_counts import ACT,exam,pin,tidy,grade,outcome,TARGET,rows
from report import output

CUT={"balanced":192,"fork":179}
STUDY="barterpartial"


def digest(p):
    assert p.resolve()==p and p.is_file()
    with p.open("rb")as f:return hashlib.file_digest(f,"sha256").hexdigest()


def signed(p):
    assert p.resolve()==p
    q=json.loads(p.read_bytes())
    assert q["digest"]==pin(q["proof"])and 0<=q["seconds"]<7200
    return q


def inspect(d,u,cfg):
    file="_".join(map(str,exam.key(u)))
    q=signed(d/(file+"_exam.json"))
    z=q["proof"]
    assert z["case"]==pin(u)and z["source"]==pin(cfg)
    data=z["data"]
    state=d/(file+"_state.pt")
    assert state.stat().st_size<1024**2 and data["saved"]==digest(state)
    log=data["log"]
    answers=[]
    for kind in ACT:
        t=log[kind]
        seq=t["ids"]
        assert t["ended"]==(seq[-1]==3)
        assert len(t["solo"])==len(t["attempt"])==len(seq)
        assert t["bad"]==sum(x!=y for x,y in zip(t["attempt"],seq,strict=True))
        entry=dict(kind=kind,before=t["before"]or"none",after=t["after"],request=t["query"],
             symbol=pin(tidy(t["text"])),target=pin(tidy(u["answers"][len(answers)])),
             raw=int(t["attempt"][0]!=3),sent=int(seq[0]!=3),pieces=len(seq),ended=int(t["ended"]),bad=t["bad"])
        answers.append(dict(entry,ok=outcome(entry)))
    result=grade(u,answers)
    return dict(visit=q["digest"],case=z["case"],state=data["saved"],ms=round(q["seconds"]*1000),
                **{k:result[k]for k in ("silent","roles","operands","counts","ready","left","right","same_amount",
                                                    "complete","bad","truncated","latequiet","raw","opposite")})


def collect(home):
    assert home.resolve()==home and exam.audit()==TARGET
    data=[]
    for a,n in CUT.items():
        d=home/"v2barter30"/"1"/a/"answers"
        assert d.resolve()==d
        cfg=signed(d/"model.json")["proof"]
        assert cfg["seed"]==1 and cfg["arm"]==a and cfg["deck"]==TARGET
        assert cfg["runner"]==digest(Path(__file__).with_name("barter_run.py").resolve())
        manifest={}
        for j,u in enumerate(exam.all_cases()[:n]):
            observed=inspect(d,u,cfg)
            manifest["/".join(map(str,exam.key(u)))]=observed["visit"]
            data.append(dict(seed=1,arm=a,index=j,model=cfg["model"],**observed))
        if n==192:assert signed(d/"exam.json")["proof"]==manifest
    return data


def aggregate(data):
    assert len(data)==sum(CUT.values())
    groups=[]
    common=min(CUT.values())//8*8
    for arm,n in CUT.items():
        mine=[q for q in data if q["arm"]==arm]
        assert len(mine)==n and len({q["model"]for q in mine})==1
        assert len({q["visit"]for q in mine})==n
        for j,u in enumerate(exam.all_cases()[:n]):
            s=mine[j]
            assert s["seed"]==1 and s["case"]==pin(u)and s["index"]==j
            assert s["counts"]<=min(s["left"],s["right"])and s["complete"]<=s["counts"]
            assert s["ready"]==s["roles"]*s["operands"] and s["counts"]+s["same_amount"]<=1
        for panel,part in (("familiar",mine[:96]),("recast",mine[96:common]),("all_received",mine)):
            pairs=list(zip(part[::2],part[1::2]))
            assert all(a["index"]%2==0 and a["index"]+1==b["index"] for a,b in pairs)
            groups.append(dict(seed=1,arm=arm,panel=panel,complete_replays=0,n=len(part),worlds=len(part)//8,
                    extra=len(part)%8,pairs=len(pairs),pair_counts=sum(a["counts"]*b["counts"]for a,b in pairs),
                    **{k:sum(r[k]for r in part)for k in ("silent","roles","operands","ready","counts","left","right",
                                                     "same_amount","complete","bad","truncated","raw","opposite","latequiet","ms")},
                    receipt=pin(part)))
    return groups


def consistency(data):
    """Exploratory. Direction twins, two phrasings and leading roster order."""
    common=min(CUT.values())//8*8-96
    assert common==80 and exam.NAMESPACES==("familiar","recast")
    rows_out=[]
    for arm in CUT:
        pool=[r for r in data if r["arm"]==arm]
        for panel,indices in (("familiar",[(j,)for j in range(96)]),
                              ("recast",[(96+j,)for j in range(common)]),
                              ("joint",[(j,j+96)for j in range(common)])):
            for field in ("roles","operands","ready","same_amount","left","right","counts"):
                y=[int(all(pool[j][field]for j in key))for key in indices]
                n=len(y)
                rows_out.append(dict(seed=1,arm=arm,panel=panel,field=field,n=n,hits=sum(y),
                    paired=n//2,paired_hits=sum(all(y[j:j+2])for j in range(0,n,2)),
                    worlds=n//8,whole_worlds=sum(all(y[j:j+8])for j in range(0,n,8)),
                    digest=pin([indices,y])))
    return rows_out


def main():
    if len(sys.argv)>1:
        assert len(sys.argv)==2
        result=collect(Path(sys.argv[1]))
        groups=aggregate(result)
        for k,values in (("items",result),("summary",groups),("consistency",consistency(result))):
            existing=list(rows(k,STUDY))
            if existing:assert existing==values
            else:output(STUDY+"_"+k+"_001.csv",values)
    data=list(rows("items",STUDY))
    rec=aggregate(data)
    assert rec==list(rows("summary",STUDY)) and consistency(data)==list(rows("consistency",STUDY))
    for r in rec:
        print("BARTER cut",*[r[k]for k in ("arm","panel","n","roles","operands","ready","counts",
                                 "left","right","opposite","same_amount","silent","bad","latequiet","ms")])


if __name__=="__main__":main()
