"""Reconstruct exactly the recorded SWIVEL decision, then partition the same frozen read."""
from pathlib import Path
import time,sys,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import partition_cell as cell
import swivel_run as base
from swivel_run import (torch,controls,cases,reader,pack,source,identity,prompts,data,
                       setup,fingerprint,sha,pin,read,save)
from stencil_run import choose

ROOT="v2partition29"
PAN="swivel"
MODES=cell.CONDITIONS


def folder(h,i):
    assert h==h.resolve()and h.is_dir()and i in (1,2,3)
    d=h/ROOT/str(i)
    assert d==d.resolve()and all(not(p/".git").exists()for p in (d,*d.parents))
    d.mkdir(exist_ok=True,parents=True)
    return d


def guard(d,t):
    assert time.monotonic()-t<5400 and shutil.disk_usage(d).free>17*2**30+15*2**20
    assert sum(p.stat().st_size for p in d.rglob("*") if p.is_file())<96*2**20


def code():
    return dict(base=pin(base.code()),program=sha(Path(__file__)),unit=sha(Path(cell.__file__)))


def reference(h,i):
    d=base.folder(h,i)
    first,second=[base.recall(d,k)for k in ("exam","repeat")]
    assert first["proof"]==second["proof"]
    return first["proof"]


def recall(d,phase):
    assert phase in ("exam","repeat")
    raw=read(d/(phase+".json"))
    assert raw["digest"]==pin(raw["proof"])and raw["proof"]["code"]==code()
    return raw


def stream(source,networks,prefix,sensor,step,watch):
    parts=list(source["index"].split(32))
    assert len(parts)==72
    features=[None]*72
    readings={a:[None]*72 for a in cases.ARMS}
    masks=[None]*72
    for j in list(range(72))[::step]:
        inputs=data.observations(prefix,sensor,source,parts[j])
        assert inputs[0].size(-1)==136 and not inputs[0][:,:,39].count_nonzero()
        features[j]=fingerprint(inputs[0])
        for a in cases.ARMS[::step]:
            all_scores,index,tol,logtol=cell.classify(networks[a],inputs)
            counts={k:labels.amax(-1)+1 for k,labels in index.items()}
            assert (counts["within"]==3).all()and (counts["shift"]==3).all()
            comma=cases.CROSS[j//3][1]=="comma"
            assert (counts["sentence"]==3-int(comma)).all()
            mark=fingerprint(index)
            if masks[j] is None:masks[j]=mark
            assert masks[j]==mark
            readings[a][j]=dict(scores={r:torch.cat((choose(y),(y*1.e6).round().long()),1)
                                    for r,y in all_scores.items()},
                               discrepancy=round(tol*1.e10),gap=round(logtol*1.e10))
        if not j%10:watch()
    def fold(a,r):
        scores=torch.cat([q["scores"][r]for q in readings[a]],0)
        return scores.view(24,24,4,7).transpose(1,2).contiguous().tolist()
    return dict(input=fingerprint(source),features=pin(features),boundaries=pin(masks),
                positions={a:{r:fold(a,r)for r in MODES}for a in cases.ARMS},
                checks={a:{k:max(q[k]for q in readings[a])for k in ("discrepancy","gap")}for a in cases.ARMS})


def match(trial,old):
    assert (trial["input"],trial["features"])==(old["input"],old["features"])
    for a in cases.ARMS:
        recovered=trial["positions"][a]["native"]
        for j,rows in enumerate(recovered):
            for n,p in enumerate(rows):
                assert [z[:3]for z in p]==old["choices"][a][j][n]
                assert [z[3:]for z in p]==old["logs"][a][j][n]


@torch.no_grad()
def run(h,i,phase):
    assert phase in ("exam","repeat")
    t=time.monotonic()
    d=folder(h,i)
    guard(d,t)
    old=reference(h,i)
    cfg,models=controls(h,i)
    assert old["config"]==cfg
    dest=d/(phase+".json")
    assert dest==dest.resolve()
    if not dest.exists():
        prefix,sensor=reader(h,i,data.base(cfg["cfg"]))
        actor,note=source.load(h,i,"joint")
        assert identity(actor)==cfg["cfg"]["actor"] and note["sha"]==cfg["cfg"]["file"]
        lines=prompts(PAN)
        packet=pack(actor.author,lines)
        assert identity(actor)==cfg["cfg"]["actor"] and pin(lines)==packet["text"]
        del actor
        assert fingerprint((prefix.state_dict(),sensor.state_dict()))==old["observer"]
        proof=stream(packet,models,prefix,sensor,1 if phase=="exam"else -1,lambda:guard(d,t))
        assert fingerprint((prefix.state_dict(),sensor.state_dict()))==old["observer"]
        assert all(fingerprint(m.state_dict())==cfg["models"][a]["weights"] for a,m in models.items())
        match(proof,old["panels"][PAN])
        rec=dict(seed=i,code=code(),reference=pin(old),actors=pin(cfg["models"]),**proof)
        if phase=="repeat":assert rec==recall(d,"exam")["proof"]
        guard(d,t)
        save(dest,dict(proof=rec,digest=pin(rec),seconds=time.monotonic()-t))
    result=recall(d,phase)
    assert result["proof"]["reference"]==pin(old)
    if phase=="repeat":assert result["proof"]==recall(d,"exam")["proof"]
    match(result["proof"],old["panels"][PAN])
    guard(d,t)
    print("PARTITION",i,phase,result["digest"][:14],result["proof"]["checks"],round(result["seconds"],1),flush=True)


if __name__=="__main__":
    setup()
    run(Path(sys.argv[1]),int(sys.argv[3]),sys.argv[2])
