"""FRONTROW. PROSCENIUM on a simulated desk with actual optical replies."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
from proscenium_pack import (folder,guard,identity,code as packcode,load,setup,proof,
                              TOTAL,DECK,torch,sha,pin,save,read,fingerprint,sim,cases)
from reed_run import turn,Desk,gap,controls


def pictures(i):return [cases.task(i,n)for n in cases.optical()]


def code():
    return dict(parent=pin(packcode()),desk=sha(Path(__file__)))


def uninterrupted(actor,pixels,task,checkpoint,repeat):
    s=actor.origin()
    p=None
    rows=[]
    for _,prompt,layout in task["turns"]:
        if p is None:p=Desk(pixels,layout,prompt)
        else:
            if p.down or p.pending:break
            s=gap(actor,s,p)
            p.post(pixels,layout,prompt)
        # Checkpoint the first typing in the visit, even an unwanted start.
        s,p,row=turn(actor,s,p,checkpoint,pixels,repeat)
        if row["snapshot"]is not None:checkpoint=None
        rows.append(row)
    return rows


def path(d,n,phase):
    return d/f"front{n}_{phase}.json"


def sealed(d,n,phase):
    s=read(path(d,n,phase))
    assert s["digest"]==pin(s["proof"])
    return s


def validated(h,i):
    d=folder(h,i)
    meta=read(d/"front.json")
    assert meta["code"]==code()and meta["package"]==proof(h,i)["sha"]
    runs=[]
    for j,t in enumerate(pictures(i)):
        x,y=[sealed(d,j,p)for p in ("exam","repeat")]
        trial=x["proof"]
        assert trial==y["proof"]and trial["index"]==j and trial["task"]==pin(t)and trial["meta"]==pin(meta)
        runs.append((trial,x["seconds"],y["seconds"]))
    return runs


@torch.no_grad()
def run(h,i,phase):
    assert phase in ("check","exam","repeat")
    repeat=phase=="repeat"
    d=folder(h,i)
    actor,doc=load(h,i,"returning","joint")
    pixels,ref=sim.atlas(h)
    before=identity(actor)
    tasks=pictures(i)
    order=lambda seq:list(seq)[::(-1 if repeat else 1)]
    with sim.model.routed(actor.author.net,"slow"):
        audit=[controls(actor,pixels,t)for t in tasks]
        meta=dict(seed=i,code=code(),deck=DECK,package=doc["sha"],reference=ref,
                  model=before,n=TOTAL,controls=pin(audit))
        latch=d/"front.json"
        if phase=="check"and not latch.exists():save(latch,meta)
        assert read(latch)==meta
        if phase=="check":
            print("FRONTROW optical controls",i,len(audit),pin(audit),flush=True)
            return
        for group in order((0,1)):
            begin=time.monotonic()
            spent=0.
            for j in order(range(group*6,group*6+6)):
                guard(h,i,begin)
                image=path(d,j,phase)
                assert image==image.resolve()
                task=tasks[j]
                if not image.exists():
                    started=time.monotonic()
                    rows=uninterrupted(actor,pixels,task,d/f"keys{j}.npz",repeat)
                    stamp=pin(rows)
                    # Only after the episode has finished. Reuses weights, starts an independent state.
                    refs=sim.direct(actor,task)
                    assert stamp==pin(rows)
                    result=dict(index=j,task=pin(task),meta=pin(meta),turns=rows,control=refs)
                    if repeat:assert result==sealed(d,j,"exam")["proof"]
                    delay=time.monotonic()-started
                    save(image,dict(proof=result,digest=pin(result),seconds=delay))
                r=sealed(d,j,phase)
                q=r["proof"]
                assert q["task"]==pin(task)and q["meta"]==pin(meta)and q["index"]==j
                if repeat:assert q==sealed(d,j,"exam")["proof"]
                spent+=r["seconds"]
                a=q["turns"]
                print("FRONTROW simulated",i,phase,j,len(a),sum(x["ticks"]for x in a),
                      sum(x["press"]for x in a),sum(x["submit"]for x in a),
                      sum(bool(x["snapshot"])for x in a),round(spent,1),flush=True)
                guard(h,i,begin)
            assert spent<3600
    assert before==identity(actor)
    if repeat:validated(h,i)


if __name__=="__main__":
    setup()
    for k in sys.argv[4:]:run(Path(sys.argv[1]),int(k),sys.argv[3])
