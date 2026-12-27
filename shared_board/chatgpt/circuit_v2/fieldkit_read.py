"""FIELDKIT. Run after PILOTLIGHT on the unchanged writer.

python -I -B fieldkit_read.py INPUTS TRIALS 1
Use trailing 'port' for the equivalent STORYPORT Whole checkpoint.
"""
from pathlib import Path
import sys,time,subprocess
sys.path.insert(0,str(Path(__file__).resolve().parent))
import fieldkit_cases as c
import pilotlight_read as p
from pilotlight_read import cache,split

FIXED="801e7d1b3267add29249f9e0d383229b717351e8299409987b2d00cbcf2a7163"
INPUTS="6679239401f042e89d0149cc5209ce16b2e4b25a8dea1725ed511f8caf4888fa"


def draft(clock,mask,lines,state):
    # Same voltage-to-piece rule as seafold_read.answer for direct questions,
    # same longer cap for every story and every control.
    from seafold_read import freeze,torch
    prob,state=clock.advance(lines,state)
    start=freeze(state)
    ids,bads=[],[]
    alive=torch.ones(12,dtype=torch.bool)
    for _ in range(768):
        if not alive.any():break
        chosen=prob.masked_fill(~mask,-torch.inf).argmax(-1)
        assert torch.isfinite(prob).all()and mask[chosen].all()
        ids.append(torch.where(alive,chosen,-1))
        bads.append(alive&~mask[prob.argmax(-1)])
        clock.x[:,0].copy_(chosen)
        nxt=clock.one()
        state=torch.where(alive[:,None].to(nxt.device),nxt[:,4096:],state)
        clock.buf.copy_(state)
        prob=nxt[:,:4096].cpu().clone()
        clock.ticks+=1
        alive=alive&chosen.ne(3)
    return dict(start=start,end=freeze(state),ids=torch.stack(ids,1).tolist(),
                bad=torch.stack(bads,1).sum(1).tolist()),state


def order(values,again):
    return reversed(list(values))if again else values


def examination(clock,views,mask,again,guard):
    from seafold_read import answer,freeze
    runs={}
    for mode in order(views,again):
        batches=views[mode]
        runs[mode]={}
        for key in order(batches,again):
            group=batches[key]
            # One observation of the world. A question is not an instruction to
            # overwrite the state from which other questions are to be tested.
            guard()
            _,state=clock.advance(group["context"])
            start=freeze(state)
            record=dict(start=start,replies={},after=[])
            for k in order(group["branches"],again):
                lines=group["branches"][k]
                fn=draft if k=="story"else answer
                got,next_state=fn(clock,mask,lines,state.clone())
                record["replies"][k]=got
                if k=="story":
                    # Do not replay a word from a direct answer or from an examiner.
                    for later in group["after"]:
                        reply,next_state=answer(clock,mask,later,next_state)
                        record["after"].append(reply)
                assert start==freeze(state)
            runs[mode][key]=record
    for k in c.GROUPS:assert runs["blind"][k]==runs["blind"][k[:2]+"0"]
    return runs


def scripts():
    return {n:cache.sha(Path(__file__).with_name(n+".py").read_bytes())for n in (
        "fieldkit_read","fieldkit_cases","fieldkit_grade","briar_scenes","briar_prose",
        "pilotlight_read","briar_read","study_buffer","seafold_read","seafold_verify",
        "incharacter_grade","incharacter_cases")}


def consume(src,out,i,port,stage):
    import briar_read as r
    from briar_read import torch,w
    started=time.monotonic()
    assert stage in ("exam","repeat")
    f,mark=p.source_path(out,i,port)
    data=sys.stdin.buffer.read(cache.SIZE+1)
    cache.verify(data,mark)
    home=split(src,cache.mirror(out,f,data))
    dest=home/f"v2fieldkit{i}"
    dest.mkdir(exist_ok=True)
    report=dest/(stage+".json")
    old=home/f"v2pilotlight{i}"
    a,b=(w.read(old/(part+".json"))["proof"] for part in ("exam","repeat"))
    assert a==b and a["scripts"]==p.code()and mark==a["ref"]["whole"]
    earlier=w.stamp(a)
    again=stage=="repeat"
    if report.exists():
        check=w.read(report)["proof"]
        assert check["ref"]==a["ref"]and check["scripts"]==scripts()and check["pilot"]==earlier
        assert not again or check==w.read(dest/"exam.json")["proof"]
        return
    cache.local_wire(w,f,data)
    if port:from storyport_read import source
    else:source=r.source
    heat=[]
    def guard():
        heat.append(r.guard(home))
        assert time.monotonic()-started<3600 and torch.cuda.max_memory_allocated()<=r.k.LIMIT
    with torch.no_grad():
        guard()
        net,ref=source(home,i,"whole")
        assert ref==a["ref"] and mark==w.flat(net)
        clock=r.Clock(net,"cuda")
        ids=r.blue.b.encoder(home)
        tok=r.Tokenizer.from_file(str(home/"v2books/edition1/alphabet.json"))
        mask=torch.tensor(w.read(home/f"v2seafoldcourse{i}"/"queries.json")["legal"],dtype=torch.bool)
        assert w.stamp(mask.tolist())==a["mask"]and clock.proof==a["clock"]
        import fieldkit_grade as grade
        q=c.cases()
        assert c.check(q)==FIXED
        packets=c.stimuli(q,ids)
        assert c.stamp(packets)==INPUTS
        runs=examination(clock,packets,mask,again,guard)
        all_rows=grade.grade(q,runs,tok,mask)
        guard()
        assert w.flat(net)==mark
        path=dest/"tapes.json"
        if not again and not path.exists():r.note(path,runs)
        assert w.read(path)==runs
        proof=dict(ref=ref,pilot=earlier,tapes=w.digest(path),signals=INPUTS,cases=FIXED,scripts=scripts(),
                   mask=a["mask"],steps=clock.ticks,clock=clock.proof,rows=all_rows)
        if again:assert proof==w.read(dest/"exam.json")["proof"]
        r.note(report,dict(proof=proof,seconds=time.monotonic()-started,peak=torch.cuda.max_memory_allocated(),
                           temperature=max(heat)))
        print("FIELDKIT",i,stage,w.stamp(proof),clock.ticks,flush=True)


if __name__=="__main__":
    from study_yielding import Cooperative
    assert sys.flags.isolated and not sys.flags.optimize and len(sys.argv)in (4,5,6)
    src,out=map(Path,sys.argv[1:3])
    i=int(sys.argv[3])
    assert src==src.resolve() and out==out.resolve() and i in (1,2,3)
    assert len(sys.argv)==4 or sys.argv[4]in ("local","port")
    port=len(sys.argv)>4 and sys.argv[4]=="port"
    if len(sys.argv)==6:consume(src,out,i,port,sys.argv[5])
    else:
        f,mark=p.source_path(out,i,port)
        with Cooperative(f)as inp:data=inp.read()
        cache.verify(data,mark)
        for stage in ("exam","repeat"):
            cmd=[sys.executable,"-I","-B",str(Path(__file__).resolve()),str(src),str(out),str(i),
                 "port"if port else "local",stage]
            subprocess.run(cmd,input=data,check=True)
