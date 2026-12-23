"""Frozen whole-phrase rearrangement with the existing visible strip."""
from pathlib import Path
from types import SimpleNamespace
from time import monotonic
import os
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import counterphrase_cases as cases
import carrytone_run as old
from carrytone_run import w,screen,receive,base,basis,freeze,ARMS,KINDS


def files():
    return {**old.scripts(),**{n:w.digest(Path(__file__).with_name(n+".py"))for n in
                   ("counterphrase_cases","counterphrase_run")}}


def observe(h,i,ref):
    atlas,sensors,binary,identity=base.inputs_at(h,i)
    assert ref["proofs"]["eye"]==identity
    reader=base.make(h/f"v2penrest{i}",i,binary,True)
    policy=SimpleNamespace(sensor=SimpleNamespace(old=sensors.old,encode=lambda x:x))
    def encode(s):return [k+8 for k in sensors.tokenizer.encode(s).ids]
    seen=set()
    for j,practice in enumerate((base.cases.practice(i),old.world.practice(i))):
        ids=[encode(q)for q,_ in practice]
        assert w.stamp(ids)==ref["proofs"]["course"][j]["cues"]
        seen.update(map(tuple,ids))
    prior=old.cases.check()
    previous=w.read(h/f"v2carrytone{i}"/"frames.json")
    compare={q[-1]:z for q,z in zip(prior,previous,strict=True)}
    images=[]
    codes=[]
    for r,(lead,j,n,span,pos,y,words)in enumerate(cases.check()):
        task=screen.plan(12+r%4)
        cfg=dict(task["display"][0],face=identity["face"])
        view=screen.Desk(atlas,cfg,task["posts"][0][0])
        view.focus=view.down=True
        view.break_in(words)
        pixels=view.render()
        got=receive(policy,pixels,reader,True)
        assert got
        code=encode(got)
        stamp=w.stamp(code)
        peer=compare.get(words)
        if peer:assert peer["input"]==stamp
        images.append(dict(row=r,lead=lead,j=j,n=n,span=span,pos=pos,y=y,
                   exact=int(words==got),overlap=int(tuple(code)in seen),
                   input=stamp,bag=w.stamp(sorted(code)),pieces=len(code),glyphs=len(words),
                   image=freeze(torch.from_numpy(pixels)),again=peer["row"]if peer else -1))
        codes.append(code)
    return basis.padded(codes),images


@torch.no_grad()
def run(h,i,mode):
    assert sys.flags.isolated and not sys.flags.optimize
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()and i in (1,2,3)
    assert mode in ("exam","replay")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start=monotonic()
    old.room.wait_disk(h)
    p=h/f"v2carrytone{i}"
    parents=h/f"v2damper{i}"
    src=w.read(p/"replay.json")["proof"]
    assert src==w.read(p/"exam.json")["proof"]and src["files"]==old.scripts()
    assert w.digest(p/"frames.json")==src["deck"]and w.digest(parents/"replay.json")==src["parent"]
    ref=w.read(parents/"replay.json")["proof"]
    assert ref["files"]==old.methods()
    x,images=observe(h,i,ref)
    path=h/f"v2counterphrase{i}"
    reverse=mode=="replay"
    if not reverse:path.mkdir(exist_ok=True)
    proof=dict(seed=i,files=files(),parent=w.digest(p/"replay.json"),
        deck=base.keep(path/"frames.json",images,reverse),input=freeze(x),sets={})
    print("read",i,mode,len(images),sum(x["exact"]for x in images),sum(x["overlap"]for x in images),flush=True)
    keys=[(k,a)for k in KINDS for a in ARMS]
    for k,a in reversed(keys)if reverse else keys:
        tag=k+"_"+a
        net,digest=old.load(h,i,k,a,ref)
        before=p/(tag+".json")
        assert w.digest(before)==src["sets"][tag]
        earlier=w.read(before)
        assert earlier["weights"]==digest
        # Keep both paired directions in the same full matrix. The second
        # process recomputes each full matrix, visiting models in reverse.
        raw=net(x,True)
        error=float((raw-net(x)).abs().max())
        assert torch.isfinite(raw).all()and error<old.LIMIT
        vote=raw.softmax(1)[:,0]
        compare=max(abs(float(vote[r["row"]])-earlier["stop"][r["again"]])for r in images if r["again"]>=0)
        assert compare<old.LIMIT and w.flat(net)==digest
        evidence=dict(weights=digest,prior=src["sets"][tag],serial=error,compare=compare,
                     outputs=raw.tolist(),stop=vote.tolist())
        proof["sets"][tag]=base.keep(path/(tag+".json"),evidence,reverse)
    if reverse:assert proof==w.read(path/"exam.json")["proof"]
    out=path/(mode+".json")
    if out.exists():assert proof==w.read(out)["proof"]
    else:w.write(out,dict(proof=proof,seconds=monotonic()-start))
    print("accepted",i,mode,len(proof["sets"]),round(monotonic()-start,2),flush=True)


if __name__=="__main__":run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3])
