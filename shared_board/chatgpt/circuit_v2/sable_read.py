"""Frozen independent histories, paired message branches and pre-onset interventions.

Only new inputs are owner pieces, elapsed piece steps and actual issued
pieces. No semantic or action targets are present here. All edits to the
intention are counterfactual diagnostics, never the reported ordinary answer.
"""
from pathlib import Path
import sys
import os
import time
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import seafold_read as reader
import sable_train as fit
from sable_train import w,cell
from seafold_read import freeze,N,WIDTH,answer,Clock

STATES=("original",*cell.ARMS)
DIRECT=tuple((f,d,g) for f in ("common","novel","far")for d in range(4)for g in range(2))
LATER=tuple(("later",k,g)for k in range(4)for g in range(3))
PANELS=DIRECT+(("retained",0,0),("retained",0,1))+LATER
LIMIT=192


def name(index):
    return "%s_%d_%d.json"%index


def ability(model,state):
    values=model.intent.teacher(state[:,-cell.D:]).float()
    assert torch.isfinite(values).all()
    return [x.argmax(-1).tolist()for x in values.split(cell.HEADS,dim=-1)]


def issue(clock,mask,lines,state,dice):
    assert len(lines)==N and all(z[-1]==2 and z[-2]==3 for z in lines)
    _,p=clock.advance([z[:-1]for z in lines],state)
    q,next_state=clock.advance([[2]]*N,p)
    tape,last=answer(clock,mask,[[2]]*N,p,dice)
    assert tape["start"]==freeze(next_state)
    return tape,last,p,dict(lead=freeze(p),forecast=ability(clock.net,next_state),voltage=freeze(q))


def direct(clock,mask,panel,d,g,rolls,far):
    def keep(x):return x[N*g:N*(g+1)]
    dice=rolls[:,N*g:N*(g+1)]
    row=panel[d]
    _,before=clock.advance(keep(row["context"]))
    history=freeze(before)
    story,later,p,meta=issue(clock,mask,keep(row["story"]),before,dice)
    record=dict(story=story,account=history,**meta)
    for k in ("job","tool","effect"):
        record[k],_=answer(clock,mask,keep(row[k]),before)
    if not far:
        single=[row["name"]]*N
        record["instant"],_=answer(clock,mask,single,later)
        record["aside"],changed=answer(clock,mask,[row["aside"]]*N,later)
        record["delayed"],_=answer(clock,mask,single,changed)
    else:
        other=panel[d^1]
        _,twin=clock.advance(keep(other["context"]))
        assert keep(row["story"])==keep(other["story"])
        _,donor=clock.advance([z[:-1]for z in keep(other["story"])],twin)
        record["donor"]=freeze(donor)
        for how,value in (("copy",p[:,-cell.D:-(cell.D-cell.CARRY)]),("swap",donor[:,-cell.D:-(cell.D-cell.CARRY)]),
                          ("zero",torch.zeros_like(donor[:,-cell.D:-(cell.D-cell.CARRY)]))):
            branch=p.clone()
            branch[:,-cell.D:-(cell.D-cell.CARRY)]=value
            assert torch.equal(branch[:,:-cell.D],p[:,:-cell.D])
            words,_=answer(clock,mask,[[2]]*N,branch,dice)
            if how=="copy":assert words==story
            assert torch.equal(branch[:,-(cell.D-cell.CARRY):],p[:,-(cell.D-cell.CARRY):])
            record[how]=words
        assert freeze(p)==meta["lead"]
    assert freeze(before)==history
    return record


def visits(clock,mask,panel,k,g,rolls):
    take=[min(31,g*N+j)for j in range(N)]
    raw=[panel[32*k+y]for y in take]
    count=min(N,32-g*N)
    assert count in (8,12)
    # Last four copies in a padded batch never enter a score.
    dice=rolls[:,[(1,4,6,11,13,17,18,23)[c//4]for c in take]]
    state=None
    result={"n":count}
    for col,key in enumerate(("first","second","aside")):
        result[key],state=answer(clock,mask,[x[col]for x in raw],state)
    assert state is not None
    start=freeze(state)
    lines=[x[3]for x in raw]
    words,_,_,meta=issue(clock,mask,lines,state,dice)
    erased=state.clone()
    erased[:,-cell.D:-(cell.D-cell.CARRY)]=0.
    assert torch.equal(state[:,:-cell.D],erased[:,:-cell.D])
    assert torch.equal(state[:,-(cell.D-cell.CARRY):],erased[:,-(cell.D-cell.CARRY):])
    control,_,_,_=issue(clock,mask,lines,state.clone(),dice)
    exchanged,_,_,changes=issue(clock,mask,lines,erased,dice)
    assert control==words and freeze(state)==start
    if clock.net.arm=="recent":assert exchanged==words
    return dict(result,story=words,sham=control,erased=exchanged,prior=start,after=freeze(erased),
                blank=changes["lead"],**meta)


def policy(base,p,info,device,arm):
    branch="flexible"if arm=="original"else arm
    model,weights=fit.build(base,info,branch,device,False)
    if arm!="original":
        out=p/("author_"+arm)
        trial=w.read(out/"fit.json")
        prefix=w.read(out/"pre.json")
        assert trial["witness"]==prefix["witness"] and trial["method"]==prefix["method"]
        assert trial["updates"][:10]==prefix["updates"][-10:]
        method=trial["method"]
        assert method["files"]==fit.files() and method["input"]==w.digest(p/"deck.json")
        assert method["parent"]==info["weights"] and method["arm"]==arm
        w.load_flat(out/"active.f32",weights,method["params"],trial["trained"])
        assert method["immutable"]==w.flat(model,weights)
    return model.requires_grad_(False).eval()


def one(clock,mask,book,extra,rolls,index):
    family,d,g=index
    if family=="retained":
        return {str(k):answer(clock,mask,z[g*N:(g+1)*N],None)[0]for k,z in enumerate(book["retained"])}
    if family=="later":return visits(clock,mask,extra["later"],d,g,rolls)
    far=family=="far"
    return direct(clock,mask,(extra if far else book)[family],d,g,rolls,far)


@torch.no_grad()
def run(base,p,device,arm,phase):
    assert sys.flags.isolated and not sys.flags.optimize
    assert phase in ("probe","exam","replay") and arm in STATES
    assert device=="cpu"and phase=="probe" or device=="cuda"and sys.platform=="linux"
    start=time.monotonic()
    w.disk(p)
    info,_=fit.source(base,p,device)
    model=policy(base,p,info,device,arm)
    clock=Clock(model,device)
    book=w.read(base/"queries.json")
    extra=w.read(p/"branches.json")
    mask=torch.tensor(book["legal"],dtype=torch.bool)
    rolls=torch.tensor(book["noise"],dtype=torch.float64)
    assert rolls.shape==(LIMIT,24)and len(mask)==WIDTH and mask[3]
    out=p/("author_"+arm)
    attest=dict(seed=info["seed"],arm=arm,source=w.digest(p/"deck.json"),inputs=w.digest(base/"queries.json"),
         state=clock.layout,net=w.flat(model),checks=clock.proof,files=fit.files(),reader=w.digest(Path(__file__)),
         records={})
    attest["state"]=[list(v)for v in clock.layout]
    if phase=="probe":
        # Real early recurrence, retained question and branch. No held stories scored here.
        first=book["retained"][0][:12]
        q,s=clock.advance(first)
        assert torch.isfinite(q).all()
        s0=s.clone()
        a,_=answer(clock,mask,[[3,2]]*N,s,rolls[:4,:12])
        b,_=answer(clock,mask,[[3,2]]*N,s0,rolls[:4,:12])
        assert a==b
        print("reader test",s.shape[1],clock.ticks,freeze(s),flush=True)
        return
    out.mkdir(exist_ok=True)
    rev=phase=="replay"
    ready=time.monotonic()
    for k,index in enumerate(reversed(PANELS)if rev else PANELS):
        trial=one(clock,mask,book,extra,rolls,index)
        key=name(index)
        row=out/key
        if rev:
            assert w.read(row)==trial
            attest["records"][key]=w.digest(row)
        else:attest["records"][key]=w.write(row,trial)
        if k%12==0:print(arm,phase,k,clock.ticks,round(time.monotonic()-ready,2),flush=True)
    attest["ticks"]=clock.ticks
    if rev:assert w.read(out/"exam.json")["proof"]==attest
    w.write(out/(phase+".json"),dict(proof=attest,ready=ready-start,seconds=time.monotonic()-start))


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve(),sys.argv[3],sys.argv[4],sys.argv[5])
