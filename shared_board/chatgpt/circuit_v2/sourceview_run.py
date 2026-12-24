"""SOURCEVIEW. Perceived questions select evidence before a page is offered.

Reopen a sealed simulated visit, recover the draft the hand actually
submitted and compare proposals from identical, continuous states.
No simulation of a physical click to open the draft is credited here.
"""
from pathlib import Path
from time import monotonic
import sys
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from sourceview_fit import c,w,data,home,scripts,cases
import pagekeep_run as desk
from pagekeep_run import policy,actor,r
from broadsheet_run import recovered,gap,page
from backleaf_run import see
from incharacter_cases import name,short
from broadsheet_scores import words


def files():
    return {**scripts(),**desk.scripts(),**{k:w.digest(Path(__file__).with_name(k+".py"))
            for k in ("sourceview_run","backleaf_run","broadsheet_scores")}}


def load(h,i):
    root=home(h,i)
    proof=w.read(root/"fit.json")["proof"]
    assert proof==w.read(root/"repeat.json")["proof"]and proof["spec"]["script"]==scripts()
    assert proof["spec"]["seed"]==i
    kit={}
    for k,info in proof["arms"].items():
        n=c.make(i,k)
        assert w.flat(n)==info["before"]and n.count==info["params"]
        w.load_flat(root/(k+".f32"),n,n.count,info["after"])
        kit[k]=n.eval().requires_grad_(False)
    return kit,dict(learned=w.digest(root/"fit.json"),repeat=w.digest(root/"repeat.json"),
              columns=proof["spec"]["columns"])


def emit(net,start,report=True,focus=None):
    branch=start.detected.clone()
    if not report:branch[:,0]=0.
    s=start._replace(detected=branch)
    tape=[]
    invalid=[]
    for k in range(192):
        raw,_,active=net.readout.currents(s.output,s.detected,s.evidence,s.onset,s.pending)
        z=c.spelling(focus,k,raw)
        assert torch.isfinite(z).all()
        proposed=z.argmax(1)
        sent=z.masked_fill(~net.mask,-torch.inf).argmax(1)
        assert net.mask[sent].all()
        blocked=~net.mask[proposed]
        if focus is None:
            check,_,bad,_=actor.propose(net.readout,s,net.mask)
            assert torch.equal(sent,check)and torch.equal(blocked,bad)
        invalid.append(int(blocked))
        tape.append(int(sent))
        s=actor.advance(net.clock,net.readout,s,sent,active)
        focus=c.confirmed(focus,k,sent[0])
        if not bool(s.alive[0]):break
    return s,dict(tape=tape,invalid=invalid,bad=sum(invalid),text=words(net.sensor.tokenizer,tape),
                  end=r.fingerprint(s),stopped=int(tape[-1]==3))


def check(out,record):
    seq=record["issued"]
    assert out["tape"][:len(seq)]==seq and sum(out["invalid"][:len(seq)])==record["blocked"]
    if record["submitted"]:
        assert seq==out["tape"]and out["text"]==record["sent"]and out["stopped"]
    if seq and seq[-1]==3:assert len(seq)==len(out["tape"])
    return int(len(seq)==len(out["tape"]))


def restore(net,atlas,face,task,src,proof,j):
    base=src/("case%02d"%j)
    assert w.digest(base.with_suffix(".json"))==proof["records"][base.name]
    archive=w.read(base.with_suffix(".json"))
    assert w.digest(base.with_suffix(".npz"))==archive["seal"]
    rec=archive["record"]
    assert rec["identity"]==w.stamp(task)
    with np.load(base.with_suffix(".npz"),allow_pickle=False)as z:arr=dict(z)
    assert desk.original.stamp(arr)==rec["snapshot"]
    s,p,log=recovered(arr,atlas)
    assert log==rec["through"][:2]and not p.down
    story=rec["through"][2]
    s=gap(net,s,p)
    p.post(atlas,*page(atlas,face,task,2))
    item=policy.receive(net,p.frame(),s.working.impression,False)
    assert r.signal(item)==story["heard"]
    paper=story["sent"]if story["submitted"]else ""
    chosen=name(paper,task["original"]["setup"]+" "+task["posts"][2][0])
    meta=dict(case=j,file=proof["records"][base.name],archive=archive["seal"],snapshot=rec["snapshot"],
              own=chosen,submitted=story["submitted"],page=paper,read=story["visible"],
              stage=story["reason"],admitted=int(item is not None),examined=0,matched=0,original=0)
    if item is None:return None,rec,meta
    after,doc=emit(net,policy.begin(net,s.working.speech,item))
    n=check(doc,story)
    meta.update(written=doc,matched=n,examined=1)
    # Only a faithful recreation can support additional turns. Keep
    # missed or incomplete openings in the assigned denominator.
    return after if n else None,rec,meta


def gate(net,kit,s,item):
    cols=net.clock.net.interaction.cols
    feat=c.preview(cols,item,s)
    assert feat.shape==(1,c.D)and torch.isfinite(feat).all()
    conf=float(s.output.masked_fill(~net.mask,-torch.inf).softmax(-1).max())
    predictions={}
    for method in c.ARMS:
        choice,risk=kit[method](feat)
        predictions[method]=dict(route=int(choice.argmax(1)),risk=float(risk.sigmoid()),
                                weights=choice.softmax(1)[0].tolist())
    plan={}
    for mode in c.MODES:
        g=predictions["gru"if mode=="gru"else"bounded"]
        plan[mode]=c.decide(g["route"],g["risk"],conf,mode)
    assert plan["seek"]==plan["blank"]==plan["wrong"]
    return dict(values=predictions,confidence=conf,branches=plan,
                current=w.stamp(feat.flatten().tolist()))


def visual(net,kit,pair,atlas,cfg,text):
    held=text[:c.VIEW]
    if len(held)>0:
        observed=see(net,pair,atlas,cfg,held)or ""
    else:
        # There are no starts in an empty view.
        observed=""
    f=c.look(kit["inspect"],net.sensor.tokenizer,observed)
    peak=int(f.mass.argmax())
    seen,_=c.section(observed)
    word=seen[peak]if f.mass.sum()>0 else ""
    return f,dict(length=len(held),light=w.stamp(observed),read=int(held==observed),mass=float(f.mass.max()),
              entry=word,rank=peak if word else -1)


def branch(net,kit,pair,atlas,cfg,s,item,reader,reverse):
    start=policy.begin(net,s,item)
    first=r.fingerprint(start)
    choice=gate(net,kit,start,item)
    alt={}
    keys={}
    for m in c.MODES:
        route=choice["branches"][m]
        keys[m]=("free","report","focus")[route]if route!=2 or m not in ("blank","wrong")else m
    assert keys["old"]=="report"and keys["free"]=="free"
    masks={}
    for key in sorted(set(keys.values()),reverse=reverse):
        lens=None
        if key not in ("free","report"):
            lens,masks[key]=visual(net,kit,pair,atlas,cfg,reader(key))
        _,value=emit(net,start,key=="report",lens)
        alt[key]=value
        assert first==r.fingerprint(start)
    if "blank"in alt:
        assert alt["blank"]==alt["free"]
    assert choice==gate(net,kit,start,item)
    return dict(**choice,read=masks,paths=keys,replies=alt,start=first)


def test(net,kit,pair,atlas,config,j,draft,task,reverse):
    after,rec,cause=draft[j]
    other=draft[j^1][2]
    cause["other"]=other["own"]
    if after is None:return dict(draft=cause,rows={})
    cfg,_=page(atlas,config["face"],task,3)
    def reveal(key):
        return ""if key=="blank"else (other if key=="wrong"else cause)["page"]
    def view(post):
        seen=see(net,pair,atlas,cfg,post)or ""
        item=net.sensor.encode(seen)
        if item is not None:assert torch.equal(torch.from_numpy(item.lag[None,131:643]),c.meaning([seen]))
        return item,int(seen==post)
    def order(it):return list(it)[::-1]if reverse else it
    turns={k:view(t)for k,t in cases.questions(task).items()}
    assert r.signal(turns["name"][0])==rec["through"][3]["heard"]
    hello=turns["hello"][0]
    if hello is not None:
        later,aside=emit(net,policy.begin(net,after,hello))
        cause["aside"]=aside
    else:later=None
    replies={}
    for delay,history in order(enumerate((after,later))):
        if history is None:continue
        snapshot=r.fingerprint(history)
        for key,(item,read)in order(turns.items()):
            if item is None:continue
            result=branch(net,kit,pair,atlas,cfg,history,item,reveal,reverse)
            if not delay and key=="name":
                cause["original"]=check(result["replies"]["report"],rec["through"][3])
            if not delay and key=="hello":assert result["replies"]["report"]==cause["aside"]
            assert snapshot==r.fingerprint(history)
            replies[f"{delay}_{key}"]=dict(**result,before=snapshot,visible=read,heard=r.signal(item))
    return dict(draft=cause,rows=replies)


@torch.no_grad()
def run(h,i,panel,phase):
    data.check(h)
    t=monotonic()
    assert panel in desk.trials.SERIES and phase in ("exam","replay")
    kit,config=load(h,i)
    net,pair,layout=desk.retrieve(h,i,"keep")
    from seafold_read import freeze
    assert freeze(net.clock.net.interaction.cols)==config["columns"]
    atlas,pin=desk.desk.surface.atlas(h)
    tasks=desk.trials.panels(panel)
    src=desk.place(h,i,"keep")/panel
    proof=w.read(src/"exam.json")["proof"]
    assert proof==w.read(src/"replay.json")["proof"]and layout["policy"]==proof["policy"]
    assert proof["files"]==desk.scripts()and proof["atlas"]==pin and proof["desk"]==w.stamp(tasks)
    reverse=phase=="replay"
    values=list(range(4))[::-1]if reverse else list(range(4))
    draft={j:restore(net,atlas,layout["face"],tasks[j],src,proof,j)for j in values}
    out=home(h,i)/panel
    out.mkdir(exist_ok=True)
    info=dict(seed=i,panel=panel,parents=config,policy=layout["policy"],code=files(),
          source=w.digest(src/"exam.json"),recheck=w.digest(src/"replay.json"),cases={})
    for j in values:
        data.free(h)
        result=test(net,kit,pair,atlas,layout,j,draft,tasks[j],reverse)
        p=out/("case%d.json"%j)
        if reverse or p.exists():assert w.read(p)==result
        else:w.write(p,result)
        info["cases"][str(j)]=w.digest(p)
        print("SOURCEVIEW",i,panel,phase,j,len(result["rows"]),round(monotonic()-t,1),flush=True)
    info["ticks"]=net.clock.ticks
    if reverse:assert info==w.read(out/"exam.json")["proof"]
    file=out/(phase+".json")
    if file.exists():assert w.read(file)["proof"]==info
    else:w.write(file,dict(proof=info,seconds=monotonic()-t))
    print("Verified",i,panel,phase,w.stamp(info),flush=True)


if __name__=="__main__":run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),*sys.argv[3:])
