"""UNDERTONE. Counterfactuals at one owner's turn onset. Examiner only."""
from pathlib import Path
from types import SimpleNamespace
from time import monotonic
import sys
import os
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from broadsheet_run import w,r,world,circuit,open_only,policy,room,actor,scripts as reference

MAX=32
PARTS=("live","core","goal","core_goal","self","core_self","goal_self","fresh")
MORE=("cascade","links","rolling","banks")
EXTRA=("raw","sham","other_core","other_self")


def scripts():
    return reference()|{k:w.digest(Path(__file__).resolve().parent/(k+".py"))for k in
            ("undertone_run","marquee_cell","seafold_read","scriptorium_cell","refrain_cell","longview_cell")}


def choose(case,slot):
    plan=world.plan(case)
    topic=plan["posts"][slot][1]
    if slot==0 or topic=="story":return None
    if topic in ("hello","chosen","quiet"):return topic
    return "fact"if case<8 else "visible"


def span(layout):
    lengths=[sum(row)for row in layout]
    owner=sum(lengths[:-2])
    author=owner+lengths[-2]
    return lengths,owner,author,sum(lengths)


def contexts(old,fresh,donor,layout,large):
    sizes,goal,own,n=span(layout)
    assert old.shape==fresh.shape==donor.shape==(1,n)
    for k,arm in enumerate(PARTS):
        yield arm,torch.cat([s[:,u:v]for j,(u,v)in enumerate(((0,goal),(goal,own),(own,n)))
                              for s in (fresh if k&(1<<j)else old,)],1)
    if large:
        end=goal-sizes[-3]
        first=end-sizes[-4]
        assert sizes[-4]==6145 and sizes[-3]==6176
        for name,a,b in zip(MORE,(0,first,end,first),(first,end,goal,goal),strict=True):
            h=old.clone()
            h[:,a:b]=fresh[:,a:b]
            yield name,h
    yield "raw",old
    yield "sham",old.clone()
    yield "other_core",torch.cat((donor[:,:goal],old[:,goal:]),1)
    yield "other_self",torch.cat((old[:,:own],donor[:,own:]),1)


def reply(net,item,old,bypass=False):
    s=circuit.begin(net,SimpleNamespace(author=old),item)
    tape=[]
    bad=0
    for j in range(MAX):
        if not s.alive.item():break
        z,gate,active=net.readout.currents(s.output,s.detected,s.evidence,s.onset,s.pending)
        if bypass:z=s.output
        assert torch.isfinite(z).all()
        bad+=int(not net.mask[z.argmax(-1)].item())
        y=z.masked_fill(~net.mask,-torch.inf).argmax(1)
        if not tape:
            p=z.float().softmax(-1)
            leading=p.topk(5)
            initial=dict(raw=int(s.output.argmax(-1)),best=int(z.argmax(-1)),stop=float(p[0,3]),
                         score=float(p[0,y.item()]),confidence=leading.values[0].tolist(),
                         ids=leading.indices[0].tolist(),strength=gate[0].tolist(),start=r.fingerprint(s))
        tape.append(int(y))
        s=actor.advance(net.clock,net.readout,s,y,active)
    return dict(words=tape,bad=bad,pre=w.stamp(old.tolist()),after=r.fingerprint(s),**initial)


def continuous(net,folder,proof,order,zero):
    starts={}
    eligible={}
    contents={}
    for j in order:
        record=folder/("case%02d.json"%j)
        assert w.digest(record)==proof["records"][record.stem]
        posts=w.read(record)["record"]["through"]
        state=zero.clone()
        for k,(line,slot)in enumerate(world.plan(j)["posts"]):
            z=posts[k]
            if choose(j,k):
                starts[j,k]=state.clone()
                contents[j,k]=z
            item=net.sensor.encode(line)
            visible=bool(z["visible"]and item is not None and r.signal(item)==z["heard"])
            if not visible:
                eligible[j]=False
                if item is None:continue
            _,state=circuit.charge(net.clock,state,item.pieces[1:])
            if not z["issued"]or z["issued"][-1]!=3:
                eligible[j]=False
            if z["issued"]:_,state=circuit.charge(net.clock,state,z["issued"])
        eligible.setdefault(j,True)
    return starts,contents,eligible


def mate(j):return j^2


@torch.inference_mode()
def run(h,a,s,phase):
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()and sys.flags.isolated and not sys.flags.optimize
    assert a in policy.ACTORS and s in (1,2,3)and phase in ("probe","exam","replay")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start=monotonic()
    prior=h/("v2broadsheet"+a+str(s))
    proof=w.read(prior/"replay.json")["proof"]
    assert proof==w.read(prior/"exam.json")["proof"]and proof["files"]==reference()
    assert proof["desk"]==w.stamp(world.all_plans())
    net,_,meta=open_only(h/("v2bookstand"+a+str(s)))
    assert meta["policy"]==proof["policy"]
    path=h/("v2undertone"+a+str(s))
    probe=phase=="probe"
    reverse=phase=="replay"
    if phase=="exam":path.mkdir(exist_ok=True)
    room.wait_disk(h)
    order=lambda seq:list(reversed(seq))if reverse else list(seq)
    _,clean=net.clock.advance([[0]])
    starts,trials,valid=continuous(net,prior,proof,order([0,2]if probe else range(12)),clean)
    info=dict(policy=proof["policy"],source=w.digest(prior/"replay.json"),files=scripts(),seed=s,
              layout=[list(g)for g in net.clock.layout],actor=a,limit=MAX,zero=w.stamp(clean.tolist()),items={})
    for j,k in order(sorted(starts)):
        q=world.plan(j)
        line,slot=q["posts"][k]
        item=net.sensor.encode(line)
        other=mate(j)
        assert choose(j,k)==choose(other,k)
        measured=trials[j,k]
        turns=contexts(starts[j,k],clean,starts[other,k],net.clock.layout,a=="onceballadlarge")
        records={}
        for name,state in order(list(turns)):
            records[name]=reply(net,item,state,name=="raw")if item is not None else None
        if item is not None:
            assert records["live"]==records["sham"]
        tag="page%02d_%d"%(j,k)
        live=measured["issued"][:MAX]
        fresh=measured["check"].get("words",[])[:MAX]
        equivalent=int(item is not None and records["live"]["words"]==live)
        independent=int(item is not None and records["fresh"]["words"]==fresh)
        ok=int(valid[j]and valid[other]and equivalent and independent)
        packet=dict(case=j,turn=k,mate=other,slot=slot,group=choose(j,k),arms=records,
               prior=live,clean=fresh,valid=ok,equivalent=equivalent,independent=independent)
        if not probe:
            info["items"][tag]=r.keep(path/(tag+".json"),packet,reverse)
        print(a,s,phase,tag,ok,equivalent,independent,round(monotonic()-start,1),flush=True)
    if probe:return
    assert len(info["items"])==32
    if reverse:assert w.read(path/"exam.json")["proof"]==info
    file=path/(phase+".json")
    if file.exists():assert w.read(file)["proof"]==info
    else:w.write(file,dict(proof=info,seconds=monotonic()-start))


if __name__=="__main__":run(Path(sys.argv[1]).resolve(),sys.argv[2],int(sys.argv[3]),sys.argv[4])
