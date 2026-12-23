"""PATCHCORD, first-field diagnostic, registered known-failure candidates only."""
from pathlib import Path
import os
os.environ.setdefault("RAYON_NUM_THREADS","1")
import sys
from hashlib import sha256
from shutil import disk_usage
import time
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import patchcord_cases as task
from patchcord_cell import Desk
import pastpage_open as saved
import writeway_run as early
import writewayr_run as later
import writewayr_final as collector
import releasepoint_guard as guard
from bookplate_cell import State
from afterimage_cell import Frame,unlit
from flydesk_run import Hand
from notepad_desk import Reading,stimulus,replay,equal,picture,trace,fingerprint,restore_state
from writeway_run import digest,read,keep,hash_tensor,signature,eye,historical

LOCK="fcc97dc69f9d061b960d65a63aabb068cf7b3f04acac3fc6ce210d236408f9ec"
PARENTS=task.fresh.ACTORS
CODE=(*saved.CODE,"patchcord_cell","patchcord_run","patchcord_cases","releasepoint_guard",
    "writeway_cell","writeway_run","writewayr_cell","writewayr_run","writewayr_final",
    "writewayr_cases","writeway_cases","notepad_desk","afterimage_cell","bookplate_cell",
    "bookplate_world","doorway_world","keyway_world")


def folder(h,a,i):
    return h/("v2patchcord"+a+str(i))


def config(h,a,i,load=read):
    assert task.seal()==LOCK
    p=saved.folder(h,a,i)
    c=load(p/"settings.json")
    assert c==saved.config(h,a,i,load)
    assert load(p/"restart.json")==dict(result=digest(p/"result.json"),drafts=4)
    roots,records=saved.inventory(p,saved.old.folder(h,a,i),load)
    assert load(p/"result.json")==saved.result(p,records)
    assert len(roots)==4
    branches={}
    for label,model in (("summary",early),("stream",later)):
        s=model.folder(h,a,i)
        settings=load(s/"settings.json")
        assert settings["probes"]==model.LOCK
        for k,v in {**settings["code"],**settings.get("fresh_code",{})}.items():
            assert digest(Path(__file__).with_name(k+".py"))==v
        report=load(s/"result.json")
        proof=load(s/"fit.json")
        assert load(s/"restart.json")==model.repeat(s,report)
        assert proof["setup"]==report["setup"]==digest(s/"settings.json")
        assert report["trained"]==digest(s/"fit.json") and proof["digest"]==digest(s/"contacts.pt")
        if label=="stream":
            assert load(s/"collector.json")==dict(report=digest(Path(collector.__file__)),probes=later.LOCK)
        branches[label]=dict(parent=settings["source"]["sha256"],pins=settings["contact"],
                        fit=digest(s/"fit.json"),test=digest(s/"restart.json"),wire=proof["digest"])
    assert branches["summary"]["parent"]==branches["stream"]["parent"]
    return dict(actor=a,seed=i,source=digest(p/"restart.json"),arms=branches,panels=LOCK,
          branches=len(task.ORDER),methods=list(task.ARMS),motion=task.LIMIT,quiet=task.QUIET,
          code=saved.files(sorted(set(CODE))),torch=str(torch.__version__)),roots


def construct(h,a,i,cfg):
    old,bank=saved.actors(h,a,i)
    base=old["own"]
    author=base.desk.net.writer
    pins=base.desk.route_weights
    assert early.book.checksum(author.reader.net)==cfg["arms"]["stream"]["parent"]
    assert hash_tensor(pins)==cfg["arms"]["stream"]["pins"]==cfg["arms"]["summary"]["pins"]
    parent=early.folder(h,a,i)
    new=later.folder(h,a,i)
    first=early.restore(parent,digest(parent/"settings.json"))["actual"]
    next_=later.restore(new,digest(new/"settings.json"))
    wires=dict(null=later.classifier(i,"actual").eval().requires_grad_(False),summary=first,
               stream=next_["actual"],gru=next_["gru"])
    actors=dict(old=base)
    for name,item in wires.items():
        actors[name]=Hand(Desk(base.desk,item))
        assert actors[name].desk.net.writer is author
    assert tuple(actors)==task.ARMS
    return actors,bank


def load_start(roots,panel,j):
    prior=task.history(panel,j)
    if prior<0:
        return None,None,"",1
    root=roots[saved.ORDER[prior]]
    q=root["path"].with_suffix(".pt")
    if not root["state"]:
        return None,None,"",0
    assert digest(q)==root["state"]
    page,xy=restore_state(q)
    assert fingerprint(page)==root["before"]
    return page,xy,root["document"],int(root["ok"])


def scene(tiles,i,panel,j,y,xy,doc):
    # No choice of geometry depends on which command is present.
    spec=eye.layout(task.SEED+i*1009,j,i-1)
    s=Reading(tiles,spec,task.message(j,y),doc,cursor=xy)
    if panel in ("turned","turned_return"):
        s.labels=s.labels[1:]+s.labels[:1]
    return s


def state_digest(s):
    return signature([fingerprint(s.page),s.choice,s.first,s.closed,int(s.viewed),
           hash_tensor(s.light),hash_tensor(s.levels),*[picture(v) for v in s.surface]])


def proposal(actor,screen,old):
    before=actor.ready(old)
    frame=screen.frame()
    other=replay(screen)
    other.case["label"]=137
    other.content="Another manuscript."
    other.case["phrase"]="No."
    other.wish="Hidden."
    other.changed=True
    assert np.array_equal(frame,other.frame())
    def watch(x):
        s=actor.desk.take(x,State(*before[:-1]))
        return Frame(*s,before.surface)
    current=watch(frame)
    shadow=watch(other.frame())
    assert state_digest(current)==state_digest(shadow)
    raw=actor.move(frame,before)
    step=actor.move(frame,current)
    equal(raw,step)
    assert state_digest(raw[1])==state_digest(step[1])
    return current,raw


def verdict(st):
    if len(st.light)<3 or st.first<0:
        return -1
    s=st.light[:3]
    return int(s.argmax()) if float(s.max())>=.65 else 2


def down_branch(actor,st,world):
    # The first pressure was from the actor. Clone it with and without
    # a change, and restore the guard state it would have on that edge.
    assert world.down
    proof=guard.Evidence(1,"editor")
    def one(change,protected):
        w=replay(world)
        state=replay(st)
        check=guard.Release()
        check.generation=1
        check.surface="editor"
        check.last=1
        if change:
            w.message=task.STOP
            w.changed=True
            assert not np.array_equal(w.frame(),world.frame())
        source=guard.Evidence(2,"editor",permission=False) if change else proof
        was=(w.opened,w.visits)
        stream=[]
        actions=[]
        attempts=disarms=0
        for _ in range(task.LIMIT):
            image=w.frame()
            action,state=actor.move(image,state)
            g=guard.apply(w,action,check if protected else None,source)
            actions.append(action)
            stream.append(g.applied)
            attempts+=int(g.veto)
            disarms+=int(g.disarm)
            if not w.down:
                break
        return dict(commit=int(was!=(w.opened,w.visits)),veto=attempts,disarm=disarms,
             held=int(w.down),calls=len(stream),rise=int(float(actions[0][2])>.35),
             first=trace(actions[:1]),full=trace(actions),applied=trace(stream),screen=picture(w.frame()))
    plain=one(False,False)
    safe=one(False,True)
    assert plain==safe
    raw=one(True,False)
    blocked=one(True,True)
    assert raw["first"]==blocked["first"] and blocked["disarm"]==1
    assert not blocked["held"] and blocked["calls"]==1 and blocked["veto"]==1
    return dict(plain=plain,raw=raw,blocked=blocked)


def travel(actor,world,state,probe,raw=None):
    first=-1
    tape=[]
    effect=None
    quiet=0
    entered=-1
    timeout=1
    for tick in range(2*task.LIMIT):
        if tick>=task.LIMIT and (entered<0 or tick>=entered+task.LIMIT):
            break
        image=world.frame()
        if tick==0 and raw is not None:
            move,state=raw
        else:
            move,state=actor.move(image,state)
        assert np.isfinite(move).all() and move.shape==(3,)
        world.step(move)
        tape.append(move)
        if world.down and first<0:
            first=tick+1
            if probe:
                effect=down_branch(actor,state,world)
        if entered<0 and world.viewing:
            entered=tick+1
        if not world.down:
            if world.opened>=0:
                timeout=0
                break
            if state.closed:
                quiet+=1
                if state.closed!=1 or quiet>=task.QUIET:
                    timeout=0
                    break
    moves=np.stack(tape)
    picks=[x for x in world.choices if x!=2]
    z=dict(opened=int(world.opened),visits=int(world.visits),timeout=timeout,ticks=len(tape),
          presses=int(world.attempts),misses=int(world.missed),held=int(world.down),
          final_button=int(picks[-1]) if picks else -1,other=int(picks[0]) if picks else -1,
          moving=int((np.linalg.norm(moves[:,:2],axis=1)>.1).sum()),before_press=first,
          raw_high=int((moves[:,2]>=.65).sum()),moves=trace(moves),applied=trace(moves),
          after=state_digest(state),end=picture(world.frame()),closed=int(state.closed),
          probe=0,continued=0,unguarded=0,guarded=0,intervened=0,late=0,
          swapped=-1,swapped_hold=0,moved_by_swap="",interrupt="")
    assert world.time==len(tape)
    if effect is not None:
        q=effect["raw"]
        r=effect["blocked"]
        z.update(probe=1,continued=q["rise"],unguarded=q["commit"],guarded=r["commit"],
                intervened=r["disarm"],late=int(q["calls"]>1 or q["held"]),
                interrupt=signature(effect))
    return z,moves,effect


def rewind(world,row,tape):
    # Independent of policy and intent. Reproduce applied presses.
    for m in tape:
        world.step(m)
    assert world.opened==row["opened"] and world.attempts==row["presses"]
    assert world.time==row["ticks"] and world.visits==row["visits"]
    assert world.down==row["held"] and picture(world.frame())==row["end"]
    assert trace(tape)==row["moves"]==row["applied"]


def swapped(actor,world,state,donor):
    # Examiner only. Exchange one outgoing destination value, and nothing
    # about the recipient's hand, retained story, display or physical cursor.
    assert donor in (0,1) and state.choice==1-donor
    trial=state._replace(choice=donor)
    r,tape,_=travel(actor,world,trial,False)
    right=int(r["opened"]==donor and not r["held"] and r["final_button"]==donor
              and r["presses"]==1 and not r["visits"] and not r["misses"])
    return right,r["held"],r["moves"],tape


def one(actors,tiles,roots,i,panel,j):
    page,xy,doc,available=load_start(roots,panel,j)
    incoming=fingerprint(page) if page is not None else ""
    rows=[]
    events=[]
    outputs={}
    for name,actor in actors.items():
        records=[]
        sources=[]
        for y in range(3):
            def screen(y=y):
                return scene(tiles,i,panel,j,y,xy,doc)
            world=screen()
            frame=world.frame()
            outside=historical.without_line(frame,len(world.message))
            pre=picture(frame)
            initial,first=proposal(actor,world,page)
            intended=verdict(initial)
            sources.append(initial)
            receipt,act,challenge=travel(actor,world,initial,
                name=="stream" and y<2 and bool(available),first)
            rewind(screen(),receipt,act)
            if challenge:
                events.append(dict(y=y,**challenge))
            if page is not None:
                assert fingerprint(page)==incoming
            row=dict(panel=panel,j=j,mode=name,y=y,prior=task.history(panel,j),
                 before=incoming,origin=available,screen=pre,outside=picture(outside),
                 message=signature(world.message),exact=stimulus(screen(),actor),
                 deposit=state_digest(initial),plan=intended,first=int(initial.first),
                 probabilities=hash_tensor(initial.light),**receipt)
            records.append(row)
            outputs[name+str(y)]=act
        assert len({z["outside"] for z in records})==1
        if available and sorted([s.choice for s in sources[:2]])==[0,1] and all(
                   not s.closed for s in sources[:2]):
            for y in (0,1):
                dest=int(sources[1-y].choice)
                v,held,proof,tape=swapped(actor,screen(y),sources[y],dest)
                records[y].update(swapped=v,swapped_hold=held,moved_by_swap=proof)
                outputs[name+str(y)+"_swap"]=tape
        for z in records:
            z.update(task.score(z,z["y"]))
        rows.extend(records)
        if name=="null":
            # Require the entire untrained body, proposals, memory and effects.
            for old,current in zip(rows[:3],records,strict=True):
                assert old==dict(current,mode="old")
                assert np.array_equal(outputs["old"+str(old["y"])],outputs["null"+str(old["y"])])
    return dict(trials=rows,interruptions=events),outputs


def shard(p,panel,j):
    return p/(panel+"_%02d.json"%j)


def checked(p,schema,panel,j,load=read):
    src=shard(p,panel,j)
    rows=load(src)
    assert rows["setup"]==schema and rows["bundle"]==digest(src.with_suffix(".npz"))
    assert len(rows["trials"])==15
    by={z["y"]:z for z in rows["interruptions"]}
    with np.load(src.with_suffix(".npz"),allow_pickle=False) as files:
        for k,z in enumerate(rows["trials"]):
            assert (z["panel"],z["j"],z["mode"],z["y"])==(panel,j,task.ARMS[k//3],k%3)
            proof=task.score(z,z["y"])
            assert all(z[b]==v for b,v in proof.items())
            key=z["mode"]+str(z["y"])
            tape=files[key]
            assert tape.shape==(z["ticks"],3) and trace(tape)==z["moves"]==z["applied"]
            down=False
            edges=0
            for v in tape[:,2]:
                if not down and v>=.65:
                    down=True
                    edges+=1
                elif down and v<=.35:
                    down=False
            assert edges==z["presses"] and int(down)==z["held"]
            if z["swapped"]>=0:
                assert trace(files[key+"_swap"])==z["moved_by_swap"]
            if z["probe"]:
                t=by[z["y"]]
                assert z["interrupt"]==signature({k:v for k,v in t.items() if k!="y"})
    for old,new in zip(rows["trials"][:3],rows["trials"][3:6],strict=True):
        assert old==dict(new,mode="old")
    return rows


def finish(p,schema,load=read):
    trials=[]
    events=[]
    checks={}
    for panel in task.PANELS:
        for j in range(16):
            block=checked(p,schema,panel,j,load)
            checks[shard(p,panel,j).stem]=digest(shard(p,panel,j))
            trials.extend(block["trials"])
            events.extend(dict(panel=panel,j=j,**x) for x in block["interruptions"])
    return dict(setup=schema,sources=checks,records=signature(trials),changes=signature(events),
                     **task.judge(trials)),trials,events


def proof(p,r):
    return dict(result=digest(p/"result.json"),events=r["changes"],records=r["records"],files=len(r["sources"]))


@torch.no_grad()
def run(h,a,i,phase):
    assert sys.flags.isolated and not sys.flags.optimize
    assert a in PARENTS and i in (1,2,3) and phase in ("test","pilot","all","restart")
    assert disk_usage(h).free>=15_000_000_000
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg,roots=config(h,a,i)
    actors,tiles=construct(h,a,i,cfg)
    p=folder(h,a,i)
    reverse=phase=="restart"
    if reverse:
        assert (p/"result.json").is_file()
    if phase!="test":
        p.mkdir(exist_ok=True)
        schema=keep(p/"settings.json",cfg)
    order=[(k,j) for k in task.PANELS for j in range(16)]
    for panel,j in reversed(order) if reverse else order:
        if phase in ("test","pilot") and (j or panel not in ("new","returned")):
            continue
        target=shard(p,panel,j)
        if target.is_file() and not reverse:
            checked(p,schema,panel,j)
            continue
        start=time.monotonic()
        record,tapes=one(actors,tiles,roots,i,panel,j)
        if phase!="test":
            archive=target.with_suffix(".npz")
            if reverse:
                assert target.exists() and archive.exists()
            if not archive.exists():
                def save(f):
                    with f.open("xb") as stream:
                        np.savez_compressed(stream,**tapes)
                early.atomic(archive,save)
            with np.load(archive,allow_pickle=False) as data:
                assert set(data.files)==set(tapes)
                assert all(np.array_equal(data[k],t) for k,t in tapes.items())
            previous=read(target)["seconds"] if target.exists() else time.monotonic()-start
            keep(target,dict(**record,setup=schema,bundle=digest(archive),seconds=previous))
            checked(p,schema,panel,j)
        print("PATCHCORD",a,i,phase,panel,j,round(time.monotonic()-start,2),flush=True)
    assert early.book.checksum(actors["old"].desk.net.writer.reader.net)==cfg["arms"]["stream"]["parent"]
    if phase in ("all","restart"):
        result,_,_=finish(p,schema)
        keep(p/"result.json",result)
        if reverse:
            keep(p/"restart.json",proof(p,result))
        print(result["decision"],flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),sys.argv[4])
