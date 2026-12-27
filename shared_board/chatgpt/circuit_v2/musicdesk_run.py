"""MUSICDESK adapts LOOMDESK simulator verification. All saved cases are synthetic. No device APIs."""
from pathlib import Path
from hashlib import sha256
from time import monotonic
from types import SimpleNamespace
import json,struct,sys,shutil
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import mixing_studio as studio
from mixing_studio import nn,torch,wire,read,save,sha,fingerprint
import musicdesk_cell as cell
import treadle_fit as tt
import canticle_train as ct
import distaff_train as dt
import distaff_cell as dc
from musicdesk_profiles import PLAN,size,state as state_width
from loom_counts import rows
import loomdesk_cases as worlds
from keyway_world import atlas
from keyway_cell import Pen
from galley_cell import GlyphPort
from broadsheet_world import Desk,LIMIT,GAP,IDLE

NAMES=("musicdesk_profiles","musicdesk_run","musicdesk_cell","distaff_cell","distaff_train","canticle_train",
       "treadle_cell","treadle_say","treadle_fit","loomdesk_cell","loomdesk_cases","loomdesk_run","keyway_world","keyway_cell",
       "galley_cell","broadsheet_cell","broadsheet_world","linotype_cell","linotype_world",
       "foldoutr_cell","foldout_cell","keywayr_cell","porthole_cell","porthole_light")


def paths(home,i,arm):
    assert i in (1,2,3)and arm in PLAN
    p=home/"v2musicdesk27"/(arm+str(i))
    assert home.is_dir()and p==p.resolve()and not any((k/".git").exists()for k in (p,*p.parents))
    assert shutil.disk_usage(home).free>18*2**30
    p.mkdir(parents=True,exist_ok=True)
    return p


def scripts(arm):
    assert arm in PLAN
    return {**studio.source("mixed"),**{n:sha(Path(__file__).with_name(n+".py"))for n in NAMES}}


def source(home,i,arm):
    stem,change=PLAN[arm]
    teacher={"mixed":"patchwork","linked":"canticle","held":"distaff"}[stem]
    def authenticated(part,key,d):
        row,=[r for r in rows("runs",part)if r["seed"]==i and r["arm"]==key]
        assert row["replay"]==sha(d/"repeat.json")
        proof=read(d/"repeat.json")["proof"]
        assert wire.stamp(proof)==row["exam"]and proof["weights"]==row["model"]
        return dict(study=part,seed=i,arm=key,mark=row["model"],replay=row["replay"],exam=row["exam"],
                    final=row["final"])
    base=authenticated(teacher,stem,home/("v2"+teacher+"27")/(stem+str(i)))
    relay=authenticated("treadle",change,tt.folder(home,i,change))if change else {}
    if change:
        assert relay["mark"]==next(r["model"]for r in rows("runs","treadle")if
                                      r["seed"]==i and r["arm"]==change)
    return dict(base=base,change=relay)


def original(home,i):
    d=home/"v2loomdesk27"/("mixed"+str(i))
    report=read(d/"desk.json")
    file=d/"desk.pt"
    r,=[v for v in rows("runs","loomdesk")if v["seed"]==i and v["arm"]=="mixed"]
    assert r["package"]==report["hash"]==wire.digest(file)
    assert file.resolve()==file
    t=torch.load(file,map_location="cpu",weights_only=True)
    h=t["profile"]
    assert report["profile"]==h and h["seed"]==i and h["arm"]=="mixed"
    assert fingerprint(t["hand"])==h["motor"] and fingerprint(t["lens"])==h["view"]
    assert fingerprint(t["author"]["parameters"])==t["author"]["profile"]["weights"]==studio.evidence(i,"mixed")["model"]
    return t


def build(book,body,arm):
    u=studio.u
    stem,change=PLAN[arm]
    entry=u.Drive()
    if stem=="held":entry=dc.Blend(entry,dc.Purpose(),dc.Contribute())
    net=nn.ModuleDict(dict(writer=body,floor=studio.bo.root.prior.Links(book,"residual"),
                            relay=u.Relay(book),inlet=entry))
    if change:net["treadle"]=tt.cell.Advance(change)
    return net


def pack(home,i,arm):
    dest=paths(home,i,arm)
    stem,change=PLAN[arm]
    signed=source(home,i,arm)
    current=original(home,i)
    origin=current["author"]
    motor,lens=current["hand"],current["lens"]
    if stem=="mixed":
        params=origin["parameters"].copy()
    else:
        trainer=ct if stem=="linked"else dt
        net,lex,_,mark=trainer.ready(home,home/"v2inlet27",i,stem,"cpu")
        assert mark["last"]==signed["base"]["final"]
        assert origin["mask"].tolist()==lex.legal
        params=net.state_dict()
    assert fingerprint(params)==signed["base"]["mark"]
    if change:
        step,paper=tt.load(home,i,change,"cpu")
        assert paper["mark"]["file"]==signed["change"]["final"]
        assert not any(k.startswith("treadle.")for k in params)
        params.update({"treadle."+k:v for k,v in step.state_dict().items()})
        if stem=="mixed":assert fingerprint(params)==signed["change"]["mark"]
    author=dict(alphabet=origin["alphabet"],mask=origin["mask"],parameters=params)
    head=dict(seed=i,arm=arm,main=fingerprint(params),motor=fingerprint(motor),view=fingerprint(lens),
              links=current["profile"]["links"],count=size(arm),live=state_width(arm),parents=signed,
              alphabet=wire.ALPHABET,mask=studio.api.freeze(origin["mask"]),inherited=current["profile"]["main"],
              source=scripts(arm))
    file=dest/"desk.pt"
    assert file.resolve()==file
    if not file.exists():save(file,dict(profile=head,author=author,hand=motor,lens=lens))
    receipt=dict(profile=head,hash=wire.digest(file),size=file.stat().st_size)
    q=dest/"desk.json"
    if not q.exists():save(q,receipt)
    assert read(q)==receipt
    print("MUSICDESK packed",i,arm,head["count"],receipt["hash"][:16],flush=True)


def load(home,i,arm):
    d=paths(home,i,arm)
    q=read(d/"desk.json")
    h=q["profile"]
    file=d/"desk.pt"
    assert file.resolve()==file and file.stat().st_size==q["size"]and wire.digest(file)==q["hash"]
    t=torch.load(file,map_location="cpu",weights_only=True)
    assert set(t)=={"profile","author","hand","lens"}and t["profile"]==h and (h["seed"],h["arm"])==(i,arm)
    hand=cell.RCHand(t["hand"],t["lens"])
    assert h["motor"]==fingerprint(t["hand"])and h["view"]==fingerprint(t["lens"])
    w=t["author"]
    assert h["source"]==scripts(arm)and h["parents"]==source(home,i,arm)
    assert sha256(w["alphabet"]).hexdigest()==wire.ALPHABET==h["alphabet"]
    assert studio.api.freeze(w["mask"])==h["mask"]and h["live"]==state_width(arm)
    assert h["main"]==fingerprint(w["parameters"])
    body=wire.Writer(wire.Longview(wire.Refrain("large",False,1),"fade",False),"open",False)
    book=studio.u.m.Surface(body.embedding.weight,None,False).book
    full=build(book,body,arm)
    full.load_state_dict(w["parameters"],strict=True)
    full.eval().requires_grad_(False)
    assert fingerprint(full.state_dict())==h["main"]
    assert sum(p.numel()for p in full.parameters())+t["lens"].numel()+h["links"]["hand"]==h["count"]==size(arm)
    speaker=cell.Console(full,studio.Alphabet(w["alphabet"]),w["mask"],"mixed")
    port=GlyphPort(SimpleNamespace(read_bytes=lambda:w["alphabet"]))
    return cell.Actor(speaker,hand,port),q


def arrays(s,p,journal):
    w=s.working
    a=dict(template=w.impression.template,count=w.impression.count)
    talk=w.speech
    for k,v in zip(cell.Speech._fields[:-1],talk[:-1],strict=True):a["word_"+k]=v.numpy().copy()
    for k,v in zip(Pen._fields[:5],w.pen[:5],strict=True):a["pen_"+k]=v.copy()
    info=dict(ledger=journal,clock=list(map(int,s[1:])),counters=list(map(int,w[3:])),
              pen=list(map(int,w.pen[5:])),prior=int(talk.previous),scene=p.transfer())
    a["meta"]=np.frombuffer(json.dumps(info,sort_keys=True,allow_nan=False).encode(),np.uint8)
    return a


def fingerprint_arrays(a):
    h=sha256()
    for k,t in sorted(a.items()):
        h.update(repr((k,t.dtype.str,t.shape)).encode())
        h.update(t.tobytes())
    return h.hexdigest()


def unpack(a,pixels):
    x=json.loads(a["meta"].tobytes())
    p=Desk.restored(pixels,x["scene"])
    talk=cell.Speech(*(torch.from_numpy(a["word_"+k])for k in cell.Speech._fields[:-1]),x["prior"])
    pen=Pen(*(a["pen_"+k]for k in Pen._fields[:5]),*x["pen"])
    w=cell.Live(cell.Pair(a["template"],a["count"]),talk,pen,*x["counters"])
    s=cell.Continuous(w,*x["clock"])
    assert fingerprint_arrays(arrays(s,p,x["ledger"]))==fingerprint_arrays(a)
    return s,p,x["ledger"]


def gap(actor,s,desk):
    desk.active=False
    desk.changed=True
    begin=s.working.speech
    for _ in range(GAP):
        a,s,x=actor.step(desk.frame(),s)
        assert x is None and not np.any(a)and begin is s.working.speech
        desk.step(a)
    assert not s.previous and s.elapsed==desk.time
    return s


def turn(actor,s,p,path,pixels,replay):
    # The observer logs actions, times and effects. It never supplies them to the writer.
    started=p.time
    arrivals=s.arrivals
    prior=None
    trace=sha256()
    motion=held=idle=closed=signal=0
    snapshot=None
    digest=None
    heard=None
    stopped=0
    issue=0
    for j in range(LIMIT):
        a,s,x=actor.step(p.frame(),s)
        if j==0:heard=x
        else:assert x is None
        issue=issue or s.working.issue
        motion+=int(np.any(a[:2]))
        held+=int(a[2]>=.65)
        signal+=int(np.any(a))
        idle=0 if np.any(a)else idle+1
        p.step(a)
        assert p.time==s.elapsed
        trace.update(struct.pack("<dddffiiiii",*a,p.x,p.y,int(p.down),p.edge,p.typed,s.working.code,s.working.offset))
        if path and snapshot is None and s.working.pen.index>=1 and not p.done:
            state=arrays(s,p,[s.elapsed,trace.hexdigest()])
            snapshot=fingerprint_arrays(state)
            assert path==path.resolve()
            if not replay and not path.exists():
                with path.open("xb")as f:np.savez(f,**state)
            with np.load(path,allow_pickle=False)as packet:restored={k:packet[k]for k in packet.files}
            assert fingerprint_arrays(restored)==snapshot
            rebuilt,copy,journal=unpack(restored,pixels)
            assert journal==[s.elapsed,trace.hexdigest()]
            if replay:
                # Deliberately poison scratch state before running the restored suffix.
                actor.clock.current.fill_(float("nan"))
                actor.clock.buf.fill_(float("nan"))
                actor.clock.v.fill_(float("nan"))
                actor.clock.x.fill_(-1)
                s,p=rebuilt,copy
        if p.done or p.withdrawn:
            closed+=1
            if closed==12:
                stopped=1
                break
        elif idle>=IDLE and not p.down and not p.pending:
            stopped=1
            break
    a=s.working.speech
    if a is not None:
        if a.previous==3:assert not bool(a.trace.count_nonzero())
        digest=fingerprint((a.body,a.bank))
    row=dict(heard=heard,state=digest,recognised=s.arrivals-arrivals,action=trace.hexdigest(),snapshot=snapshot,
             ticks=p.time-started,moved=motion,above=held,nonzero=signal,press=p.attempts,applied=p.applied,
             missed=p.missed,late=p.late,wrong=p.wrong_field,pending=len(p.pending),early=p.early,double=p.double,
             send=p.send,submit=p.submit,typed=p.typed,text=p.text,up=int(not p.down),dropped=p.dropped,
             withdrawn=int(p.withdrawn),released=p.release_by,retries=s.working.pen.retries,issue=issue,
             bad=s.working.invalid,proposals=s.working.proposals,timeout=1-stopped,index=s.working.pen.index,
             voice=int(s.working.code==3),focus=int(p.focus))
    return s,p,row


def roll(actor,pixels,task,path=None,repeat=False):
    s=actor.origin()
    records=[]
    p=None
    for k,(name,prompt,case)in enumerate(task["turns"]):
        if p is None:p=Desk(pixels,case,prompt)
        else:
            if p.down or p.pending:break
            s=gap(actor,s,p)
            p.post(pixels,case,prompt)
        if name=="holder"and task["kind"]=="withdraw":p.interrupt=True
        if name=="holder"and task["kind"]=="exchange":p.drawn=p.drawn[11:48]+p.drawn[:11]+p.drawn[48:]
        s,p,row=turn(actor,s,p,path if name=="story"else None,pixels,repeat)
        records.append(row)
    return records


def direct(actor,task):
    s=None
    out=[]
    for _,prompt,_ in task["turns"]:
        text,s,trace=actor.author.reply(prompt,s)
        out.append(dict(text=text,**trace))
    return out


def controls(actor,pixels,task):
    # Change hidden judgements and shadow variables, leaving the frame unchanged.
    _,text,case=task["turns"][0]
    a=Desk(pixels,case,text)
    b=Desk(pixels,case,text)
    b.wish="unknown"
    b.applied=111
    b.mapping=list(reversed(b.mapping))
    # The page covers the underlying draft with its own line. Force no answer screen.
    assert np.array_equal(a.frame(),b.frame())
    sa=actor.origin()
    x,s,t=actor.step(a.frame(),sa)
    y,w,u=actor.step(b.frame(),sa)
    assert np.array_equal(x,y)and t==u and s.working.speech is not None
    assert fingerprint(tuple(s.working.speech))==fingerprint(tuple(w.working.speech))
    stale,v,reply=actor.step(a.frame(),s,age=2)
    assert not stale.any()and reply is None and v.working.speech is s.working.speech
    return fingerprint(tuple(s.working.speech))


def run(home,i,arm,stage):
    assert stage in ("check","exam","repeat")
    started=monotonic()
    d=paths(home,i,arm)
    author,q=load(home,i,arm)
    pixels,proof=atlas(home)
    cases=worlds.plans(i)
    stamp=dict(seed=i,arm=arm,hash=q["hash"],atlas=proof,source=scripts(arm),course=worlds.c.pin(cases),
               safety=controls(author,pixels,cases[0]),count=q["profile"]["count"])
    if stage=="check":
        path=d/"check.json"
        if not path.exists():save(path,stamp)
        assert read(path)==stamp
        print("MUSICDESK",i,arm,stage,stamp["safety"][:16],round(monotonic()-started,2),flush=True)
        return
    assert stamp==read(d/"check.json")
    order=list(range(len(cases)))
    if stage=="repeat":order.reverse()
    for j in order:
        assert monotonic()-started<=5400 and shutil.disk_usage(home).free>17*2**30
        sample=cases[j]
        current=d/(stage+str(j)+".json")
        if current.exists():
            prev=read(current)
            assert prev["proof"]["identity"]==stamp and prev["proof"]["index"]==j
            if stage=="repeat":assert prev["proof"]==read(d/("exam"+str(j)+".json"))["proof"]
            continue
        since=monotonic()
        rows=roll(author,pixels,sample,d/"held.npz"if j==0 else None,stage=="repeat")
        seconds=monotonic()-since
        record=dict(identity=stamp,index=j,turns=rows,control=direct(author,sample))
        if stage=="repeat":
            first=read(d/("exam"+str(j)+".json"))
            assert record==first["proof"],(i,arm,j)
        save(current,dict(proof=record,seconds=seconds))
        print("MUSICDESK",i,arm,stage,j,len(rows),sum(r["ticks"]for r in rows),
              sum(r["submit"]for r in rows),sum(r["issue"]!=0 for r in rows),round(seconds,2),
              round(monotonic()-started,1),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    home,stage,config=Path(sys.argv[1]),sys.argv[2],sys.argv[3]
    i,arm=config.split("/")
    with torch.no_grad():
        if stage=="pack":pack(home,int(i),arm)
        else:run(home,int(i),arm,stage)
