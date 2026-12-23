"""LINOTYPE offline measurement and restart. No physical inputs or capture."""
from pathlib import Path
from hashlib import sha256
from time import monotonic
import os
import json
import struct
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import linotype_world as test
import linotype_cell as c
import marquee_run as r
from keyway_cell import Writer
from galley_cell import GlyphPort
from marquee_run import w,room,actor,source,freeze

ZERO=np.zeros(3,np.float32)


def payload(s,p,log):
    a=dict(template=s.impression.template,count=s.impression.count)
    if s.speech is not None:
        for k,v in s.speech._asdict().items():a["voice_"+k]=v.numpy().copy()
    for k,v in zip(c.Pen._fields[:5],s.pen[:5],strict=True):a["body_"+k]=v
    x=dict(scene=p.transfer(),brain=list(map(int,s[3:])),hand=list(map(int,s.pen[5:])),log=log)
    a["control"]=np.frombuffer(json.dumps(x,sort_keys=True,allow_nan=False).encode(),np.uint8)
    return a


def stamp(values):
    m=sha256()
    for name,arr in sorted(values.items()):
        m.update(repr((name,arr.shape,arr.dtype.str)).encode())
        m.update(arr.tobytes())
    return m.hexdigest()


def decode(a,atlas):
    x=json.loads(a["control"].tobytes())
    page=test.Page.restored(atlas,x["scene"])
    vision=c.Pair(a["template"],a["count"])
    speech=None
    if "voice_author" in a:
        speech=actor.Activity(*(torch.from_numpy(a["voice_"+k])for k in actor.Activity._fields))
    pen=c.Pen(*(a["body_"+k]for k in c.Pen._fields[:5]),*x["hand"])
    s=c.Live(vision,speech,pen,*x["brain"])
    log=x["log"]
    assert stamp(payload(s,page,log))==stamp(a)
    return s,page,log


def capture(f,s,p,journal,check):
    a=payload(s,p,journal)
    if f is not None:
        if not check and not f.exists():
            with f.open("xb")as stream:np.savez(stream,**a)
        with np.load(f,allow_pickle=False)as stored:
            assert stamp(dict(stored))==stamp(a)
    return stamp(a)


def continue_at(net,s,p,log,saved,trace):
    # All observations are generated in the simulator after the previous
    # applied movement. Log variables are not inputs to the companion.
    digest=sha256()
    first=[]
    while p.time<test.CAP:
        if p.done or p.withdrawn or s.finished:
            if not log["ended"]:log["ended"]=p.time
            if p.time>=log["ended"]+12:break
        before=s
        a,s=net.tick(p.frame(),s)
        if s.proposals!=before.proposals:
            assert s.proposals==before.proposals+1
            log["issued"].append(s.code)
        log["moved"]+=int(a[0]!=0 or a[1]!=0)
        log["pressure"]+=int(a[2]>=.65)
        p.step(a)
        # Save the applied event and the unrounded proposed movement.
        one=struct.pack("<Iddddddiiiiiiii",p.time,*a,p.x,p.y,float(p.down),p.edge,
                        p.applied,p.typed,p.submit,s.code,s.offset,s.pen.index,s.issue)
        digest.update(one)
        if trace and len(first)<10:
            first.append(sha256(one).hexdigest())
            if len(first)==10:log["ten"]=stamp(payload(s,p,log))
        if not trace and ((p.down and p.clicked is not None and p.clicked<48 and p.focus)
                       or s.finished or p.done or p.time>=test.CAP-13):
            return saved(s,p,log,digest.hexdigest())
    tail=dict(ticks=p.time,events=digest.hexdigest(),ten=first,ten_state=log.get("ten",""),
              end_state=stamp(payload(s,p,log)),image=sha256(p.frame().tobytes()).hexdigest(),
              issued=log["issued"],pressure=log["pressure"],moved=log["moved"],
              invalid=s.invalid,issue=s.issue,seen=s.pen.index,phase=s.pen.phase,
              missing=int(bool(s.issue and s.issue!=2)),retries=s.pen.retries,
              typed=p.typed,dropped=p.dropped,applied=p.applied,attempts=p.attempts,
              missed=p.missed,writes=len(p.text),late=p.late,stuck=int(p.down),early=p.early,
              fields=p.wrong_field,overlap=p.double,pending=len(p.pending),submitted=p.submit,
              withdrawn=p.withdraw_tick,freed=p.release_by,after=p.applied-p.on_withdraw if p.withdrawn else 0,
              text=p.text,send=p.send,focus=int(p.focus),complete=int(p.done),
              expiry=int(p.time>=test.CAP and not p.done and not s.finished))
    assert trace and len(first)==10
    return tail


def play(net,atlas,pair,v,f,reverse):
    k,row,arm,case=v
    p=test.Page(atlas,case,row[-1],arm=="withdraw")
    s=net.birth(pair)
    def park(state,world,log,prefix):
        identity=capture(f,state,world,log,reverse)
        hot=int(world.down)
        step=world.time
        result=continue_at(net,state,world,log,None,True)
        if reverse:
            with np.load(f,allow_pickle=False)as disk:
                saved=decode(dict(disk),atlas)
            assert identity==stamp(payload(*saved))
            reloaded=continue_at(net,*saved,None,True)
            assert result==reloaded
        return dict(save=identity,held=hot,when=step,prefix=prefix,**result)
    return continue_at(net,s,p,dict(issued=[],ended=0,pressure=0,moved=0),park,False)


def reference(net,atlas,pair,v):
    # A separate examination only. No output, target or timing from this
    # calculation goes into the action loop.
    k,row,arm,case=v
    screen=test.Page(atlas,case,row[-1],False)
    live=net.birth(pair)
    field=screen.frame().copy()
    visual=net.sensor.see(field,0,pair)
    actual=net.sensor.encode(row[-1])
    assert actor.equal(visual,actual)
    blank=field.copy()
    blank[90:94,60:710]=255
    for image,age in ((field,1),(blank,0)):
        cmd,state=net.tick(image,live,age)
        assert not cmd.any()and state.speech is None and state.finished
    motion,ini=net.tick(field,live)
    screen.wish="unrelated"
    screen.mapping=screen.mapping[::-1]
    screen.message="x"
    motion2,ini2=net.tick(field.copy(),live)
    assert np.array_equal(motion,motion2)
    assert stamp(payload(ini,screen,{}))==stamp(payload(ini2,screen,{}))
    drafts,inv,origin,end=actor.respond(c.One(net.clock.net),net.readout,[actual],net.mask)
    assert drafts[0][0]==ini.code
    return dict(index=k,frame=sha256(field.tobytes()).hexdigest(),eye=r.signal(visual),
                altered=r.signal(actual),draft=drafts[0],invalid=inv[0],
                initial=r.fingerprint(origin),last=r.fingerprint(end))


def setup(h,a,i):
    parent=source.folders(h,a,i)[0]
    receipt=w.read(parent/"replay.json")["proof"]
    assert receipt==w.read(parent/"exam.json")["proof"]
    net,gate=source.load(h,a,i)[:2]
    assert w.flat(net)==receipt["start"]
    mask=torch.tensor(r.b.pack.prompts(h,i)["legal"],dtype=torch.bool)
    atlas,sensor,binary,meta=r.inputs_at(h,i)
    pair=c.Pair(np.frombuffer(binary,"<f4",129*95).reshape(129,95).copy(),
                np.frombuffer(binary,"<i4",95,129*95*4).copy())
    hand=Writer(h,"gru"if a=="bareequalres"else "rc",i,False)
    port=GlyphPort(h/"v2books/edition1/alphabet.json")
    actor=c.Companion(net,gate,sensor,port,hand,mask)
    info=dict(writer=w.flat(net),gate=w.flat(gate),hand=hand.proof,mask=freeze(mask),
              origin=w.digest(parent/"replay.json"),eye=meta,state=actor.clock.buf.size(1),
              modules={n:w.digest(Path(__file__).parent/(n+".py"))for n in
              ("linotype_cell","linotype_world","linotype_run","marquee_cell","marquee_run",
               "keyway_world","keywayr_cell","keyway_cell","galley_cell","porthole_cell",
               "foldoutr_cell","cuebookr_run","cuebook_memory","seafold_read")})
    return actor,atlas,pair,info


@torch.inference_mode()
def run(h,a,i,stage):
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve() and i in (1,2,3)and a in source.FAMILIES
    assert not sys.flags.optimize and sys.flags.isolated and stage in ("sample","exam","replay")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start=monotonic()
    p=h/("v2linotype"+a+str(i))
    rev=stage=="replay"
    room.wait_disk(h)
    if stage=="exam":p.mkdir(exist_ok=True)
    author,atlas,pair,params=setup(h,a,i)
    deck=list(test.visits(params["eye"]["face"]))
    assert len(deck)==40
    meta=dict(author=a,seed=i,order=test.digest(deck),trials={},**params)
    total=0
    for t in reversed(range(len(deck)))if rev else range(len(deck)):
        v=deck[t]
        if stage=="sample" and (v[1][2]!=2 or v[1][0]!="common"):continue
        room.wait_disk(h)
        name="trial%02d"%t
        f=p/(name+".npz") if stage!="sample" else None
        tail=play(author,atlas,pair,v,f,rev)
        exam=reference(author,atlas,pair,v) if v[2]=="ordinary" else {}
        total+=tail["ticks"]
        if stage=="sample":
            print(a,i,"smoke",tail["ticks"],tail["issue"],tail["seen"],tail["held"],
                  tail["submitted"],round(monotonic()-start,2))
            return
        values=dict(visit=t,receipt=test.digest(v),events=tail,control=exam,snapshot=w.digest(f))
        meta["trials"][name]=r.keep(p/(name+".json"),values,rev)
        if len(meta["trials"])in (1,4,12,20,28,36,40):
            print(a,i,stage,len(meta["trials"]),total,round(monotonic()-start,2),flush=True)
    assert w.flat(author.clock.net)==params["writer"]and w.flat(author.readout)==params["gate"]
    if rev:assert w.read(p/"exam.json")["proof"]==meta
    path=p/(stage+".json")
    if path.exists():assert w.read(path)["proof"]==meta
    else:w.write(path,dict(proof=meta,seconds=monotonic()-start,ticks=total))


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve(),sys.argv[2],int(sys.argv[3]),sys.argv[4])
