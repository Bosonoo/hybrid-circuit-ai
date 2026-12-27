"""PLAYHOUSE. Admit a single joint checkpoint to a simulated visit. No OS input."""
from pathlib import Path
from hashlib import sha256
from time import monotonic
from types import SimpleNamespace
import sys,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
from reed_run import (roll,controls,Desk,gap,turn,direct,studio,nn,wire,read,save,build,
                      fingerprint,sha,torch,rows,worlds,GlyphPort,atlas,scripts as ancestry)
import playhouse_train as fit
import playhouse_runner as cell
from playhouse_counts import verify,pin
from playhouse_audit import confirm
ARMS=("linked",)


def size(arm):
    assert arm in ARMS
    return worlds.size("rc")


def state_width(arm):return worlds.state("parent")+160


def scripts(arm):
    return {**ancestry("rc"),**fit.code(),**{n:sha(Path(__file__).with_name(n+".py"))for n in
            ("bookcloth_say","bookcloth_cell","playhouse_counts","playhouse_read","playhouse_mask",
             "playhouse_marks","playhouse_audit","playhouse_runner","playhouse_desk")}}


def paths(home,i,arm):
    assert i in (1,2,3)and arm in ARMS and home.is_dir()
    p=home/"v2playhouse28"/("author"+arm+str(i))
    assert p==p.resolve()and not any((k/".git").exists()for k in (p,*p.parents))
    assert shutil.disk_usage(home).free>17*2**30
    p.mkdir(parents=True,exist_ok=True)
    return p


def source(home,i,arm):
    # Admitted together. No selection based on an unusually good start.
    gates=list(rows("desktop","playhouseaudit"))
    assert len(gates)==1 and gates[0]["diagnostic"]==1
    assert gates[0]["seeds"]==3
    baseline,=[r for r in rows("runs","reed")if r["seed"]==i and r["arm"]=="rc"]
    w,=[r for r in rows("writers","playhouse")if (r["seed"],r["arm"])==(i,arm)]
    d=fit.place(home,i,arm)
    assert sha(d/"writer"/"repeat.json")==w["repeat"]
    assert read(d/"writer"/"repeat.json")["stamp"]==w["exam"]
    assert sha(d/"fit.json")==w["fit"]
    return dict(seed=i,arm=arm,trained=w["last"],fit=w["fit"],reader=w["model"],replay=w["repeat"],
                exam=w["exam"],base=w["base"],origin=baseline["package"],admission=pin(gates))


def newnet():
    body=wire.Writer(wire.Longview(wire.Refrain("large",False,1),"fade",False),"open",False)
    book=studio.u.m.Surface(body.embedding.weight,None,False).book
    return build(book,body,"rc")


def pack(home,i,arm):
    verify()
    confirm()
    dest=paths(home,i,arm)
    signed=source(home,i,arm)
    base=home/"v2reed27"/("rc"+str(i))/"desk.pt"
    assert base.resolve()==base and wire.digest(base)==signed["origin"]
    current=torch.load(base,map_location="cpu",weights_only=True)
    origin=current["author"]
    motor,lens=current["hand"],current["lens"]
    assert current["profile"]["motor"]==fingerprint(motor)and current["profile"]["view"]==fingerprint(lens)
    assert fingerprint(origin["parameters"])==signed["base"]==current["profile"]["main"]
    net=newnet()
    net.load_state_dict(origin["parameters"],strict=True)
    net.eval().requires_grad_(False)
    assert fingerprint(net.state_dict())==signed["base"]
    d=fit.place(home,i,arm)
    f=read(d/"fit.json")
    cfg=f["cfg"]
    assert (cfg["i"],cfg["arm"],cfg["code"],cfg["original"])==(i,arm,fit.code(),signed["base"])
    assert f["mark"]["file"]==signed["trained"]==sha(d/f"step{fit.STEPS}.pt")
    part=nn.ModuleDict(dict(writer=wire.select(net.writer),relay=net.relay,inlet=net.inlet))
    assert fingerprint(part.state_dict())==cfg["first"]
    tape=fit.restore(d,part,cfg,fit.STEPS)
    assert f["tape"]==tape and f["repeat"]==10 and cfg["anchor"]==fit.frozen(net,part)
    params=net.state_dict()
    assert fingerprint(params)==signed["reader"]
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
    print("PLAYHOUSE packed",i,arm,head["count"],receipt["hash"][:16],flush=True)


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
    full=newnet()
    full.load_state_dict(w["parameters"],strict=True)
    full.eval().requires_grad_(False)
    assert fingerprint(full.state_dict())==h["main"]
    assert sum(p.numel()for p in full.parameters())+t["lens"].numel()+h["links"]["hand"]==h["count"]==size(arm)
    speaker=cell.Console(full,studio.Alphabet(w["alphabet"]),w["mask"],"mixed")
    assert speaker.arm==fit.PORT
    port=GlyphPort(SimpleNamespace(read_bytes=lambda:w["alphabet"]))
    return cell.Actor(speaker,hand,port),q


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
        print("PLAYHOUSE",i,arm,stage,stamp["safety"][:16],round(monotonic()-started,2),flush=True)
        return
    assert stamp==read(d/"check.json")
    order=list(range(len(cases)))
    if stage=="repeat":order.reverse()
    for j in order:
        assert monotonic()-started<=3600 and shutil.disk_usage(home).free>17*2**30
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
        print("PLAYHOUSE",i,arm,stage,j,len(rows),sum(r["ticks"]for r in rows),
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
