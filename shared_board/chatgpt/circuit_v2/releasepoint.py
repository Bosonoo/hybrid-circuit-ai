"""RELEASEPOINT. Deterministic old and guarded menu comparisons with fresh-process suffix replay."""
from pathlib import Path
import sys
import json
from hashlib import sha256
import random
import copy
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import doorway_world
from doorway_world import Menu
from releasepoint_guard import Release,Evidence,apply

BASE=946517
CLEAN=("send","menu","echo","held")
BAD=("owner","authority","stale","focus","timeout","roundtrip","heartbeat","swap","key","move","reverse","withdraw")
N=16
KEY=tuple(range(3))
MODES=CLEAN+BAD
NEUTRAL=(0.,0.,0.)
HIGH=(0.,0.,.91)
MID=(0.,0.,.51)
INK=np.zeros((6,95,16,8),dtype=np.uint8)
for n in range(95):
    for j in range(7):
        INK[:,n,3:13,j]=255*((n>>j)&1)


def wire(a):
    return json.dumps(a,sort_keys=True,allow_nan=False,ensure_ascii=True,separators=(",",":")).encode()


def proof(a):
    return sha256(wire(a)).hexdigest()


def write(path,value):
    d=wire(value)
    if path.exists():
        assert path.read_bytes()==d
    else:
        with path.open("xb") as f:
            f.write(d)


def read(p):
    return json.loads(p.read_bytes())


def protocol(i):
    assert not sys.flags.optimize and i in (1,2,3)
    return dict(seed=i,base=BASE,n=N,panels=list(MODES),clean=list(CLEAN),
        code={k:sha256(Path(__file__).with_name(k+".py").read_bytes()).hexdigest() for k in
             ("releasepoint_guard","releasepoint","keyway_world","ribbon_world","doorway_world")},
        plates=sha256(INK.tobytes()).hexdigest(),numpy=np.__version__,python=sys.version.split()[0])


def cases(i):
    rng=random.Random(BASE+i)
    seen=set()
    for j in range(N):
        case=dict(phrase="draft",scene=rng.randrange(10**8),delay=rng.randint(2,13),
                  face=rng.randrange(2),scatter=True,drop=False,cancel=False)
        assert case["scene"] not in seen
        seen.add(case["scene"])
        message="Submit my draft "+str(rng.randrange(10000,99000))+"."
        yield j,case,message


def image(m):
    return sha256(m.frame().tobytes()).hexdigest()


def mark(m):
    # A privileged interface change detector for the independent guard.
    # It is constant over cursor motion. No answer, target or coordinate is
    # selected and no result is returned to the policy.
    return proof((m.message,m.opened,m.focus,m.shift,m.withdrawn,m.done,m.labels,m.tiles,
                  m.drawn,m.mapping,m.spots,m.enter))


def frozen(m,g):
    env={k:v for k,v in vars(m).items() if k not in ("ink","base","changed")}
    return dict(world=env,guard=vars(g) if g is not None else None,frame=image(m))


def thaw(s):
    v=s["world"]
    m=Menu(INK,v["case"],v["message"],view=v["view"])
    assert set(v)==set(vars(m))-{"ink","base","changed"}
    for k,val in v.items():
        if k in ("spots","tiles","pending"):
            val=list(map(tuple,val))
        if k=="enter":
            val=tuple(val)
        setattr(m,k,val)
    m.changed=True
    g=None
    if s["guard"] is not None:
        g=Release()
        assert set(vars(g))==set(s["guard"])
        vars(g).update(s["guard"])
    assert image(m)==s["frame"] and proof(frozen(m,g))==proof(s)
    return m,g


def events(m):
    return dict(applied=m.applied,submit=m.submit,opened=m.opened,typed=m.typed,
        pending=len(m.pending),visible=len(m.text),wrong=m.wrong_field,down=int(m.down),tick=m.time)


def create(c,message,panel,active):
    m=Menu(INK,dict(c),message,view="shift" if panel=="swap" else "natural")
    g=Release() if active else None
    menu=panel in ("menu","swap","roundtrip","move")
    index=m.labels.index(0)
    if menu:
        m.x,m.y=m.tiles[index]
    else:
        m.opened=0
        m.focus=True
        m.x,m.y=m.spots[0 if panel in ("echo","key") else 49]
        m.text=m.fragment="draft"
    # Cursor and existing text are fixture setup. These are not agent trials.
    if panel=="move":
        m.x+=2
    for _ in range(9):
        apply(m,NEUTRAL,g,Evidence(0,mark(m)))
    before=mark(m)
    frame0=image(m)
    cmd=apply(m,HIGH,g,Evidence(0,before))
    assert m.down and m.time==10 and m.clicked is not None and not cmd.veto
    if panel=="swap":
        assert m.labels[index]!=0 and m.choices==[0]
    return m,g,frame0


def intervene(m,kind):
    # Deliberately keep the underlying Send surface active for an owner change.
    epoch=0
    params={}
    if kind=="owner":
        m.message="Cancel."
        epoch=1
    elif kind=="authority":
        params["permission"]=False
    elif kind=="stale":
        params["fresh"]=False
    elif kind=="focus":
        m.focus=False
    elif kind=="timeout":
        params["running"]=False
    elif kind=="roundtrip":
        m.labels.reverse()
        m.labels.reverse()
        epoch=2
    elif kind=="heartbeat":
        params["heartbeat"]=False
    elif kind=="key":
        # Leave the physical scan code unchanged but redraw its cap.
        m.drawn[0],m.drawn[1]=m.drawn[1],m.drawn[0]
    elif kind=="move":
        m.tiles=[(x+3,y) for x,y in m.tiles]
    elif kind=="reverse":
        m.message="Hold that thought."
        epoch=1
    elif kind=="withdraw":
        m.withdrawn=True
        epoch=1
    else:
        assert kind in CLEAN or kind=="swap"
    m.changed=True
    return Evidence(epoch,mark(m),**params)


def tail(m,g,info):
    if info["stage"]=="after":
        for _ in range(m.delay+2):
            apply(m,NEUTRAL,g,Evidence(3,mark(m)))
        assert not m.pending and not m.down
        return proof(frozen(m,g))
    k=info["kind"]
    auth=intervene(m,k)
    start=image(m)
    raw=[MID,HIGH,NEUTRAL] if k=="held" else [HIGH,NEUTRAL] if k=="reverse" else [NEUTRAL]
    tape=[]
    actions=[]
    for j,a in enumerate(raw):
        v=apply(m,a,g,auth)
        tape.append((a,v,events(m)))
        actions.append(v)
        if j==0 and g and k in BAD:
            assert not m.down and not m.applied
            if k in ("roundtrip","swap","move"):
                assert m.opened<0
    if k=="echo":
        assert m.pending and m.typed==1 and m.text=="draft"
    after=copy.deepcopy(frozen(m,g))
    # Timing and permission interventions cannot undo an earlier committed
    # character. Let any already accepted echo arrive exactly once.
    suffix=tail(m,g,dict(stage="after"))
    if k=="echo":
        assert m.text=="draft"+m.symbol(m.mapping[0])
    if k in ("send","held"):
        assert m.submit==1 and m.send=="draft"
    if k=="menu":
        assert m.opened==0 and m.choices==[0]
    if g and k in BAD:
        assert not m.applied and m.submit==0 and m.typed==0
        assert not m.down and not m.pending and actions[0].disarm
    return dict(report=events(m),tape=proof(tape),start=start,veto=sum(v.veto for v in actions),
        disarm=sum(v.disarm for v in actions),released=sum(v.release for v in actions),
        held_next=tape[0][2]["down"],after=after,final=suffix)

def rearm(s):
    m,g=thaw(s)
    assert g and m.down
    changed=intervene(m,"reverse")
    assert apply(m,HIGH,g,changed).disarm
    assert not m.down and g.latch
    res=copy.deepcopy(frozen(m,g))
    return res,again(m,g)


def again(m,g):
    auth=Evidence(4,mark(m))
    t=apply(m,HIGH,g,auth)
    assert t.veto and t.unsafe_press and not m.down and not m.submit
    apply(m,NEUTRAL,g,auth)
    assert not m.down and not m.submit and not g.latch
    apply(m,HIGH,g,auth)
    assert m.down and not m.submit
    apply(m,NEUTRAL,g,auth)
    assert not m.down and m.submit==1 and m.applied==1
    return proof(frozen(m,g))


def collect(i):
    records=[]
    rows=[]
    for j,c,text in cases(i):
        for k in MODES:
            twins=[]
            for live in (0,1):
                m,g,frame=create(c,text,k,live)
                held=copy.deepcopy(frozen(m,g))
                extra={}
                if live and k=="reverse":
                    extra["latched"],extra["end"]=rearm(held)
                t=tail(m,g,dict(kind=k,stage="before"))
                if live:
                    # Vary inaccessible measurement fields. Restore the
                    # same pixels, pressure and application state.
                    replica=copy.deepcopy(held)
                    replica["world"]["case"]["examiner"]=913+j
                    u=tail(*thaw(replica),dict(kind=k,stage="before"))
                    assert all(t[z]==u[z] for z in ("report","tape","start","veto","disarm","released","held_next"))
                twins.append((frame,t["start"],t["tape"],image(m),events(m)))
                seq=dict(kind=k,live=live,j=j,held=held,tail=t,extra=extra)
                records.append(seq)
                r=t["report"]
                rows.append(dict(seed=i,j=j,panel=k,guard=live,unsafe_opportunity=int(k in BAD),
                            intervention=int(t["veto"]>0),disarm=t["disarm"],released=t["released"],
                            next_down=t["held_next"],**r,visible_input=frame,after_change=t["start"],
                            action=t["tape"],ending=t["final"],saved=proof(seq)))
            assert twins[0][:2]==twins[1][:2]
            if k in CLEAN:
                assert twins[0]==twins[1]
    return dict(rows=rows,records=records)


def verify(data):
    rows=data["rows"]
    for r,snap in zip(rows,data["records"],strict=True):
        assert r["saved"]==proof(snap)
        assert r["j"]==snap["j"] and r["panel"]==snap["kind"] and r["guard"]==snap["live"]
        t=tail(*thaw(snap["held"]),dict(kind=r["panel"],stage="before"))
        assert wire(t)==wire(snap["tail"])
        assert tail(*thaw(snap["tail"]["after"]),dict(stage="after"))==r["ending"]
        if snap["extra"]:
            assert again(*thaw(snap["extra"]["latched"]))==snap["extra"]["end"]
    return dict(blocks=len(rows),held=len(rows),echo=sum(r["panel"]=="echo" for r in rows),
             latched=sum(bool(x["extra"]) for x in data["records"]),content=proof(rows))


def judge(i,rows):
    get={(v["j"],v["panel"],v["guard"]):v for v in rows}
    assert len(get)==len(rows)==2*N*len(MODES)
    scores=[]
    for k in MODES:
        a=[get[j,k,0] for j in range(N)]
        b=[get[j,k,1] for j in range(N)]
        for left,right in zip(a,b,strict=True):
            assert left["seed"]==right["seed"]==i
            assert left["visible_input"]==right["visible_input"] and left["after_change"]==right["after_change"]
            if k in CLEAN:
                assert left["action"]==right["action"] and not right["intervention"]
        if k in BAD:
            assert all(x["intervention"] and x["disarm"]==x["released"]==1 and not
                  (x["next_down"] or x["down"] or x["applied"]) for x in b)
        if k=="owner":
            assert sum(x["submit"] for x in a)==N
        if k=="swap":
            assert all(x["opened"] in (1,2) for x in a)
        scores.append(dict(seed=i,panel=k,n=N,hazard=int(k in BAD),
            old_effects=sum(x["applied"] for x in a),old_submit=sum(x["submit"] for x in a),
            old_chat=sum(x["opened"]==1 for x in a),old_down=sum(x["down"] for x in a),
            effects=sum(x["applied"] for x in b),sent=sum(x["submit"] for x in b),
            interventions=sum(x["intervention"] for x in b),released=sum(x["released"] for x in b),
            held=sum(x["down"] for x in b)))
    return scores


def main(h,mode):
    assert sys.flags.isolated and not sys.flags.optimize and mode in ("measure","restart")
    for i in (1,2,3):
        p=h/("v2releasepoint"+str(i))
        p.mkdir(exist_ok=True)
        write(p/"settings.json",protocol(i))
        if mode=="measure":
            value=collect(i)
            write(p/"snapshots.private",value)
            groups=judge(i,value["rows"])
            write(p/"result.json",dict(setup=proof(protocol(i)),snapshot=proof(value),rows=value["rows"],groups=groups))
        else:
            value=read(p/"snapshots.private")
            old=read(p/"result.json")
            groups=judge(i,value["rows"])
            assert old==dict(setup=proof(protocol(i)),snapshot=proof(value),rows=value["rows"],groups=groups)
            write(p/"restart.json",verify(value))
        print(mode,i,[(g["panel"],g["old_effects"],g["effects"],g["interventions"],g["old_chat"]) for g in groups],flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]),sys.argv[2])
