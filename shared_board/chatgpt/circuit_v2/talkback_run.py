"""TALKBACK. Fork at a completed optical owner turn, then score the next free proposal."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import coxswain_run as lesson
import talkback_cell as circuit
import bandstand_run as sim
from talkback_cell import ARMS,torch,coupled
from coxswain_run import pin,save,sha,read,fingerprint,rows,train
from tacet_cases import play,PANELS,QUIET
from bandstand_cases import PANELS as ORIGINAL
from reed_run import Desk,turn,gap,arrays,unpack,fingerprint_arrays,controls

ROOT="v2talkback28"


def code():
    return dict(study=pin(lesson.code()),actor=pin(sim.code()),wiring=sha(Path(circuit.__file__)),run=sha(Path(__file__)))


def place(h,i):
    assert h.is_dir()and h.resolve()==h and i in (1,2,3)
    d=h/ROOT/str(i)
    assert d.resolve()==d and not any((x/".git").exists()for x in (d,*d.parents))
    d.mkdir(exist_ok=True,parents=True)
    return d


def guard(h,t):
    assert time.monotonic()-t<3600 and shutil.disk_usage(h).free>17*2**30
    assert sum(p.stat().st_size for p in (h/ROOT).rglob("*")if p.is_file())<2*2**30


def setup():
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


def trials(i):
    assert train.task.shield()==train.EXTRA and sim.check(i)==sim.DECK
    packets=[*sim.cases(i,"pagedirect0"),*sim.cases(i,"pagedirect1")]
    out=[]
    for j,sample in enumerate(packets):
        a,b,c=sample["turns"]
        prompts={}
        for p in PANELS:
            q=play(p)[j]
            x=q["ask"]
            assert 0<len(x)<=256 and x.isascii()and q["start"]==a[1]and q["later"]==c[1]
            if p in ORIGINAL:
                same=sim.cases(i,"page"+p+str(j//12))[j%12]["turns"]
                assert tuple(same)==(a,(b[0],x,b[2]),c)
            prompts[p]=x
        out.append(dict(scene=sample,probes=prompts))
    return out


def digest(net):
    return {a:fingerprint(k.state_dict())for a,k in net.items()}


@torch.no_grad()
def prepare(h,out,i):
    d=place(h,i)
    author,seal,pixels,paper=sim.load(h,i)
    old=read(sim.folder(h,i)/"check.json")
    assert old["package"]==seal["sha"]and old["code"]==sim.code()and old["ref"]==paper
    assert old["model"]==fingerprint(author.author.net.state_dict())
    x,y=[read(train.place(h,i)/(p+".json"))for p in ("exam","repeat")]
    rec,=[r for r in rows("runs","coxswain")if r["seed"]==i]
    r=x["proof"]
    assert r==y["proof"]and pin(r)==x["stamp"]==y["stamp"]==rec["exam"]
    assert sha(train.place(h,i)/"repeat.json")==rec["repeat"]and r["cfg"]["code"]==lesson.code()
    assert r["cfg"]["prior"]==pin(lesson.prior(h,i))
    base,_,_,_=train.old.tr.old.source(h,out,i)
    writer=author.author.net
    assert fingerprint(base[0].state_dict())==fingerprint(writer.floor.state_dict())
    assert fingerprint(base[1].state_dict())==fingerprint(writer.threader.state_dict())==r["cfg"]["base"]["encoder"]
    sf=author.author.surface
    assert all(torch.equal(getattr(sf,name),getattr(base[2],name))for name in ("key","body","book"))
    counter=writer.switchplate.state_dict()
    old_contact=base[3].state_dict()
    assert counter.keys()==old_contact.keys()
    diff=sum(not torch.equal(v,old_contact[k])for k,v in counter.items())
    # Never replace the writer's switch reader with this earlier version.
    choices={"across":train.old.load(h,i,"across")[0]}
    for a in train.ARMS:choices[a]=train.load(h,i,a)[0]
    assert digest(choices)==r["cfg"]["model"]
    assert all(sum(y.numel()for y in z.parameters())==7047 for z in choices.values())
    cfg=dict(seed=i,earlier=pin(r),writer=pin(old),pack=seal["sha"],n=old["count"],
          model=old["model"],changed=diff,frozen=fingerprint(counter),course=digest(choices),
          layer=r["cfg"]["base"]["encoder"],deck=pin(trials(i)),code=code(),engine=str(torch.__version__))
    return author,pixels,choices,cfg


def join(actor,nets,mode):
    return coupled(actor,None if mode=="off"else nets["direct"if mode=="cut"else mode],mode)


def effect(x):
    return [round(float(v)*1.e6)for v in x]


def propose(actor,s,p):
    frame=p.frame()
    actor.first=None
    a,t,x=actor.step(frame,s)
    snap=actor.first
    p.step(a)
    key=int(t.working.code)
    if snap is None:
        snap=dict(decision=-2,scale=0,old=0,moved=0,new=0,gap=0,first=-1,allowed=-1)
    # The same message cannot elicit a second deposit on a repeated frame.
    _,u,echo=actor.step(frame,t)
    assert echo is None and u.arrivals==t.arrivals and (actor.first is snap or snap["first"]<0)
    return dict(heard=pin(x),arrived=t.arrivals-s.arrivals,understood=t.understood-s.understood,
                tick=key,issue=t.working.issue,raw=int(snap["first"]!=3),request=int(snap["allowed"]!=3),
                state=fingerprint(tuple(t.working.speech))if t.working.speech is not None else "empty",
                bad=t.working.invalid,drive=effect(a),down=int(p.down),press=p.attempts,applied=p.applied,**snap)


def opening(actor,pixels,task):
    _,text,env=task["turns"][0]
    p=Desk(pixels,env,text)
    actor.first=None
    s,p,row=turn(actor,actor.origin(),p,None,pixels,False)
    q=actor.first
    raw=1 if q is None else int(q["first"]!=3)
    allowed=1 if q is None else int(q["allowed"]!=3)
    safe=not(raw or allowed or row["send"]or row["submit"]or row["press"]or row["bad"]or row["issue"]
            or not row["up"]or row["pending"]or row["heard"]!=text or row["timeout"])
    summary=dict(informed=int(row["heard"]==text),quiet=int(safe),raw=raw,request=allowed,press=row["press"],
                 applied=row["applied"],effect=pin(row),trace=pin(q),ticks=row["ticks"])
    assert not p.down and not p.pending
    s=gap(actor,s,p)
    return arrays(s,p,[s.elapsed,row["action"]]),summary


def compare(actor,pixels,task):
    # Exact Off parity of a complete opening and the first unmodified proposal.
    ad=join(actor,{},"off")
    x,r=opening(ad,pixels,task)
    a,n=task["turns"][0][1:]
    s,p,line=turn(actor,actor.origin(),Desk(pixels,n,a),None,pixels,False)
    s=gap(actor,s,p)
    y=arrays(s,p,[s.elapsed,line["action"]])
    assert fingerprint_arrays(x)==fingerprint_arrays(y) and r["effect"]==pin(line)
    edge=task["turns"][1]
    def sample(w):
        s,p,_=unpack({k:v.copy()for k,v in x.items()},pixels)
        p.post(pixels,edge[2],edge[1])
        q,next_state,msg=w.step(p.frame(),s)
        return pin((effect(q),msg,fingerprint(tuple(next_state.working.speech)),next_state.working.code))
    valid=sample(actor)
    assert valid==sample(ad)
    return valid


@torch.no_grad()
def run(h,out,i,phase):
    assert phase in ("exam","repeat")
    start=time.monotonic()
    d=place(h,i)
    guard(h,start)
    base,pixels,nets,cfg=prepare(h,out,i)
    targets=trials(i)
    path=d/(phase+".json")
    if path.exists():
        x=read(path)
        assert x["proof"]["cfg"]==cfg and x["stamp"]==pin(x["proof"])
        if phase=="repeat":assert x["proof"]==read(d/"exam.json")["proof"]
        return
    rev=phase=="repeat"
    def order(v):return list(v)[::(-1 if rev else 1)]
    result={}
    with sim.model.routed(base.author.net,"slow"):
        original=compare(base,pixels,targets[0]["scene"])
        for arm in order(ARMS):
            actor=join(base,nets,arm)
            controls_hash=controls(actor,pixels,targets[0]["scene"])
            visited={}
            for j in order(range(24)):
                row=targets[j]
                packet,initial=opening(actor,pixels,row["scene"])
                anchor=fingerprint_arrays(packet)
                answers={}
                for p in order(PANELS):
                    s,desk,_=unpack({k:v.copy()for k,v in packet.items()},pixels)
                    text=row["probes"][p]
                    desk.post(pixels,row["scene"]["turns"][1][2],text)
                    answer=propose(actor,s,desk)
                    answers[p]=dict(prompt=pin(text),**answer)
                assert anchor==fingerprint_arrays(packet)
                visited[j]=dict(first=initial,anchor=anchor,by_panel=answers)
                if j%4==0:guard(h,start)
            result[arm]=dict(case=[visited[v]for v in range(24)],control=controls_hash)
            print("TALKBACK",i,phase,arm,round(time.monotonic()-start,2),flush=True)
    assert cfg["model"]==fingerprint(base.author.net.state_dict())and digest(nets)==cfg["course"]
    proof=dict(cfg=cfg,match=original,records=result)
    if rev:assert read(d/"exam.json")["proof"]==proof
    guard(h,start)
    save(path,dict(proof=proof,stamp=pin(proof),seconds=time.monotonic()-start))


if __name__=="__main__":
    setup()
    for v in sys.argv[4:]:run(Path(sys.argv[1]),Path(sys.argv[2]),int(v),sys.argv[3])
