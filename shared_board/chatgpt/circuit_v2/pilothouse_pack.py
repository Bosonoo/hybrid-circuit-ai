"""Build the first autonomous depth read for the simulated author from verified ancestors."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import talkback_run as trial
from talkback_run import sim,sha,pin,train,rows,fingerprint,save,read,setup
from streetcar_cell import verified,unpack
import pilothouse_cell as c
from pilothouse_cell import torch,EXTRA,TOTAL,ARMS
import pilothouse_cases as cases

ROOT="v2pilothouse29"
DECK="a480b692eebc09c1ff43c946efa59c155d349d3c33876537aa308f6adcb0d1e6"


def folder(h,i):
    assert h.is_dir()and h==h.resolve()and i in (1,2,3)
    d=h/ROOT/str(i)
    assert d==d.resolve()and not any((q/".git").exists()for q in (d,*d.parents))
    d.mkdir(parents=True,exist_ok=True)
    return d


def guard(h,start):
    assert time.monotonic()-start<3600 and shutil.disk_usage(h).free>17*2**30
    assert sum(p.stat().st_size for p in (h/ROOT).rglob("*")if p.is_file())<2**31


def code():
    return dict(earlier=pin(trial.code()),link=sha(Path(c.__file__)),
               cases=sha(Path(cases.__file__)),pack=sha(Path(__file__)))


def proof(h,i):
    p=folder(h,i)
    rec=read(p/"sealed.json")
    assert rec["cfg"]["seed"]==i and rec["cfg"]["code"]==code()
    assert rec["cfg"]["deck"]==cases.seal(i)==DECK
    assert (p/"desk.pt").stat().st_size==rec["size"]
    assert rec["cfg"]["engine"]==str(torch.__version__)
    return rec


def load(h,i,arm):
    rec=proof(h,i)
    cfg=rec["cfg"]
    doc=verified(folder(h,i)/"desk.pt",rec["sha"],256*2**20)
    assert set(doc)=={"cfg","earlier","extra"}and doc["cfg"]==cfg
    assert fingerprint(doc["extra"])==cfg["added"]
    actor=unpack(doc["earlier"])
    assert fingerprint(actor.author.net.state_dict())==cfg["writer"]
    actor=c.connect(actor,doc["extra"],arm)
    assert fingerprint(actor.author.net.floor.state_dict())==cfg["initial"if arm=="parent"else"adjusted"]
    assert fingerprint(actor.author.net.switchplate.state_dict())==cfg["switch"]
    return actor,rec


def identity(actor):
    author=actor.author
    info=[author.net.state_dict(),author.command.state_dict(),author.finish.state_dict()]
    if author.variant!="parent":info.extend([author.engine.charge.state_dict(),author.engine.terms])
    return fingerprint(tuple(info))


@torch.no_grad()
def create(h,out,i):
    start=time.monotonic()
    target=folder(h,i)
    guard(h,start)
    actor,_,nets,src=trial.prepare(h,out,i)
    floor=train.Floor(h,out,i)
    writer=actor.author.net
    assert writer.threader.layer.kind=="rc"
    assert writer.switchplate.kind=="last"
    same=lambda a,b:fingerprint(a.state_dict())==fingerprint(b.state_dict())
    assert same(writer.floor,floor.initial)and same(writer.threader,floor.layer)
    assert torch.equal(writer.floor.spelling,writer.relay.book)
    assert all(torch.equal(getattr(actor.author.surface,k),getattr(floor.surface,k))for k in ("key","book","body"))
    assert c.trim.lock(floor.f)==c.trim.lock(writer.floor)
    assert fingerprint(floor.engine.terms)==fingerprint(c.sections(writer.floor))
    program=dict(write=c.sections(floor.f),charge=floor.engine.charge.state_dict(),
                 quality=floor.head.echo.state_dict(),command=nets["direct"].state_dict())
    assert c.count(program)==EXTRA
    assert fingerprint(program["command"])==src["course"]["direct"]
    parent=verified(sim.folder(h,i)/"desk.pt",src["pack"],256*2**20)
    assert parent["identity"]["model"]==src["model"]
    cfg=dict(seed=i,code=code(),deck=cases.seal(i),parent=src["pack"],prior=src["earlier"],
       base=pin(floor.mark),n=TOTAL,extra=EXTRA,writer=src["model"],observer=src["course"]["direct"],
       initial=fingerprint(writer.floor.state_dict()),adjusted=fingerprint(floor.f.state_dict()),
       switch=fingerprint(writer.switchplate.state_dict()),changed=src["changed"],added=fingerprint(program),
       engine=str(torch.__version__))
    assert cfg["deck"]==DECK
    p=target/"desk.pt";index=target/"sealed.json"
    assert p==p.resolve()and index==index.resolve()
    if not p.exists():
        assert not index.exists()and shutil.disk_usage(h).free>(17*2**30+256*2**20)
        with p.open("xb")as f:torch.save(dict(cfg=cfg,earlier=parent,extra=program),f)
    sig=dict(sha=sha(p),size=p.stat().st_size,cfg=cfg)
    if not index.exists():save(index,sig)
    assert proof(h,i)==sig
    del parent,actor,writer,floor
    for arm in ("parent","joint"):
        test,_=load(h,i,arm)
        assert test.author.variant==arm
        del test
    guard(h,start)
    print("PILOTHOUSE pack",i,TOTAL,sig["sha"],sig["size"],cfg["changed"],round(time.monotonic()-start,2))


if __name__=="__main__":
    setup()
    for v in sys.argv[3:]:create(Path(sys.argv[1]),Path(sys.argv[2]),int(v))
