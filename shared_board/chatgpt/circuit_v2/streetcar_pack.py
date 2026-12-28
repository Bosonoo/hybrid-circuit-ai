"""STREETCAR. Authenticate the exact writer, image currents and recurrent hand before assembly."""
from pathlib import Path
import sys,shutil,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import streetcar_cell as model
import townhall_pack as parent
import cartpath_run as trace
from sparekey_live import (train,reader,confirm,fingerprint,torch,pin,sha,save,read,rows,RULE)
from townhall_pack import ready,contents,identical
from playhouse_desk import paths,scripts as old_scripts
from streetcar_cases import check
from streetcar_cell import COUNT,OPTICS,HAND,WORDS

ROOT="v2streetcar28"
DECK="98f7be1b07b7aa345ccc3a88e480a2d4b5ad61f18c1c3a6fcf1a704122aabf18"


def folder(h,i):
    assert i in (1,2,3)and h.is_dir()and h.resolve()==h
    d=h/ROOT/str(i)
    assert d==d.resolve()and not any((p/".git").exists()for p in (d,*d.parents))
    return d


def guard(h,start):
    assert time.monotonic()-start<3600 and shutil.disk_usage(h).free>17*2**30
    assert sum(f.stat().st_size for f in (h/ROOT).rglob("*")if f.is_file())<3*2**30


def code():
    return dict(loader=sha(Path(model.__file__)),pack=sha(Path(__file__)),cases=sha(Path(__file__).with_name("streetcar_cases.py")),
                source=pin(trace.code()),mobile=pin(parent.code()),hand=pin(old_scripts("linked")))


def earlier(h,i):
    p=paths(h,i,"linked")/"desk.pt"
    rec,=[x for x in rows("runs","playhousedesk")if x["seed"]==i and x["arm"]=="linked"]
    assert p.resolve()==p and sha(p)==rec["package"]
    old=model.verified(p,rec["package"],256*2**20)
    profile=old["profile"]
    assert profile["seed"]==i and profile["source"]==old_scripts("linked")
    assert profile["motor"]==fingerprint(old["hand"])and profile["view"]==fingerprint(old["lens"])
    assert profile["links"]["hand"]==HAND and profile["links"]["light"]==OPTICS
    return rec["package"],old["hand"],old["lens"]


@torch.no_grad()
def create(h,out,i):
    start=time.monotonic()
    guard(h,start)
    src=trace.confirm(h,i)
    baseline=confirm(h,i,"need")
    assert src["model"]["control"]==pin(baseline)
    net,lex,s,cfg=ready(h,out,i,"need","cpu")
    assert fingerprint(net.state_dict())==baseline["model"]["original"]
    vote,info=train.load(h,i,"guide","cpu")
    assert info["cfg"]["source"]["threader"]==fingerprint(net.threader.state_dict())
    net["threader"]=train.Receiver(net.threader,vote)
    assert fingerprint(net.state_dict())==baseline["model"]["model"]
    gate,rep=reader.learn.load(h,i,RULE,"cpu")
    record,=[v for v in rows("runs","sparekeyr")if v["seed"]==i and v["arm"]==RULE]
    assert record["start"]==fingerprint(net.switchplate.state_dict())
    assert record["file"]==rep["mark"]["file"]and record["model"]==fingerprint(gate.state_dict())
    assert record["model"]==src["model"]["reader"]
    net["switchplate"]=gate
    net.writer.goal.method="both"
    assert src["model"]["model"]==fingerprint(net.state_dict())
    assert sum(x.numel()for x in net.parameters())==src["model"]["n"]==WORDS and not any(x.requires_grad for x in net.parameters())
    origin,hand,lens=earlier(h,i)
    assert check(i)==DECK
    header=dict(seed=i,model=src["model"]["model"],motor=HAND,hand=fingerprint(hand),
                lens=fingerprint(lens),source=pin(src),origin=origin,deck=DECK,code=code(),count=COUNT)
    package=dict(format=model.FORMAT,writer=contents(h,i,net,lex,s),lens=lens,hand=hand,identity=header)
    def verify(actor):
        author=actor.author
        identical(net.state_dict(),author.net.state_dict())
        identical(dict(net.named_buffers()),dict(author.net.named_buffers()))
        assert author.lex.legal==list(lex.legal)
        assert author.net.switchplate.kind=="last"and author.net.threader.vote.arm=="guide"
        assert fingerprint(author.net.state_dict())==header["model"]
        assert torch.equal(torch.from_numpy(actor.hand.w),lens)
    verify(model.unpack(package))
    d=folder(h,i)
    d.mkdir(exist_ok=True,parents=True)
    artifact=d/"desk.pt"
    receipt=d/"sealed.json"
    assert artifact.resolve()==artifact and receipt.resolve()==receipt
    if artifact.exists():
        record=read(receipt)
        assert record["profile"]==header and record["sha"]==sha(artifact)
    else:
        assert not receipt.exists()
        with artifact.open("xb")as f:torch.save(package,f)
        record=dict(profile=header,sha=sha(artifact),bytes=artifact.stat().st_size)
        save(receipt,record)
    guard(h,start)
    verify(model.load(artifact,record["sha"]))
    print("STREETCAR",i,"verified",record["sha"],record["bytes"],COUNT,round(time.monotonic()-start,2),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    for j in sys.argv[3:]:create(Path(sys.argv[1]),Path(sys.argv[2]),int(j))
