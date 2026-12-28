"""BANDSTAND. Authenticate the exact writer, image currents and recurrent hand before assembly."""
from pathlib import Path
import sys,shutil,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import streetcar_cell as model
import townhall_pack as parent
import matinee_run as trace
import streetcar_pack as source
import longkeel_train as study
from sparekey_live import (train,reader,confirm,fingerprint,torch,pin,sha,save,read,rows,RULE)
from townhall_pack import contents,identical
from playhouse_desk import paths,scripts as old_scripts
from bandstand_cases import check
from streetcar_cell import COUNT,OPTICS,HAND,WORDS

ROOT="v2bandstand28"
DECK="1759845917ee0568c2cc56c7617f38efa5ea35b1bff9aa57af3d2e4b7549313e"


def folder(h,i):
    assert i in (1,2,3)and h.is_dir()and h.resolve()==h
    d=h/ROOT/str(i)
    assert d==d.resolve()and not any((p/".git").exists()for p in (d,*d.parents))
    return d


def guard(h,start):
    assert time.monotonic()-start<3600 and shutil.disk_usage(h).free>17*2**30
    assert sum(f.stat().st_size for f in (h/ROOT).rglob("*")if f.is_file())<3*2**30


def code():
    return dict(loader=sha(Path(model.__file__)),pack=sha(Path(__file__)),cases=sha(Path(__file__).with_name("bandstand_cases.py")),
                source=pin(trace.code('longkeel')),base=pin(source.code()),mobile=pin(parent.code()),hand=pin(old_scripts("linked")))


def earlier(h,i):
    root=source.folder(h,i)
    rec=read(root/"sealed.json")
    assert rec["profile"]["code"]==source.code()and rec["profile"]["seed"]==i
    row,=[u for u in rows("models","streetcar")if u["seed"]==i]
    assert rec["sha"]==row["pack"]
    package=model.verified(root/"desk.pt",rec["sha"],256*2**20)
    assert package["identity"]==rec["profile"]
    assert fingerprint(package["lens"])==rec["profile"]["lens"]
    assert fingerprint(package["hand"])==rec["profile"]["hand"]
    return rec["sha"],package["hand"],package["lens"]


@torch.no_grad()
def create(h,out,i):
    start=time.monotonic()
    guard(h,start)
    record,src=trace.confirm(h,"longkeel",i,"twelve")
    trained,=[r for r in rows("fits","longkeel")if r["arm"]=="twelve"and r["seed"]==i]
    assert src["model"]["trained"]==trained["model"]and src["model"]["snapshot"]==trained["final"]
    assert sha(study.place(h,i,"twelve")/"step640.pt")==trained["final"]
    net,lex,s,cfg=study.ready(h,out,i,"twelve","cpu")
    assert cfg["model"]==trained["model"]and cfg["last"]==trained["final"]
    assert net.inlet.workorder=="need"and cfg["cfg"]["reader"]==fingerprint(net.switchplate.state_dict())
    assert net.returning.weight.abs().max()>0.
    vote,info=train.load(h,i,"guide","cpu")
    assert info["cfg"]["source"]["threader"]==fingerprint(net.threader.state_dict())
    net["threader"]=train.Receiver(net.threader,vote)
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
                lens=fingerprint(lens),source=pin(src),exam=record['exam'],snapshot=cfg['last'],origin=origin,deck=DECK,code=code(),count=COUNT)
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
    assert shutil.disk_usage(h).free>17*2**30+256*2**20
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
    print("BANDSTAND",i,"verified",record["sha"],record["bytes"],COUNT,round(time.monotonic()-start,2),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    for j in sys.argv[3:]:create(Path(sys.argv[1]),Path(sys.argv[2]),int(j))
