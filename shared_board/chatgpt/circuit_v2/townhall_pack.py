"""TOWNHALL. Seal the verified direct language reference in a single model file locally."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import townhall_cell as model
import ballotbox_live as source
from ballotbox_live import train,confirm,parent,sha,pin,read,save,torch,rows,fingerprint
from workorder_train import ready
from brocade_verify import ALPHABET

ROOT="v2townhall28"


def folder(h,i):
    d=h/ROOT/str(i)
    assert h.is_dir()and d.resolve()==d and i in (1,2,3)
    assert not any((p/".git").exists()for p in (d,*d.parents))
    return d


def guard(h,t):
    assert shutil.disk_usage(h).free>17*2**30 and time.monotonic()-t<3600
    assert sum(f.stat().st_size for f in (h/ROOT).rglob("*")if f.is_file())<2*2**30


def code():
    return dict(pack=sha(Path(__file__)),reader=sha(Path(model.__file__)),source=pin(source.code()))


def original(h,i):
    row,=[v for v in rows("runs","ballotboxlive")if v["seed"]==i and v["arm"]=="need"]
    d=source.place(h,i,"need")
    x,y=(read(d/(s+".json"))for s in ("exam","repeat"))
    assert sha(d/"repeat.json")==row["repeat"]
    assert x["proof"]==y["proof"]and pin(x["proof"])==row["exam"]==x["stamp"]==y["stamp"]
    assert x["proof"]["model"]["model"]==row["model"]and x["proof"]["code"]==source.code()
    return row,x["proof"]


def contents(h,i,net,lex,s):
    text=(h/"v2books"/"edition1"/"alphabet.json").read_bytes()
    assert model.digest(text)==ALPHABET
    # No live state, lesson buffer, outcome labels or optimiser.
    return dict(format=model.FORMAT,seed=i,alphabet=text.decode("utf8"),legal=list(lex.legal),
           parameters=dict(net.state_dict()),fixed=model.extras(net),
           surface=dict(key=s.key,body=s.body,book=s.book))


def identical(a,b):
    assert a.keys()==b.keys()
    for k in a:
        assert b[k].dtype==a[k].dtype and torch.equal(a[k],b[k]),k


@torch.no_grad()
def create(h,out,i):
    start=time.monotonic()
    guard(h,start)
    row,_=original(h,i)
    assert pin(confirm(h,i,"need"))==row["control"]
    net,lex,s,cfg=ready(h,out,i,"need","cpu")
    assert fingerprint(net.state_dict())==row["original"]
    voter,extra=train.load(h,i,"focus","cpu")
    assert fingerprint(net.threader.state_dict())==extra["cfg"]["source"]["threader"]
    net["threader"]=train.Receiver(net.threader,voter)
    net.writer.goal.method="both"
    assert fingerprint(net.threader.state_dict())==row["command"]
    assert fingerprint(net.state_dict())==row["model"]
    assert sum(v.numel()for v in net.parameters())==model.COUNT==row["n"]
    assert not any(v.requires_grad for v in net.parameters())
    assert all(torch.isfinite(v).all()for v in net.state_dict().values())
    d=folder(h,i);d.mkdir(parents=True,exist_ok=True)
    artifact=d/"writer.pt"
    receipt=d/"sealed.json"
    definition=dict(seed=i,code=code(),source=pin(row),model=row["model"],params=model.COUNT,alphabet=ALPHABET)
    data=contents(h,i,net,lex,s)
    new,_,_=model.unpack(data)
    identical(net.state_dict(),new.state_dict())
    identical(dict(net.named_buffers()),dict(new.named_buffers()))
    assert fingerprint(new.state_dict())==row["model"]
    del new
    if artifact.exists():
        assert receipt.exists()and receipt.resolve()==receipt and artifact.resolve()==artifact
        ref=read(receipt)
        assert ref["cfg"]==definition and ref["sha"]==sha(artifact)
    else:
        assert not receipt.exists()and artifact.resolve()==artifact
        with artifact.open("xb")as f:torch.save(data,f)
        ref=dict(cfg=definition,sha=sha(artifact),bytes=artifact.stat().st_size)
        save(receipt,ref)
    guard(h,start)
    again,words,z=model.load(artifact,ref["sha"])
    identical(net.state_dict(),again.state_dict())
    identical(dict(net.named_buffers()),dict(again.named_buffers()))
    assert words.legal==list(lex.legal)
    assert fingerprint(again.state_dict())==row["model"]
    assert tuple(z.lines(["One."])[0].shape)==(1,1,39)
    print("TOWNHALL",i,ref["bytes"],ref["sha"][:16],round(time.monotonic()-start,2),flush=True)


if __name__=="__main__":
    train.fit.setup()
    for k in sys.argv[3:]:create(Path(sys.argv[1]),Path(sys.argv[2]),int(k))
