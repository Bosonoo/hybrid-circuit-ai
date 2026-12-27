"""Build a private TREADLE practice cache with one immutable 52M parent.

Full teacher-forced histories first. Targets are used for scoring and batching only.
"""
from pathlib import Path
import sys,time,math,gc
sys.path.insert(0,str(Path(__file__).resolve().parent))
import treadle_cases as w
import treadle_cell as cell
from treadle_cases import pin
from treadle_cell import b,torch,F,EXTRA
from farthread_fit import ref,sha,read,save,fingerprint
from patchwork_train import ready,old,accel

LEN=7
PINS=("f8a90394f9a707f93b1379f42c9a4364facdf87c2f61a23e0f59acb0b319b26e",
      "51278c6fd1fd117b46a34554ab9ee8f573c4f6b4351774ca6283746dfa974518",
      "3fff368adc80d11e252275c3498c73922aa2bfaba09175dfe97e93024c1bee4f")
TEST="be3aa959c12c672109d7911865c71f2ee29a0251d49755bbf56a9b845eebb29f"


def folder(home,i,arm=""):
    assert i in (1,2,3)and arm in ("",*w.ARMS,"parent")
    d=home/"v2treadle27"/str(i)/arm
    assert d==d.resolve()and home==home.resolve()and home.is_dir()
    assert not any((p/".git").exists()for p in (d,*d.parents))
    return d


def identity(i):
    return dict(seed=i,earlier=ref(i),held=TEST,examples=PINS[i-1],sources={k:sha(Path(__file__).with_name(k+".py"))
        for k in ("treadle_cases","treadle_cell","treadle_cache","patchwork_teach","bobbin_cell","brocade_cell")})


def observe(net,lex,s,batch,device):
    rows=[lex.package(v)for v in batch]
    width=32*math.ceil(max(len(v[0])for v in rows)/32)
    assert len(rows)==8 and width<=288
    def pad(p,k=0):
        return torch.tensor([x[p]+[k]*(width-len(x[p]))for x in rows],device=device)
    x=pad(0)
    owners=[v[0]if v else "Blank."for hist in batch for v in (*hist,*([None]*(5-len(hist))))]
    seen=tuple(v.to(device)for v in s.lines(owners))
    bank=net.floor.initial(len(rows))
    signals=[]
    modes=[]
    for k in range(5):
        bank,(sig,mode),_=b.contact(net.floor,bank,tuple(q[k::5]for q in seen))
        signals.append(sig)
        modes.append(mode)
    sig,mode=torch.stack(signals,1),torch.stack(modes,1)
    drive=net.inlet(sig.flatten(0,1),seen,"focus").view(8,5,640)
    applied,live,begin=b.emit(x,drive)
    raw,_,v=b.voltage(net.writer,x,applied)
    who,tick=torch.where(live)
    ix=begin[who,tick]-1
    last=x[who,tick]
    info=cell.features(net.relay,v[who,tick],last,sig[who,ix],mode[who,ix])
    ordinary,branch=net.relay(v[who,tick],raw[who,tick],last,sig[who,ix],mode[who,ix],True)
    assert torch.equal(branch,info[:,:17])
    assert torch.equal(cell.project(net.relay,branch,raw[who,tick],sig[who,ix]),ordinary)
    g=pad(2,-100)
    assert torch.equal(g.ge(0),live)and torch.equal(ix,pad(3)[who,tick])
    assert torch.isfinite(info).all()
    return info.cpu(),g[live].cpu(),rows


def windows(x,g,batch,rows):
    pos=0
    for row,hist in zip(rows,batch,strict=True):
        present=[a for a,b in zip(row[3],row[2],strict=True)if b>=0]
        for j,(_,_,kind,_,_)in enumerate(hist):
            length=present.count(j)
            assert 1<=length<=128 and g[pos+length-1]==1 and x[pos,-1]==0
            if length>1:
                group={"holder":0,"place":1,w.p.WORD:2}.get(kind,3)
                if group<3:assert length<=LEN
                for t in range(pos,pos+length,LEN):
                    z=min(pos+length,t+LEN)
                    slot=x[t:z]
                    old=torch.zeros(15)if t==pos else x[t-1,:17].softmax(0)[2:]
                    yield group,F.pad(slot,(0,0,0,LEN-len(slot))),old,F.pad(g[t:z],(0,LEN-len(slot)),value=-100)
            pos+=length
    assert pos==len(x)


def get(home,i):
    d=folder(home,i)
    f=d/"course.pt"
    a=read(d/"course.json")
    assert a["identity"]==identity(i)and f.resolve()==f and a["file"]==sha(f)
    course=torch.load(f,map_location="cpu",weights_only=True)
    assert fingerprint(course)==a["payload"]
    return course,a


@torch.no_grad()
def record(home,out,i):
    start=time.monotonic()
    d=folder(home,i)
    d.mkdir(exist_ok=True,parents=True)
    if (d/"course.json").exists():
        get(home,i)
        return
    if (d/"course.pt").exists():raise RuntimeError("incomplete cache file")
    auth=identity(i)
    heat=[old.status(home,start)]
    net,lex,s,receipt=ready(home,out,i,"mixed")
    mark=fingerprint(net.state_dict())
    assert mark==auth["earlier"]["writer"] and pin(list(w.exam(lex,i)))==TEST
    assert not any(p.requires_grad for p in net.parameters())
    with torch.enable_grad():accel.check()
    accel.enable()
    records=[]
    tags=[]
    total=0
    for k in range(w.PRACTICE):
        batch=w.training(i,k,lex)
        tags.append(pin(batch))
        x,g,rows=observe(net,lex,s,batch,"cuda")
        if k==0:
            # A changed last request must have no power to change the first.
            changed=[(*hist[:-1],("Read quietly.","","account",(),()))for hist in batch]
            y,_,alt=observe(net,lex,s,changed,"cuda")
            assert torch.allclose(x[0],y[0],atol=1.e-4,rtol=1.e-4)
        records.extend(windows(x,g,batch,rows))
        total+=sum(len(z[0])for z in rows)
        if k%32==31:heat.append(old.status(home,start))
    assert fingerprint(net.state_dict())==mark and pin(tags)==PINS[i-1]
    ids,seq,oldprob,labels=zip(*records)
    course=dict(groups=torch.tensor(ids),x=torch.stack(seq),previous=torch.stack(oldprob),y=torch.stack(labels))
    assert course["x"].shape==(len(records),LEN,52)
    assert (course["y"][:,0]>=0).all()
    payload=fingerprint(course)
    counts=[ids.count(n)for n in range(4)]
    assert min(counts)>100
    f=d/"course.pt"
    assert not f.exists() and sum(n.nelement()*n.element_size()for n in course.values())<128*2**20
    save(f,course)
    assert fingerprint(torch.load(f,map_location="cpu",weights_only=True))==payload
    heat.append(old.status(home,start))
    assert torch.cuda.max_memory_allocated()<6.5*2**30 and max(heat)<86
    save(d/"course.json",dict(identity=auth,payload=payload,file=sha(f),count=counts,pieces=total,
        seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated(),heat=max(heat),
        engine=str(torch.__version__),first=receipt["last"]))
    print("TREADLE windows",i,counts,total,payload[:15],round(time.monotonic()-start,1),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for i in map(int,sys.argv[3:]):record(Path(sys.argv[1]),Path(sys.argv[2]),i)
