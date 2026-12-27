"""COMMONROOM. A local OPEN + BROADLOOM checkpoint. No device or network operations."""
from pathlib import Path
import sys,os,time,hashlib,shutil
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
sys.path.insert(0,str(Path(__file__).resolve().parent))
import broadloom as teacher
from broadloom import base,wire,torch,read,save,digest,layer,replay,m
from tokenizers import Tokenizer
from torch import nn
from seafold_read import Clock,pack,freeze


def source():
    return {**teacher.source(),"commonroom_model":wire.digest(Path(__file__))}


def directory(out,i):
    assert i in (1,2,3) and out==out.resolve() and out.is_dir()
    assert not any((q/".git").exists()for q in (out,*out.parents))
    d=out/f"v2commonroom{i}"
    assert d.resolve()==d
    return d


def check(d,at):
    if time.monotonic()-at>14400 or shutil.disk_usage(d).free<=17*2**30:
        raise RuntimeError("Time or free-space limit")


def create(home,out,i):
    """Freeze a CPU-loadable numerical checkpoint. No conversation or optimizer."""
    at=time.monotonic()
    d=directory(out,i)
    check(out,at)
    d.mkdir(exist_ok=True)
    path=d/"companion.pt"
    root=teacher.root(out,"prior")
    brain,s=base.setup(home,i)
    mixer,ref=teacher.load(root,s,i)
    alphabet=(home/"v2books/edition1/alphabet.json").read_bytes()
    assert hashlib.sha256(alphabet).hexdigest()==wire.ALPHABET
    legal=torch.tensor(read(home/f"v2seafoldcourse{i}"/"queries.json")["legal"],dtype=torch.bool)
    model=nn.ModuleDict(dict(core=brain,mixer=mixer))
    assert wire.flat(brain)==wire.PARENTS[i-1]and digest(mixer.state_dict())==ref["net"]
    pin=dict(seed=i,parent=wire.PARENTS[i-1],mixer=ref["net"],alphabet=wire.ALPHABET,
             train=ref["last"],frozen=wire.AMOUNT,active=ref["config"]["active"],
             controls=freeze(legal),code=source(),state=44581)
    assert sum(p.numel()for p in model.parameters())==52476650==pin["frozen"]+pin["active"]
    stamp=d/"companion.json"
    if path.exists():
        assert stamp.is_file()and read(stamp)["metadata"]==pin
        assert wire.digest(path)==read(stamp)["checksum"]
        return
    check(out,at)
    save(path,dict(parameters=model.state_dict(),meta=pin,alphabet=alphabet,legal=legal))
    checksum=wire.digest(path)
    check(out,at)
    save(stamp,dict(metadata=pin,checksum=checksum,size=path.stat().st_size))
    print("COMMONROOM",i,checksum[:16],path.stat().st_size,flush=True)


class Solo:
    """Batch one, using the original electrical model on CPU, one token per tick."""
    def __init__(self,net):
        self.net=net
        self.blank=net.initial(1)
        self.shapes=tuple(tuple(t.shape[1]for t in v)for v in self.blank)
        self.buf=pack(self.blank)
        self.x=torch.zeros((1,1),dtype=torch.long)
        self.ticks=0
        assert self.buf.shape==(1,28197)

    def one(self):
        at=0
        chunks=[]
        for row in self.shapes:
            items=[]
            for w in row:
                items.append(self.buf[:,at:at+w])
                at+=w
            chunks.append(tuple(items))
        assert at==28197
        logits,state=self.net(self.x,tuple(chunks))
        return torch.cat((logits[:,0],pack(state)),dim=1)

    def advance(self,inputs,state):
        assert len(inputs)==1 and inputs[0]
        self.buf.copy_(state if state is not None else pack(self.blank))
        for item in inputs[0]:
            self.x.fill_(item)
            step=self.one()
            self.buf.copy_(step[:,4096:])
            self.ticks+=1
        return step[:,:4096],self.buf.clone()


class Speaker:
    """Every reply uses the same original cascade, contacts, input sensor and state."""
    def __init__(self,brain,floor,alphabet,legal,solo):
        self.n=1 if solo else 12
        self.model=nn.ModuleDict(dict(core=brain,mixer=floor)).eval().requires_grad_(False)
        self.alphabet=alphabet
        self.legal=legal
        assert legal.shape==(4096,) and legal[3] and not legal[:3].any() and not legal[4:8].any()
        self.surface=m.Surface(brain.embedding.weight,self.encode,False)
        self.clock=Solo(brain) if solo else Clock(brain,"cuda")

    def encode(self,line):
        out=self.alphabet.encode(line).ids
        if self.alphabet.decode(out)!=line:
            raise ValueError("Input is outside the original alphabet.")
        return [k+8 for k in out]

    def text(self,record,i=0):
        seq=record["tape"]["ids"][i]
        return self.alphabet.decode([k-8 for k in seq if k>=8])

    @torch.no_grad()
    def say(self,lines,previous=None,variant="normal",limit=12):
        assert len(lines)==self.n and variant in ("normal","writer","single")and 1<=limit<=384
        floor=self.model.mixer
        if previous is None:
            oldbody=None
            memory=floor.initial(self.n)
        else:oldbody,memory=previous
        clock=self.clock
        ids=self.surface.ids
        xs=[([0]if previous is None else [])+[1,*ids(sentence),3,2]for sentence in lines]
        signals=self.surface.lines(lines)
        raw,state=clock.advance(xs,oldbody)
        start=freeze(state)
        after,mode,trace,query=floor(memory,signals,variant)
        assert torch.isfinite(trace).all()and torch.isfinite(mode).all()and after.abs().max()<=1.
        vals=[]
        bad=torch.zeros(self.n,dtype=torch.long)
        live=torch.ones(self.n,dtype=torch.bool)
        ties=torch.zeros_like(live)
        attempted=[]
        allowed=self.legal
        for k in range(limit):
            z=floor.propose(raw,mode,trace,k,variant)
            assert torch.isfinite(z).all()
            unm=z.argmax(1)
            bad+=live&~allowed[unm]
            scored=z.masked_fill(~allowed,-torch.inf)
            candidates=scored.topk(2,1).values
            ties|=live&(candidates[:,0]-candidates[:,1]<=1.e-6)
            tok=scored.argmax(1)
            assert allowed[tok].all()
            vals.append(torch.where(live,tok,-1))
            attempted.append(torch.where(live,unm,-1))
            clock.x[:,0].copy_(tok)
            output=clock.one()
            state=torch.where(live[:,None].to(output.device),output[:,4096:],state)
            clock.buf.copy_(state)
            raw=output[:,:4096].cpu().clone()
            clock.ticks+=1
            live&=tok!=3
            if not live.any():break
        assert torch.isfinite(state).all()
        response=dict(start=start,end=freeze(state),ids=torch.stack(vals,1).tolist(),bad=bad.tolist())
        result=dict(tape=response,raw=torch.stack(attempted,1).tolist(),ties=ties.tolist(),
                    mode=mode[:,:3].argmax(-1).tolist(),
                    second=(mode[:,3]>=0.).tolist(),level=mode[:,3].sigmoid().tolist(),
                    address=freeze(query),proposal=freeze(trace),bank=freeze(after))
        return result,(state,after)


def load_private(d,i):
    """Read local files built with create(). Only allow verified model fields."""
    p=d/"companion.pt"
    v=read(d/"companion.json")
    if p.resolve()!=p or p.stat().st_size!=v["size"] or wire.digest(p)!=v["checksum"]:
        raise RuntimeError("Private checkpoint did not match its receipt.")
    doc=torch.load(p,map_location="cpu",weights_only=True)
    metadata=doc["meta"]
    assert metadata==v["metadata"]and metadata["seed"]==i and metadata["code"]==source()
    assert set(doc)=={"parameters","meta","alphabet","legal"}
    assert hashlib.sha256(doc["alphabet"]).hexdigest()==metadata["alphabet"]==wire.ALPHABET
    assert freeze(doc["legal"])==metadata["controls"]
    torch.manual_seed(wire.SEED+i)
    core=wire.Writer(wire.Longview(wire.Refrain("large",False,1),"fade",False),"open",False)
    tok=Tokenizer.from_str(doc["alphabet"].decode("utf-8"))
    sensor=m.Surface(core.embedding.weight,None,False)
    net=nn.ModuleDict(dict(core=core,mixer=layer.Linked("prior",sensor.book)))
    net.load_state_dict(doc["parameters"],strict=True)
    assert wire.flat(net.core)==wire.PARENTS[i-1]==metadata["parent"]
    assert digest(net.mixer.state_dict())==metadata["mixer"]
    return Speaker(net.core,net.mixer,tok,doc["legal"],True)


def load_fit(home,out,i,solo=False):
    core,s=base.setup(home,i,"cpu"if solo else"cuda",False)
    mixer,ref=teacher.load(teacher.root(out,"prior"),s,i)
    tok=Tokenizer.from_file(str(home/"v2books/edition1/alphabet.json"))
    legal=torch.tensor(read(home/f"v2seafoldcourse{i}"/"queries.json")["legal"],dtype=torch.bool)
    return Speaker(core,mixer,tok,legal,solo),ref


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    home,out=map(Path,sys.argv[1:3])
    start=int(sys.argv[3])
    create(home,out,start)
    checkpoint=load_private(directory(out,start),start)
    print("Verified folded checkpoint",start)
