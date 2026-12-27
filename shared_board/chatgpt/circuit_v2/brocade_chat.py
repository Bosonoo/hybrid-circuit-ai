"""One numerical CPU model in a local research console. No transcript or device adapter."""
from pathlib import Path
import sys,hashlib,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
from tokenizers import Tokenizer
import brocade_train as train
from brocade_train import u,c,torch,nn,wire,sha,save,read
import brocade_say as api
import brocade_counts as grade
from commonroom_model import Solo
from commonroom_chat import printable

N=1
ARMS=("coupled","detached")


def destination(home,i,arm):
    d=home/"v2brocadestudio"/(arm+str(i))
    assert i in (1,2,3)and arm in ARMS and d.resolve()==d
    assert home.is_dir()and not any((p/".git").exists()for p in (d,*d.parents))
    return d


def source():
    return dict(**train.code(),**{k:sha(Path(__file__).with_name(k+".py"))for k in
          ("brocade_say","brocade_chat","commonroom_model","commonroom_chat")})


def pack(home,out,i,arm):
    d=destination(home,i,arm)
    assert shutil.disk_usage(home).free>18*2**30
    path=d/"companion.pt"
    receipt=d/"companion.json"
    net,lex,s,ref=train.ready(home,out,i,arm,"cpu")
    record,=[r for r in grade.rows("runs","brocade")if r["seed"]==i and r["arm"]==arm]
    assert record["model"]==train.fingerprint(net.state_dict())and record["final"]==ref["last"]
    alpha=(home/"v2books/edition1/alphabet.json").read_bytes()
    assert hashlib.sha256(alpha).hexdigest()==wire.ALPHABET
    mask=torch.tensor(lex.legal,dtype=torch.bool)
    meta=dict(seed=i,arm=arm,base=wire.PARENTS[i-1],exam=record["exam"],weights=record["model"],
        alphabet=wire.ALPHABET,mask=api.freeze(mask),coefficients=train.TOTAL,state=44581,source=source())
    if not path.exists():
        d.mkdir(parents=True,exist_ok=True)
        save(path,dict(profile=meta,parameters=net.state_dict(),mask=mask,alphabet=alpha))
    obj=torch.load(path,map_location="cpu",weights_only=True)
    assert obj["profile"]==meta and train.fingerprint(obj["parameters"])==meta["weights"]
    info=dict(profile=meta,hash=wire.digest(path),size=path.stat().st_size)
    if receipt.exists():assert info==read(receipt)
    else:save(receipt,info)
    print("BROCADE studio",i,arm,info["hash"][:16],info["size"])


class Lane(Solo):
    def one(self):
        start=0
        rows=[]
        for block in self.shapes:
            group=[]
            for n in block:
                group.append(self.buf[:,start:start+n])
                start+=n
            rows.append(tuple(group))
        assert start==28197
        raw,tail,v=u.voltage(self.net,self.x,tuple(rows))
        self.v=v[:,0]
        return torch.cat((raw[:,0],api.pack(tail)),dim=1)


class Alphabet:
    def __init__(self,packet):
        self.t=Tokenizer.from_str(packet.decode("utf-8"))

    def ids(self,text):
        if not text.strip()or len(text)>550:raise ValueError("Use one short message.")
        pieces=[v+8 for v in self.t.encode(text).ids]
        if len(pieces)>224 or self.decode(pieces)!=text:raise ValueError("Outside the practised alphabet or length.")
        return pieces

    def decode(self,seq):
        return self.t.decode([v-8 for v in seq if v>=8])


class DesktopFree(api.Talk):
    def __init__(self,model,alphabet,legal,arm):
        self.net=model
        self.lex=alphabet
        self.allowed=legal
        self.surface=u.m.Surface(model.writer.embedding.weight,alphabet.ids,False)
        self.arm=arm
        self.clock=Lane(model.writer)

    def reply(self,text,old):
        # Reject lines outside the visible view before touching the numerical state.
        self.surface.parse(text)
        z,nxt=self.say([text],old,limit=128)
        ids=z["tape"]["ids"][0]
        y=self.lex.decode(ids)
        return y,nxt,dict(ended=3 in ids,attempts=z["tape"]["bad"][0],stamp=c.pin(z),
                          state=train.fingerprint(nxt),pieces=len(ids),length=len(grade.check.pattern.findall(y)))


def load_model(home,i,arm):
    d=destination(home,i,arm)
    path=d/"companion.pt"
    proof=read(d/"companion.json")
    assert path==path.resolve()and path.stat().st_size==proof["size"]and wire.digest(path)==proof["hash"]
    obj=torch.load(path,map_location="cpu",weights_only=True)
    assert set(obj)=={"profile","parameters","mask","alphabet"}
    meta=obj["profile"]
    assert meta==proof["profile"]and meta["seed"]==i and meta["arm"]==arm and source()==meta["source"]
    assert meta["coefficients"]==train.TOTAL and meta["base"]==wire.PARENTS[i-1]
    assert meta["alphabet"]==hashlib.sha256(obj["alphabet"]).hexdigest()==wire.ALPHABET
    assert meta["mask"]==api.freeze(obj["mask"])
    core=wire.Writer(wire.Longview(wire.Refrain("large",False,1),"fade",False),"open",False)
    book=u.m.Surface(core.embedding.weight,None,False).book
    model=nn.ModuleDict(dict(writer=core,floor=train.prior.Links(book,"residual"),relay=u.Relay(book)))
    model.load_state_dict(obj["parameters"],strict=True)
    assert meta["weights"]==train.fingerprint(model.state_dict())
    model.eval().requires_grad_(False)
    return DesktopFree(model,Alphabet(obj["alphabet"]),obj["mask"],arm)


def script(i,which):
    histories=[]
    for kind in ("familiar","values","wording","goal","updates"):
        group=c.exam(i,kind)
        j=({"familiar":0,"values":15,"wording":23,"goal":0,"updates":49}[kind]+which)%len(group)
        intro,ask,_,follow,_=group[j]
        histories.append((kind,[*intro,ask["holder"],ask["place"],ask["note"],ask["story"],follow,ask["stop"]]))
    return histories


def demo(home,i,arm,mode):
    # Only these synthetic examples are ever persisted. These are study rows
    # selected before fitting. New serial use, no independent accuracy claim.
    d=destination(home,i,arm)
    assert mode in ("exam","repeat","demo")
    trial=load_model(home,i,arm)
    evidence=[]
    periods=[]
    for name,turns in script(i,0):
        if mode=="demo"and name!="familiar":continue
        state=None
        for k,text in enumerate(turns):
            if k==3 and mode!="demo":
                f=d/("pending_"+name+".pt")
                mark=train.fingerprint(state)
                if mode=="exam"and not f.exists():save(f,dict(saved=state,tag=mark))
                packet=torch.load(f,map_location="cpu",weights_only=True)
                assert mark==packet["tag"]==train.fingerprint(packet["saved"])
                if mode=="repeat":state=packet["saved"]
            tick=time.monotonic()
            y,state,trace=trial.reply(text,state)
            periods.append(time.monotonic()-tick)
            evidence.append(dict(kind=name,j=k,**trace))
            if mode=="demo":
                print("Request  ",text)
                print("Circuit  ",printable(y)or "(silent)",flush=True)
        if mode!="demo":print("Studio",i,arm,mode,name,trial.clock.ticks,flush=True)
    if mode!="demo":
        item=dict(run=read(d/"companion.json")["hash"],script=c.pin(script(i,0)),
                  ticks=trial.clock.ticks,signatures=evidence)
        if mode=="repeat":assert read(d/"exam.json")["evidence"]==item
        path=d/(mode+".json")
        if not path.exists():save(path,dict(evidence=item,durations=periods))
        assert read(path)["evidence"]==item
        print("Verified",i,arm,mode,c.pin(item)[:16],len(periods),round(sum(periods),2),flush=True)


def talk(home,i,arm):
    model=load_model(home,i,arm)
    print("Local research model. Short English messages only. No tools or chat log.")
    print("For example, give two people a different object and destination. Ask about one of them.")
    print("Type /clear for a new visit or /quit to leave.")
    state=None
    while True:
        try:line=input("You     > ").strip()
        except (EOFError,KeyboardInterrupt):break
        if line=="/quit":break
        if not line:continue
        if line=="/clear":
            state=None
            print("New visit.")
            continue
        try:y,state,trace=model.reply(line,state)
        except ValueError:
            print("Use up to 52 English words and ordinary punctuation.")
            continue
        print("Circuit > "+(printable(y)or "(silent)"))
        if not trace["ended"]:print("[Reached the 128-piece limit.]")
        if trace["attempts"]:print("[Reserved symbols suppressed.]")
    print("Session closed.")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.no_grad():
        home=Path(sys.argv[1])
        verb=sys.argv[2]
        i,arm=sys.argv[3].split("/")
        assert int(i)in (1,2,3)and arm in ARMS
        if verb=="pack":pack(home,Path(sys.argv[4]),int(i),arm)
        elif verb=="talk":talk(home,int(i),arm)
        else:demo(home,int(i),arm,verb)
