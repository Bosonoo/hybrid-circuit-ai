"""A single local CPU checkpoint for a verified writer with the early lexical current.

No account, shell, tool selection, internet service, clipboard or desktop adapter.
Only the shipped synthetic demonstration cases can write restart data to disk.
An ordinary interactive conversation is held only in the numerical state.
"""
from pathlib import Path
import sys,hashlib,shutil,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bobbin_train as bo
import patchwork_train as pw
import bobbin_say as api
from bobbin_train import (u,c,torch,nn,wire,sha,save,read,fingerprint)
from brocade_chat import Solo,Alphabet,script,grade,printable,DesktopFree

TAG={a:(bo,"bobbin",a)for a in u.ARMS}
TAG.update({a:(pw,"patchwork",pw.PORT)for a in pw.ARMS})


def destination(home,i,arm):
    assert arm in TAG and i in (1,2,3)
    d=home/"v2mixingstudio"/(arm+str(i))
    assert home.is_dir()and d.resolve()==d and not any((p/".git").exists()for p in (d,*d.parents))
    return d


def source(arm):
    return dict(**TAG[arm][0].code(),**{k:sha(Path(__file__).with_name(k+".py"))for k in
          ("brocade_say","bobbin_say","brocade_chat","commonroom_model","commonroom_chat","mixing_studio")})


def evidence(i,arm):
    return next(r for r in grade.rows("runs",TAG[arm][1])if r["seed"]==i and r["arm"]==arm)


def package(home,out,i,arm):
    train,code,port=TAG[arm]
    d=destination(home,i,arm)
    assert shutil.disk_usage(home).free>18*2**30
    path=d/"companion.pt"
    receipt=d/"companion.json"
    assert path.resolve()==path and receipt.resolve()==receipt
    record=evidence(i,arm)
    net,lex,s,ref=train.ready(home,out,i,arm,"cpu")
    assert record["model"]==fingerprint(net.state_dict())and record["final"]==ref["last"]
    check=train.place(home,i,arm)
    assert record["replay"]==sha(check/"repeat.json")
    assert wire.stamp(read(check/"repeat.json")["proof"])==record["exam"]
    alpha=(home/"v2books/edition1/alphabet.json").read_bytes()
    assert hashlib.sha256(alpha).hexdigest()==wire.ALPHABET
    mask=torch.tensor(lex.legal,dtype=torch.bool)
    meta=dict(seed=i,arm=arm,port=port,study=code,base=wire.PARENTS[i-1],exam=record["exam"],
              weights=record["model"],alphabet=wire.ALPHABET,mask=api.freeze(mask),
              coefficients=train.TOTAL,state=44581,source=source(arm))
    if not path.exists():
        d.mkdir(parents=True,exist_ok=True)
        save(path,dict(profile=meta,parameters=net.state_dict(),mask=mask,alphabet=alpha))
    obj=torch.load(path,map_location="cpu",weights_only=True)
    assert obj["profile"]==meta and fingerprint(obj["parameters"])==meta["weights"]
    info=dict(profile=meta,hash=wire.digest(path),size=path.stat().st_size)
    if receipt.exists():assert info==read(receipt)
    else:save(receipt,info)
    print("Mixing studio",i,arm,info["hash"][:16],info["size"])


class Lane(Solo):
    def __init__(self,writer):
        super().__init__(writer)
        self.current=torch.zeros(1,1,640)
        self.v=torch.zeros(1,640)
        self.layout=self.shapes

    one=api.Pulse.step


class Console(api.Talk):
    def __init__(self,model,alphabet,legal,arm):
        self.net=model
        self.lex=alphabet
        self.allowed=legal
        self.surface=u.m.Surface(model.writer.embedding.weight,alphabet.ids,False)
        self.arm=TAG[arm][2]
        self.clock=Lane(model.writer)

    reply=DesktopFree.reply


def load_model(home,i,arm):
    train,study,port=TAG[arm]
    d=destination(home,i,arm)
    path=d/"companion.pt"
    proof=read(d/"companion.json")
    assert path==path.resolve()and path.stat().st_size==proof["size"]and wire.digest(path)==proof["hash"]
    obj=torch.load(path,map_location="cpu",weights_only=True)
    assert set(obj)=={"profile","parameters","mask","alphabet"}
    meta=obj["profile"]
    assert meta==proof["profile"]and meta["seed"]==i and meta["arm"]==arm
    assert meta["port"]==port and meta["study"]==study and source(arm)==meta["source"]
    assert meta["coefficients"]==train.TOTAL and meta["base"]==wire.PARENTS[i-1]
    assert meta["alphabet"]==hashlib.sha256(obj["alphabet"]).hexdigest()==wire.ALPHABET
    assert meta["mask"]==api.freeze(obj["mask"])
    row=evidence(i,arm)
    assert row["model"]==meta["weights"]and row["exam"]==meta["exam"]
    core=wire.Writer(wire.Longview(wire.Refrain("large",False,1),"fade",False),"open",False)
    book=u.m.Surface(core.embedding.weight,None,False).book
    model=nn.ModuleDict(dict(writer=core,floor=bo.root.prior.Links(book,"residual"),
                             relay=u.Relay(book),inlet=u.Drive()))
    model.load_state_dict(obj["parameters"],strict=True)
    assert meta["weights"]==fingerprint(model.state_dict())
    model.eval().requires_grad_(False)
    return Console(model,Alphabet(obj["alphabet"]),obj["mask"],arm)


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
                mark=fingerprint(state)
                if mode=="exam"and not f.exists():save(f,dict(saved=state,tag=mark))
                packet=torch.load(f,map_location="cpu",weights_only=True)
                assert mark==packet["tag"]==fingerprint(packet["saved"])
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
        assert int(i)in (1,2,3)and arm in TAG
        if verb=="pack":package(home,Path(sys.argv[4]),int(i),arm)
        elif verb=="talk":talk(home,int(i),arm)
        else:demo(home,int(i),arm,verb)
