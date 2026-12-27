"""Roll out the actual OPEN replies. No device access, prompt retrieval or target channel."""
from pathlib import Path
import sys,time,os
sys.path.insert(0,str(Path(__file__).resolve().parent))
import damask_fit as study
import commonroom_run as main
from damask_fit import torch,base,read,save,digest,course,bl,wire,sha,q,w
from commonroom_run import api,c,freeze,replay
from tokenizers import Tokenizer


def source():
    return {**study.code(),**main.code(),"damask_run":sha(Path(__file__))}


def collection(i):
    xs={k:course.exam(i,k)for k in course.PANELS}
    assert q.old.digest(xs)==study.PINS[i-1]
    xs["serial"]=w.paired(i)
    xs["write"]=c.deck(i)
    assert q.old.digest(xs["serial"])==bl.PINS[i-1]
    assert q.old.digest(xs["write"])==main.PINS[i-1]
    return xs


def checkout(net,home,out,i):
    original,ref=bl.load(bl.root(out,"prior"),net.surface,i)
    assert digest(original.state_dict())==ref["net"]
    net.model.mixer=original
    checkpoint=main.check_handoff(net,out,i)
    d=api.directory(out,i)
    a,b=[read(d/(q+".json"))["proof"]for q in ("exam","repeat")]
    assert a==b and a["pin"]["code"]==main.code()and a["pin"]["prior"]==checkpoint
    assert a["pin"]["checkpoint"]==ref
    return checkpoint,wire.stamp(a),ref


@torch.no_grad()
def exam(home,out,i,arm,phase):
    started=time.monotonic()
    heat=[]
    def watch():
        heat.append(replay.status(out,started))
    watch()
    reverse=phase=="repeat"
    d=study.folder(out,i,arm)
    d.mkdir(parents=True,exist_ok=True)
    path=d/f"{phase}.json"
    core,s=base.setup(home,i,"cuda",False)
    floor,ref=study.load(s,out,i,arm)
    tok=Tokenizer.from_file(str(home/"v2books/edition1/alphabet.json"))
    mask=torch.tensor(read(home/f"v2seafoldcourse{i}"/"queries.json")["legal"],dtype=torch.bool)
    net=api.Speaker(core,floor,tok,mask,False)
    a,b,start=checkout(net,home,out,i)
    net.model.mixer=floor
    assert ref["base"]==start["last"] and digest(floor.state_dict())==ref["state"]
    assert sum(v.numel()for v in net.model.parameters())==52476650
    visits=collection(i)
    pin=dict(seed=i,arm=arm,full=study.PINS[i-1],parent=wire.PARENTS[i-1],
             old=a,story=b,fit=ref,mask=freeze(mask),clock=net.clock.proof,
             version=str(torch.__version__),code=source())
    if path.exists():
        assert read(path)["proof"]["pin"]==pin
        return
    tick0=net.clock.ticks
    results={}
    for kind in replay.order(tuple(visits),reverse):
        checks={}
        data=visits[kind]
        for j in replay.order(range(len(data)//12),reverse):
            watch()
            joint=tuple(zip(*(v[0]for v in data[12*j:12*j+12])))
            state=None
            outputs=[]
            for k,lines in enumerate(joint):
                if k==3 and kind=="novel"and j==0:
                    filename=d/"ongoing.pt"
                    state,tag=replay.save_or_check(filename,state,reverse)
                    held=dict(tag=tag,file=sha(filename))
                limit=c.LIMIT[k]if kind=="write"else replay.CAP
                message,state=net.say(lines,state,limit=limit)
                outputs.append(message)
                if limit>12:watch()
            checks[str(j)]=dict(steps=outputs,last=replay.signature(state))
        results[kind]=checks
        print("DAMASK",i,arm,phase,kind,net.clock.ticks-tick0,flush=True)
    old=replay.old_visits(net,home,i,"normal",reverse,watch)
    assert wire.flat(core)==pin["parent"] and digest(net.model.mixer.state_dict())==ref["state"]
    proof=dict(pin=pin,ordinary=old,panels=results,resume=held,ticks=net.clock.ticks-tick0)
    if reverse:assert read(d/"exam.json")["proof"]==proof
    watch()
    save(path,dict(proof=proof,temperature=max(heat),peak=torch.cuda.max_memory_allocated(),
                seconds=time.monotonic()-started))
    print("DAMASK verified",i,arm,phase,wire.stamp(proof)[:16],round(time.monotonic()-started,2),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    home,out=map(Path,sys.argv[1:3])
    assert os.environ["CIRCUIT_V2_HOME"]==str(out)
    phase=sys.argv[3]
    assert phase in ("exam","repeat")
    for k in sys.argv[4:]:
        i,a=k.split("/")
        exam(home,out,int(i),a,phase)
