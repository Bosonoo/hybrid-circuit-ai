"""WORKORDER. Both writers choose their own evidence for every tick."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import workorder_train as fit
from workorder_train import lab,read,save,sha,DECK,torch,fingerprint,ARMS
import workorder_cell as cell
from foundry_cases import TRIALS,pin,deck,validate
from intarsia_read import prompts,voice,LIMIT
import foundry_read as control

ALL=ARMS
RESULT="v2workorderread28"


def code():
    return dict(train=pin(fit.code()),replay=pin(control.code()),reader=sha(Path(__file__)))


def place(h,i,a):
    assert h==h.resolve() and i in (1,2,3)and a in ALL
    p=h/RESULT/(a+str(i))
    assert p==p.resolve()and not any((q/".git").exists()for q in p.parents)
    return p


def author(home,out,i,a):
    net,lex,s,base=fit.ready(home,out,i,a)
    assert a==net.inlet.workorder and base["cfg"]["reader"]==fingerprint(net.switchplate.state_dict())
    net.writer.goal.method="both"
    supply=base["cfg"]["selector"]
    n=sum(p.numel()for p in net.parameters())
    state=fingerprint(net.state_dict())
    assert n==52730115 and not any(p.requires_grad for p in net.parameters())
    assert bool(net.returning.weight.abs().max()>0.)==(a!="initial")
    with lab.routed(net,"slow"):
        t=voice.Talk(net,lex,s,fit.PORT,12)
        value=t.clock
        test=[tuple(x.clone() for x in g)for g in value.init]
        test[-2][0].fill_(.5)
        test[-2][3].fill_(1.)
        test[-2][4].fill_(.5)
        test=tuple(test)
        value.buf.copy_(voice.pack(test))
        value.x.fill_(2)
        expected=voice.voltage(net.writer,value.x,value.current,12,test)
        actual=value.one()
        assert torch.equal(actual,torch.cat((expected[0][:,0],voice.pack(expected[1])),1))
        assert torch.equal(value.v,expected[2][:,0])
    absent=voice.voltage(net.writer,value.x,value.current,12,test)
    assert torch.equal(absent[2],expected[2])==(a=="initial")
    value.buf.copy_(voice.pack(value.init))
    value.x.fill_(1)
    return cell.Talk(t,"both"),dict(n=n,reader=base["cfg"]["reader"],model=state,trained=base["model"],single=base["last"],parent=base["cfg"]["origin"],**supply)


@torch.no_grad()
def run(home,out,i,a,phase):
    assert phase in ("exam","repeat")and validate()==DECK
    begin=time.monotonic()
    target=place(home,i,a)
    target.mkdir(exist_ok=True,parents=True)
    loc=target/(phase+".json")
    if loc.exists():
        d=read(loc)
        assert d["stamp"]==pin(d["proof"])and d["proof"]["code"]==code()
        if phase=="repeat":assert d["proof"]==read(target/"exam.json")["proof"]
        return
    temps=[]
    def watch():
        assert sum(p.stat().st_size for p in target.parent.rglob("*")if p.is_file())<2**30
        temps.append(fit.guard(home,begin))
    watch()
    t,weights=author(home,out,i,a)
    tick=t.clock.ticks
    reverse=phase=="repeat"
    earlier=prompts.record(t,reverse,watch)
    data=control.simulate(t,reverse,watch)
    assert fingerprint(t.net.state_dict())==weights["model"]
    proof=dict(seed=i,arm=a,model=weights,earlier=earlier,data=data,deck=DECK,limit=LIMIT,
               steps=t.clock.ticks-tick,code=code(),engine=str(torch.__version__))
    if reverse:assert proof==read(target/"exam.json")["proof"]
    watch()
    stamp=pin(proof)
    save(loc,dict(proof=proof,stamp=stamp,seconds=time.monotonic()-begin,
                  peak=torch.cuda.max_memory_allocated(),temp=max(temps)))
    print("WORKORDER",i,a,phase,proof["steps"],stamp[:12],round(time.monotonic()-begin,2),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for i in sys.argv[4:]:
        for a in (ALL[::-1]if sys.argv[3]=="repeat"else ALL):
            run(Path(sys.argv[1]),Path(sys.argv[2]),int(i),a,sys.argv[3])
