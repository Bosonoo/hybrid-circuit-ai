"""CUEBOOK. Unaided generation with real issued tokens on a single time line.

The examiner only changes one optional branch. All ordinary branches receive
the same message through subwords and clause-level word contacts.
"""
from pathlib import Path
from time import monotonic
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import seafold_read as r
import seafold_wire as w
import cuebook_gate as g

N=r.N
WIDTH=r.WIDTH


class Sight:
    """Read the same operator message once per turn, before any output.

    Each row is a view of the same synthetic characters as the writer.
    No stored answers. For intervention only, exchange the retrieved currents
    with an opposite-usability twin. Leave the original switch input alone.
    """
    def __init__(self,model,arrays,exchange=False):
        self.x=torch.from_numpy(arrays["test_x"]).float()
        self.r=torch.from_numpy(arrays["test_r"])
        self.model=model
        self.exchange=exchange

    def at(self,ids,donors=None):
        feature,choice=self.model.gather(self.x[ids],self.r[ids])
        if self.exchange and donors is not None:
            _,choice=self.model.gather(self.x[donors],self.r[donors])
        assert feature.shape==(N,262)and choice.shape==(N,4,131)
        return feature,choice

    def first(self,index,t):
        f,d,b=index
        if f=="retained":return self.at(torch.arange(N)+768+24*t+N*b)
        start=w.HOLD.index(f)*384+t*24+N*b
        both=torch.arange(N)+start
        return self.at(both+d*96,both+(d^1)*96)

    def rest(self,i):
        return self.at(torch.full((N,),864+i,dtype=torch.long))


def answer(clock,model,mask,lines,state,read,rand=None):
    prob,state=clock.advance(lines,state)
    start=r.freeze(state)
    feature,choice=read
    tails=model.initial(N)
    first=torch.ones(N,dtype=torch.bool)
    live=first.clone()
    ids=[]
    gates=[]
    blocked=[]
    changes=[]
    for j in range(12 if rand is None else len(rand)):
        if not live.any():break
        z,switch,active=model.currents(prob,feature,choice,first,tails)
        assert torch.isfinite(z).all()
        legal=z.masked_fill(~mask,-torch.inf)
        if rand is None:
            chosen=legal.argmax(-1)
        else:
            cdf=(legal.double()/.8).softmax(-1).cumsum(-1)
            chosen=(cdf<=rand[j,:,None]).long().sum(-1)
        assert mask[chosen].all()
        ids.append(torch.where(live,chosen,-1))
        blocked.append(live&~mask[z.argmax(-1)])
        changes.append(live&(prob.argmax(-1)!=z.argmax(-1)))
        gates.append((10000*switch).round().int()*live.int()[:,None])
        # Only emitted pieces can start or continue the spelling.
        tails=torch.where(live[:,None,None,None],model.commit(chosen,active),tails)
        first.zero_()
        clock.x[:,0].copy_(chosen)
        emitted=clock.one()
        following=emitted[:,WIDTH:]
        state=torch.where(live[:,None].to(following.device),following,state)
        clock.buf.copy_(state)
        prob=emitted[:,:WIDTH].cpu().clone()
        clock.ticks+=1
        live=live & chosen.ne(3)
    trace=dict(gates=torch.stack(gates,1).tolist(),changes=torch.stack(changes,1).sum(1).tolist(),
               source=g.key(feature),evidence=g.key(choice),pending=g.key(tails))
    result=dict(start=start,end=r.freeze(state),ids=torch.stack(ids,1).tolist(),
                bad=torch.stack(blocked,1).sum(1).tolist())
    return result,state,trace


def visit(clock,mask,exam,index,rolls,sight):
    f,d,b=index
    n=b*N
    take=lambda x:x[n:n+N]
    records={}
    traces={}
    def say(tag,lines,state,view,rand=None):
        out,tail,trace=answer(clock,sight.model,mask,lines,state,view,rand)
        traces[tag]=trace
        records[tag]=out
        return tail
    if f=="retained":
        for k,qs in enumerate(exam[f]):say(str(k),take(qs),None,sight.first(index,k))
    else:
        q=exam[f][d]
        _,original=clock.advance(take(q["context"]))
        records["account"]=r.freeze(original)
        for t,name in enumerate(("story","job","tool","effect")):
            tail=say(name,take(q[name]),original,sight.first(index,t),
                     rolls[:,n:n+N] if name=="story" else None)
            if t==0:written=tail
            assert r.freeze(original)==records["account"]
        again=sight.rest(w.HOLD.index(f))
        question=[q["name"]]*N
        say("instant",question,written,again)
        later=say("interruption",[q["aside"]]*N,written,sight.rest(2))
        say("delayed",question,later,again)
        say("reset",[[0]+x for x in question],None,again)
    return records,traces


def keep(p,obj,repeat):
    if repeat:
        assert w.read(p)==obj
        return w.digest(p)
    return w.write(p,obj)


@torch.no_grad()
def run(p,net,device,base,arrays,exam,phase,reference=None):
    assert phase in ("exam","replay")
    started=monotonic()
    model,training=g.load(p,arrays,net,base)
    repeats=phase=="replay"
    clock=r.Clock(net,device)
    mask=torch.tensor(exam["legal"],dtype=torch.bool)
    rolls=torch.tensor(exam["noise"],dtype=torch.float64)
    assert mask.shape==(4096,)and rolls.shape==(192,24)
    assert mask[3]and mask[:8].sum()==1
    proof=dict(start=w.flat(net),fit=w.digest(p/"training.json"),deck=w.stamp(exam),
               code=w.digest(Path(__file__)),clock=clock.proof,width=clock.buf.size(1),
               results={},ticks={},comparisons={})
    ready=monotonic()
    for arm in reversed(g.MODES)if repeats else g.MODES:
        g.select(p,model,training,arm)
        sight=Sight(model,arrays,arm=="exchange")
        start=clock.ticks
        values={}
        order=reversed(r.EXAM)if repeats else r.EXAM
        for number,index in enumerate(order,1):
            name=r.part(index)
            if arm=="off":
                output=r.examine(clock,mask,exam,index,rolls,False)
                trace={}
                if reference is not None:
                    assert output==w.read(reference/name)
            else:
                output,trace=visit(clock,mask,exam,index,rolls,sight)
            file=p/(arm+"_"+name)
            values[name]=keep(file,dict(output=output,trace=trace),repeats)
            if number in (1,9,18):
                print(arm,phase,number,clock.ticks,round(monotonic()-started,3),flush=True)
        proof["results"][arm]=values
        proof["ticks"][arm]=clock.ticks-start
    for index in r.EXAM:
        name=r.part(index)
        q={a:w.read(p/(a+"_"+name))for a in g.MODES}
        count=0
        for a,v in q.items():
            t=v["output"]
            main=q["off"]["output"]
            if "account"in t:assert t["account"]==main["account"]
            for field in (("0","1","2","3")if index[0]=="retained"else ("story","job","tool","effect","reset")):
                assert t[field]["start"]==main[field]["start"]
                count+=1
        for slot,seen in q["learned"]["trace"].items():
            op=q["exchange"]["trace"][slot]
            assert op["source"]==seen["source"]
            if slot in ("story","job","tool","effect"):
                f,d,b=index
                donor=w.read(p/("learned_"+r.part((f,d^1,b))))["trace"][slot]
                assert op["evidence"]==donor["evidence"]
            else:assert op["evidence"]==seen["evidence"]
        if index[0]=="retained":assert q["learned"]==q["exchange"]
        proof["comparisons"][name]=count
    assert proof["start"]==w.flat(net)
    if repeats:assert proof==w.read(p/"exam.json")["proof"]
    w.write(p/(phase+".json"),dict(proof=proof,ready=ready-started,wall=monotonic()-started))
