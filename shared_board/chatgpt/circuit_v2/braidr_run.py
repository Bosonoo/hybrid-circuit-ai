"""BRAIDR. One extra live scalar in the same electrical writer."""
from pathlib import Path
import sys
from time import monotonic
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import braid_run as original
from braid_run import c,w,fit,data,tokenizer,cards,readback,Clock,freeze,draw,swap,save,record,panels
import inrush_run as tested


class Calibrated(c.Author):
    def initial(self,n):
        head,*rest=super().initial(n)
        return (head+(head[1].new_zeros(n,1),),*rest)

    def intake(self,state,observed):
        old=state[:,:c.FIELD].reshape(-1,c.V+1,c.V)
        offset=c.FIELD+c.RANK
        prior=state[:,c.FIELD:offset]
        mass=state[:,offset]
        assert mass.min()>=0 and mass.max()<=1.000001
        x,_,f=c.post.encode(observed,self.lex)
        fresh=self.port.net.hear(x)
        g,_=self.port.permission(f,None)
        new,view,charge=tested.weights(old,fresh,g,mass,"normal")
        d=c.channels(self.port.net,c.propagate(self.port.net,view))
        echo,_=self.layer.read(d)
        revised=self.layer.next(echo,prior)
        return torch.cat((new.flatten(1),revised,charge[:,None],state[:,offset+1:]),1),g


def load(h,i,a):
    ref,book,extra,proof=original.load(h,i,a)
    model=Calibrated(ref.writer,ref.port,ref.layer,list(ref.lex)).eval()
    assert w.flat(model)==proof["net"]and model.lex==ref.lex
    proof["scripts"].update({k:w.digest(Path(__file__).with_name(k+".py"))
                               for k in ("braidr_run","inrush_run")})
    path=tested.home(h,i)
    receipt=w.read(path/"exam.json")["proof"]
    assert receipt==w.read(path/"replay.json")["proof"]
    assert receipt["source"]==proof["scripts"]["inrush_run"]
    proof["calibration"]=w.digest(path/"replay.json")
    old=ref.initial(12)
    assert torch.equal(old[0][1],model.initial(12)[0][1])
    return model,book,extra,proof


def root(h,i,a):return h/f"v2braidr{i}"/a


def prepare(clock,tok,rows,past=None):
    # The same string in two representations. Nothing from a later message.
    first=past is None
    assert len(rows)==12
    assert all(z[-2:]==[3,2]and z[:1+int(first)]==([0,1]if first else[1])for z in rows)
    messages=[readback(tok,s[1+int(first):-2])for s in rows]
    _,advanced=clock.advance([s[:-1] for s in rows],past)
    updated,g=clock.net.intake(advanced,messages)
    assert torch.equal(advanced[:,c.FIELD+c.RANK+1:],updated[:,c.FIELD+c.RANK+1:])
    return updated,dict(mass=updated[:,c.FIELD+c.RANK].tolist(),post=w.stamp(rows),acquired=freeze(updated),permission=g.tolist(),
            field=freeze(updated[:,:c.FIELD]),drive=freeze(updated[:,c.FIELD:c.FIELD+c.RANK]))


@torch.no_grad()
def run(h,i,a,phase):
    data.check(h)
    assert phase in ("check","exam","replay")
    start=monotonic()
    net,book,extra,proof=load(h,i,a)
    tok=tokenizer(h)
    deck=cards(tok,book,extra)
    mask=torch.tensor(book["legal"],dtype=torch.bool)
    draws=torch.tensor(book["noise"],dtype=torch.float64)
    assert draws.shape==(192,24)
    clock=Clock(net,"cpu")
    proof.update(deck=w.stamp(deck),width=clock.buf.size(1),clock=clock.proof,panels={})
    out=root(h,i,a)
    out.mkdir(exist_ok=True,parents=True)
    if phase=="check":
        first=[next(panels.generate(i))[0][0][0]]*12
        rows=[[0,1,*[z+8 for z in tok.encode(k).ids],3,2]for k in first]
        state,initial=prepare(clock,tok,rows)
        q,r=draw(clock,mask,state)
        b,e=draw(clock,mask,swap(state,state))
        assert q==b and torch.equal(r,e)
        print("BRAIDR",i,a,phase,proof["total"],proof["width"],proof["deck"],flush=True)
        return
    reverse=phase=="replay"
    def ordered(seq):return list(reversed(seq))if reverse else seq
    def note(name,rec):
        proof["panels"][name]=record(out/(name+".json"),rec)
        print("BRAIDR",i,a,phase,name,clock.ticks,round(monotonic()-start,2),flush=True)
    begin=monotonic()
    for f in ordered(("return","common","far","retained")):
        data.free(h)
        if f=="retained":
            for b in ordered(range(2)):
                name=f+"_"+str(b)
                rec={}
                for j in ordered(range(4)):
                    x,info=prepare(clock,tok,deck[name][j])
                    rec[str(j)],_=draw(clock,mask,x)
                    rec["post"+str(j)]=info
                note(name,rec)
            continue
        frames={}
        for d in ordered(range(4)):
            seq=deck[f+"_"+str(d)]
            rec={}
            prior=None
            if f=="return":
                for k,part in enumerate(("job","hello")):
                    x,rec[part+"_post"]=prepare(clock,tok,seq[k],prior)
                    rec[part],prior=draw(clock,mask,x)
            x,rec["story_post"]=prepare(clock,tok,seq[-2],prior)
            if f=="return"and a in tested.ARMS:
                file=tested.home(h,i)/"exam.json"
                key=w.read(file)["proof"]["forecast"]["arms"][a]["queries"]["return_"+str(d)]
                assert rec["story_post"]["drive"]==key["history"]["clean"]["normal"]["trace"]
            frames[d]=(rec,x,seq[-1])
        n=12*int(f=="far")
        noise=draws[:,n:n+12]
        for d in ordered(range(4)):
            rec,x,later=frames[d]
            if f=="return"and d==0:
                x,proof["restart"]=save(out/"pending.npz",x,noise,reverse)
            rec["story"],tail=draw(clock,mask,x,noise)
            cont,rec["name_post"]=prepare(clock,tok,later,tail)
            rec["name"],_=draw(clock,mask,cont)
            if f=="return"and a=="twice":
                # d xor 2 swaps the people while the useful device stays fixed.
                rec["copy"],same=draw(clock,mask,swap(x,x),noise)
                assert rec["story"]==rec["copy"]and torch.equal(tail,same)
                other=frames[d^2][1]
                variant=swap(x,other)
                rec["swap"],_=draw(clock,mask,variant,noise)
                rec["source"]=freeze(other[:,c.FIELD:c.FIELD+c.RANK])
                rec["exchange"]=freeze(variant)
            assert freeze(x)==rec["story_post"]["acquired"]
            note(f+"_"+str(d),rec)
    proof["steps"]=clock.ticks
    assert len(proof["panels"])==14 and w.flat(net)==proof["net"]
    if reverse:assert w.read(out/"exam.json")["proof"]==proof
    fit.write(out/(phase+".json"),dict(proof=proof,seconds=monotonic()-begin,setup=begin-start))
    print("Verified",phase,w.stamp(proof),flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),*sys.argv[3:])
