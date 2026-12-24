"""FIRSTTELL. Same calibrated author and free decoding, changed practice only."""
from pathlib import Path
from time import monotonic
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import firsttell_train as train
from braidr_run import (c,w,fit,data,tokenizer,cards,Clock,freeze,draw,swap,save,record,panels,
                         prepare,load as source)


def root(h,i,a):return h/f"v2firsttell{i}"/a


def load(h,i,a):
    kind=train.cases.TYPE[a]
    net,book,extra,proof=source(h,i,kind)
    folder=root(h,i,a)
    first=w.read(folder/"pre.json")["proof"]
    revised=w.read(folder/"fit.json")["proof"]
    spec=revised["spec"]
    assert spec["method"]==a and spec["seed"]==i and spec["arm"]==kind
    assert spec==first["spec"]and spec["source"]==w.digest(Path(train.__file__))
    assert spec["features"]==w.digest(folder.parent/"collect.json")
    assert spec["author"]==proof["parent"] and spec["params"]==proof["added"]
    assert spec["old"]==proof["trained"]and spec["start"]==proof["head"]
    assert first["trace"][100:]==revised["trace"][:10]and first["restart"]==revised["restart"]
    assert len(revised["trace"])==train.STEPS-100 and revised["origin"]==w.digest(folder/"pre.json")
    assert w.digest(folder/"point100.pt")==first["point"]
    assert proof["head"]!=revised["trained"]
    old={k:proof[k]for k in ("head","trained","net")}
    w.load_flat(folder/"extra.f32",net.layer,net.layer.count,revised["trained"])
    assert w.flat(net.layer)==revised["trained"]
    proof.update(arm=a,reference=old,fit_plan=w.stamp(spec),trained=w.digest(folder/"fit.json"),
                 head=w.flat(net.layer),net=w.flat(net))
    proof["scripts"].update({s:w.digest(Path(__file__).with_name(s+".py"))
                             for s in ("firsttell_run","firsttell_train","firsttell_collect","firsttell_cases")})
    return net,book,extra,proof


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
        print("FIRSTTELL",i,a,phase,proof["total"],proof["width"],proof["deck"],flush=True)
        return
    reverse=phase=="replay"
    def ordered(seq):return list(reversed(seq))if reverse else seq
    def note(name,rec):
        proof["panels"][name]=record(out/(name+".json"),rec)
        print("FIRSTTELL",i,a,phase,name,clock.ticks,round(monotonic()-start,2),flush=True)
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
            if f=="return"and a in ("forward","reverse"):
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
