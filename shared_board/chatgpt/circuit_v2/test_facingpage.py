"""No labels reach the solver, no special character is treated as an address."""
from pathlib import Path
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import facingpage_run as run
from facingpage_run import cell as c,task


class Dummy:
    def lexeme(self,a):
        return [i+8 for i in a.tolist()]


def tabs(text,width):
    return list(c.scan(Dummy(),[c.ascii_light(text[j:j+width]) for j in range(0,len(text),width)]))


def fixture():
    assert task.lock()==run.LOCK
    torch.set_num_threads(1)
    doc="In bright light the bicycle toppled, but the little glass lantern stood. "+("y"*700)+" red apple."
    q=c.question("What word do you see after bright light?")
    ref=c.rc.alphabet()
    z=tabs(doc,288)
    joined=np.concatenate([v.signal for v in z])
    order=np.concatenate([v.index for v in z])
    for start,m in zip(order,c.FORM.finditer(doc.encode()),strict=True):
        assert start==m.start()
    for j,m in enumerate(c.FORM.finditer(doc.encode())):
        s=np.ones(c.WIDTH)
        for letter in m.group()[:c.MAX_LETTERS]:
            s=c.rc.propagate(ref,s,c.rc.letter(chr(letter)))
        assert np.array_equal(joined[j],s)
    alphabet=c.signs().numpy()
    w=np.arange(c.FEATURES)*.1
    normal,info=c.evidence(z,q,w,alphabet)
    for width in (1,2,4,7,12,33,288):
        p=tabs(doc,width)
        v,r=c.evidence(p,q,w,alphabet)
        assert np.array_equal(np.concatenate([x.index for x in p]),order)
        assert np.array_equal(np.concatenate([x.signal for x in p]),joined)
        assert np.allclose(normal,v,rtol=0.,atol=1e-7)
        assert r["winner"]==info["winner"]
    assert c.example(z,q,doc.index("the bicycle"))[1]==3
    assert c.example(z,q,15) is None
    v,m=c.evidence([],q,w,alphabet)
    assert not v.any() and m["leak"]==1.
    assert np.isfinite(c.evidence(z,q,np.full(c.FEATURES,1.e6),alphabet)[0]).all()
    assert run.render("a"*287+"\nx")==["a"*287+" ","x"]
    zero=dict(text="",ids=[],reason="end",blocked=0)
    assert not task.mark(zero,"")["hit"]
    assert not task.mark(dict(zero,text="golden",reason="limit"),"golden")["hit"]
    assert task.mark(dict(zero,text="golden"),"golden")["hit"]
    assert c.snapshot(torch.zeros(2,7),(None,None,torch.zeros(2,32,72))).shape==(2,79)
    print("FACINGPAGE tests",run.LOCK,flush=True)


def check(h,a,i):
    torch.use_deterministic_algorithms(True)
    spec=run.config(h,a,i)
    assert spec["settings"]==c.seal()
    info=run.read(run.parent.folder(h,a,i,"open")/"settings.json")
    active=run.parent.load(h,a,i,"open",info)
    writer=active[0]
    z,docs,old=run.prior.roots(h,a,i,"open","carry",0)
    controls=run.records(h,a,i,"carry",docs)
    assert len(controls["two"])==12
    queries=[r[0] for r in controls["object"]]
    alphabet=c.signs().numpy()
    raw="I made a sentence with an olive and a parrot."
    pic=run.parent.base.library.observation(active[1],active[2],0,raw)
    assert np.array_equal(pic,c.ascii_light(raw))
    row=list(c.scan(writer.pins,[pic]))
    w=np.zeros(c.FEATURES)
    on=torch.ones(12,dtype=torch.bool)
    off=~on
    x,phase=writer.proposed(z[1],queries)
    def never(j):
        raise AssertionError("unrequested view")
    unasked,_=run.contact(writer,phase,queries,off,never,w,alphabet)
    quiet,_=run.contact(writer,phase,queries,on,lambda j:[],w,alphabet)
    baseline=writer.admit(phase,off,None)
    assert torch.equal(unasked[0],baseline[0]) and torch.equal(quiet[0],baseline[0])
    for start in (unasked,quiet):
        outputs,after=run.parent.base.decode_batch(writer,start,writer.port.mask,None,12,True)
        assert outputs==old["object"]["answers"]["direct"]
    a1,_=run.contact(writer,phase,queries,on,lambda j:row,w,alphabet)
    # Substitute the observer's complete table of addresses. Neither logits nor returned state may change.
    changed=[p._replace(index=p.index[::-1]+99) for p in row]
    a2,_=run.contact(writer,phase,queries,on,lambda j:changed,w,alphabet)
    assert torch.equal(a1[0],a2[0]) and run.parent.fingerprint(a1[1])==run.parent.fingerprint(a2[1])
    print("old answers, blanks, refusal and label firewall verified",flush=True)


if __name__=="__main__":
    fixture()
    if len(sys.argv)>1:
        with torch.inference_mode():
            check(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
