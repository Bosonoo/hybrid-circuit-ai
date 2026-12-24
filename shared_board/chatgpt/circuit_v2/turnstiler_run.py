"""TURNSTILER. Match the ordered reader's original training exactly."""
from time import monotonic
from pathlib import Path
import os,sys,json
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import turnstiler_cases as c
import mandater_run as old
from mandater_run import (live,code,stamp,weights,save,room,w,fit,STEPS,BATCH,RATE)


def site(h,i):return h/f"v2turnstiler{i}"


def methods():
    return {**old.files(),**{s:w.digest(Path(__file__).with_name(s+".py"))for s in
            ("turnstile_cases","turnstiler_cases","turnstiler_run","turnstile_run")}}


def groups(prompts):
    allterms=set()
    examples=[]
    for s in prompts:
        vs=[tuple(sorted(z))for z in c.terms(s)]
        assert 0<len(vs)<=live.LIMIT
        allterms.update(word for group in vs for word in group)
        examples.append(vs)
    return examples,allterms


def layout(method,pool):
    # This cache only shares fixed, input-only calculations. It never
    # adds a new term to the fit or changes a contact's physical address.
    def key(s):return tuple(c.lookup(s,method))
    return {q:key(q)for q in sorted(pool)}


def encode(groups,d,method):
    z=np.zeros((len(groups),live.LIMIT,live.F),np.float32)
    vanished=present=0
    for i,vs in enumerate(groups):
        for j,words in enumerate(vs):
            row=z[i,j]
            for s in words:
                for addr,value in d[s]:
                    if method=="old":row[addr]=1.
                    else:row[addr]+=value
            present+=1
            vanished+=int(not row.any())
    return torch.from_numpy(z),dict(empty=vanished,occupied=present,contacts=int(np.count_nonzero(z)))


def matches(layout,a,b):
    x={layout[w]for w in a}
    y=b-a
    return dict(terms=len(a),excess=len(a)-len(x),unseen=len(y),
                hits=sum(layout[w]in x for w in y),distinct=len(set(layout.values())))


def check_source(h,i,labels,ids,examples,held):
    root=old.site(h,i)
    proof=w.read(root/"fit.json")["proof"]
    assert w.read(root/"repeat.json")["proof"]==proof
    assert proof["index"]==stamp(ids.numpy())and proof["course"]==code(examples)
    assert proof["label"]==stamp(labels.numpy())and proof["files"]==old.files()
    assert proof["test"]==code(held)==old.LOCK
    assert (proof["steps"],proof["batch"],proof["rate"])==(STEPS,BATCH,RATE)
    return proof


@torch.no_grad()
def judge(model,probe):
    logits=torch.cat([model(x)for x in probe.split(128)])
    assert logits.isfinite().all()
    return dict(winners=logits.argmax(1).tolist(),prob=logits.softmax(1).tolist(),logits=stamp(logits.numpy()))


def raw_json(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


def run(h,i,action):
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()and sys.flags.isolated and not sys.flags.optimize
    assert i in (1,2,3)and action in ("check","fit","repeat")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    t0=monotonic()
    room(h)
    rev=action=="repeat"
    p=site(h,i)
    if action!="check":p.mkdir(exist_ok=True)
    examples,held=old.cases.locked(i)
    items=c.deck()
    assert items[:len(held)]==held
    train,y=zip(*examples)
    probe=[q[3]for q in items]
    seen={x.lower()for x in train}
    assert not any(x.lower()in seen for x in probe[5032:])
    gold=torch.tensor(y)
    order=torch.randint(len(train),(STEPS,BATCH),generator=torch.Generator().manual_seed(813446+i))
    ref=check_source(h,i,gold,order,examples,held)
    z,r=groups(train)
    e,q=groups(probe)
    proof=dict(seed=i,files=methods(),items=code(items),prior=w.digest(old.site(h,i)/"fit.json"),
                steps=STEPS,batch=BATCH,eta=RATE,practice=code(examples),index=ref["index"],labels=ref["label"],
                practice_n=len(examples),count=len(items),methods={},runs={},torch=str(torch.__version__))
    times={}
    for method in c.NAMES[::-1]if rev else c.NAMES:
        room(h)
        tick=monotonic()
        d=layout(method,r|q)
        x,s=encode(z,d,method)
        xt,v=encode(e,d,method)
        flags=matches(d,r,q)
        if method=="old":
            assert torch.equal(x,live.encode(train).float()) and torch.equal(xt,live.encode(probe).float())
            assert stamp(x.byte().numpy())==ref["image"]
        splits=xt.any(-1).sum(-1)
        assert int(splits.max())<=live.LIMIT
        times[method]=monotonic()-tick
        proof["methods"][method]=dict(train=s,test=v,weights=flags,exposure=stamp(x.numpy()),inputs=stamp(xt.numpy()))
        for a in c.ARMS[::-1]if rev else c.ARMS:
            t=monotonic()
            tag=method+"_"+a
            m,start,loss=fit(i,a,x,gold,order,2 if action=="check"else STEPS)
            assert start==ref["runs"][a]["before"]and m.n==ref["runs"][a]["n"]
            prediction=judge(m,xt)
            if action=="check":continue
            raw=weights(m)
            finish=save(p/(tag+".f32"),raw,rev)
            digest=save(p/(tag+".json"),raw_json(dict(**prediction,loss=loss)),rev)
            if method=="old":
                assert ref["runs"][a]["after"]==finish
                earlier=old.site(h,i)/(a+"_test.json")
                assert ref["runs"][a]["report"]==w.digest(earlier)
                orig=w.read(earlier)
                assert orig["loss"]==loss
                assert prediction["winners"][:5032]==orig["predictions"]["forward"]["chosen"]+orig["cross"]["revised"]["full"]["chosen"]
                prev=h/f"v2turnstile{i}"/"mandater_exam.json"
                prior=w.read(prev)["proof"]
                assert prior["cards"]==c.EARLIER
                tested=prior["responses"]["rc"if a=="ordered"else"gru"]
                assert prediction["winners"][:5272]==np.array(tested)[:,0,:].argmax(-1).tolist()
            proof["runs"][tag]=dict(start=start,finish=finish,n=m.n,body=digest,
                slots=STEPS*BATCH*live.LIMIT,macs=STEPS*BATCH*(live.LIMIT*m.multiplies+3*m.width))
            times[tag]=monotonic()-t
            print("TURNSTILER",i,action,tag,round(times[tag],2),flush=True)
        del x,xt
    if action=="check":
        print("TURNSTILER fixtures",i,proof["items"],proof["count"],round(monotonic()-t0,2),flush=True)
        return
    if rev:assert proof==w.read(p/"fit.json")["proof"]
    dest=p/(action+".json")
    if dest.is_file():assert w.read(dest)["proof"]==proof
    else:w.write(dest,dict(proof=proof,times=times,seconds=monotonic()-t0))


if __name__=="__main__":run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3])
