"""Fit one request activity decision. No renderer or hand enters these measurements."""
from pathlib import Path
from time import monotonic
import sys
import os
import json
import numpy as np
import torch
from torch.nn.functional import cross_entropy
from hashlib import sha256
sys.path.insert(0,str(Path(__file__).resolve().parent))
import mandate_cell as live
import mandate_cases as cases
from linocut_run import code,stamp
from storymark_fit import weights,save,room,w,meaning

STEPS=512
BATCH=64
RATE=.003
LOCK="a3388c657ecf8baf9b37a6de0b3e44a275b379f0e95200e047f8c03ea7d73a8c"


def files():
    return {k:w.digest(Path(__file__).with_name(k+".py")) for k in
      ("mandate_cases","mandate_cell","mandate_run","storymarkr_cases","storymark_cases",
       "storymark_fit","lampdesk_cases","towline_cases","sourceview_cell","secondpost_cell",
       "foreshadow_cases","incharacter_cases","incharacter_lesson","linocut_lesson",
       "linocut_run","linocut_train")}


def site(h,i):
    return h/f"v2mandate{i}"


def audit(x,y,t):
    observed=x.amax(1)
    assert torch.equal(observed,meaning([r[3]for r in t]))
    idx=[j for j,v in enumerate(t)if v[0]=="flip"]
    assert len(idx)==2*cases.FLIPS
    assert torch.equal(observed[idx[::2]],observed[idx[1::2]])
    assert (y[idx[::2]]!=y[idx[1::2]]).all()
    # Count equal contacts on conflicting outcomes before fitting.
    lengths=x.bool().any(-1).sum(-1)
    end=x[torch.arange(len(x)),lengths-1]
    assert (lengths>=1).all()
    return dict(inputs=stamp(x.numpy()),union=stamp(observed.numpy()),last=stamp(end.numpy()),
            lengths=lengths.tolist(),pairs=len(idx)//2,
            flat_same=int((observed[idx[::2]]==observed[idx[1::2]]).all(-1).sum()),
            final_same=int((end[idx[::2]]==end[idx[1::2]]).all(-1).sum()),
            ordered_same=int((x[idx[::2]]==x[idx[1::2]]).all(-1).all(-1).sum()))


def resolve(h,i,a):
    root=site(h,i)
    proof=w.read(root/"fit.json")["proof"]
    assert w.read(root/"repeat.json")["proof"]==proof
    assert proof["files"]==files() and proof["test"]==LOCK
    net=live.create(i,a)
    raw=(root/(a+".f32")).read_bytes()
    assert sha256(raw).hexdigest()==proof["runs"][a]["after"]
    val=torch.from_numpy(np.frombuffer(raw,"<f4").copy())
    torch.nn.utils.vector_to_parameters(val,net.parameters())
    assert net.n==len(val)and weights(net)==raw
    return net.eval().requires_grad_(False)


def fit(i,a,practice,truth,perm,count):
    model=live.create(i,a)
    before=sha256(weights(model)).hexdigest()
    engine=torch.optim.Adam(model.parameters(),lr=RATE,foreach=False)
    data=[]
    for k,ids in enumerate(perm[:count]):
        engine.zero_grad(set_to_none=True)
        y=model(practice[ids])
        loss=cross_entropy(y,truth[ids])
        loss.backward()
        size=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        engine.step()
        data.append([k+1,float(loss.detach()),float(size)])
    return model.eval(),before,data


@torch.no_grad()
def evaluate(model,probe):
    record={}
    first=None
    for path in live.TRACES:
        y=torch.cat([model(b,path)for b in probe.split(128)])
        assert torch.isfinite(y).all()
        if path=="forward":first=y
        sample=y.argmax(1)
        record[path]=dict(logits=stamp(y.numpy()),chosen=sample.tolist(),prob=y.softmax(1).tolist())
    assert torch.equal(torch.cat([model(b)for b in probe[::101].split(1)]).argmax(1),first[::101].argmax(1))
    if model.arm=="flat":
        assert torch.equal(first[2048:2816:2].argmax(1),first[2049:2816:2].argmax(1))
        assert len({v["logits"]for v in record.values()})==1
    return record


def run(h,i,phase):
    assert not sys.flags.optimize and sys.flags.isolated and i in range(1,4)
    assert phase in ("check","fit","repeat")and h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    room(h)
    start=monotonic()
    root=site(h,i)
    examples,held=cases.locked(i)
    assert code(held)==LOCK and cases.VARIANTS==live.ARMS
    rev=phase=="repeat"
    texts,labels=zip(*examples)
    practice=live.encode(texts)
    truth=torch.tensor(labels)
    scan=live.encode([z[3]for z in held])
    target=torch.tensor([z[2]for z in held])
    optics=audit(scan,target,held)
    rng=torch.Generator(device="cpu").manual_seed(813446+i)
    indices=torch.randint(len(truth),(STEPS,BATCH),generator=rng)
    length=practice.any(-1).bool().sum(-1)
    proof=dict(seed=i,files=files(),test=LOCK,course=code(examples),steps=STEPS,batch=BATCH,rate=RATE,
             examples=len(texts),unique=len(set(texts)),device="cpu",index=stamp(indices.numpy()),
             label=stamp(truth.numpy()),image=stamp(practice.numpy()),checked=optics,runs={})
    seen={s.lower()for s in texts}
    proof["overlap"]=[j for j,q in enumerate(held)if q[3].lower()in seen]
    if phase!="check":root.mkdir(exist_ok=True)
    arm_times={}
    for a in live.ARMS[::-1]if rev else live.ARMS:
        since=monotonic()
        model,before,losses=fit(i,a,practice,truth,indices,2 if phase=="check"else STEPS)
        if phase=="check":
            print(phase,i,a,model.n,optics["flat_same"],optics["final_same"],optics["ordered_same"],flush=True)
            continue
        checks=evaluate(model,scan)
        blob=weights(model)
        seal=save(root/(a+".f32"),blob,rev)
        raw=json.dumps(dict(predictions=checks,loss=losses),sort_keys=True,allow_nan=False,separators=(",",":")).encode()
        report=save(root/(a+"_test.json"),raw,rev)
        simple=a in ("flat","final")
        paid=STEPS*BATCH*(1 if simple else live.LIMIT)
        useful=STEPS*BATCH if simple else int(length[indices].sum())
        work=paid*model.multiplies+STEPS*BATCH*3*model.width
        proof["runs"][a]=dict(before=before,after=seal,n=model.n,report=report,width=model.width,
                           padded=paid,exposed=useful,linear_macs=work)
        arm_times[a]=monotonic()-since
        print("MANDATE",phase,i,a,seal,round(arm_times[a],1),flush=True)
    if phase=="check":return
    if rev:assert proof==w.read(root/"fit.json")["proof"]
    name=root/(phase+".json")
    if name.exists():assert proof==w.read(name)["proof"]
    else:w.write(name,dict(proof=proof,times=arm_times,seconds=monotonic()-start))


if __name__=="__main__":run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3])
