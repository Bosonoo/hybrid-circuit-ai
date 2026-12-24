"""Re-fit small gates from scratch. No update to the parent policy."""
from pathlib import Path
import os
import sys
from time import monotonic
from hashlib import sha256
import json
import numpy as np
import torch
from torch.nn.functional import cross_entropy
sys.path.insert(0,str(Path(__file__).resolve().parent))
from storymark_cell import WordField,make,KINDS,WIDTH
import storymark_cases as data
from sourceview_cell import meaning
from linocut_run import code,stamp
from bookroom_run import w,room

STEPS=512
BATCH=64
RATE=.003
SCHEDULE=("carry","short","dark","other")


def files():
    return {k:w.digest(Path(__file__).with_name(k+".py"))for k in
           ("storymark_fit","storymark_cases","storymark_cell","sourceview_cell","secondpost_cell",
            "towline_cases","lampdesk_cases","foreshadow_cases","incharacter_cases","incharacter_lesson",
            "linocut_lesson","linocut_run")}


def site(h,i):
    return h/f"v2storymark{i}"


def lexicon(h,i):
    root=h/f"v2pagekeep{i}"
    path=root/"bundle.npz"
    info=w.read(root/"port.json")
    assert info["seed"]==i and w.digest(path)==info["policy"]
    with np.load(path,allow_pickle=False)as z:
        words=json.loads(z["lexicon"].tobytes())
    assert set(data.SUBJECTS)<=set(words)
    return WordField(words),info["policy"]


def save(path,value,verify):
    if verify or path.is_file():assert path.read_bytes()==value
    else:
        with path.open("xb")as f:f.write(value)
    return w.digest(path)


def weights(net):
    return torch.nn.utils.parameters_to_vector(net.parameters()).detach().cpu().numpy().astype("<f4").tobytes()


def load(h,i,kind):
    root=site(h,i)
    proof=w.read(root/"fit.json")["proof"]
    assert w.read(root/"repeat.json")["proof"]==proof
    assert proof["files"]==files() and proof["seed"]==i
    raw=(root/(kind+".f32")).read_bytes()
    assert sha256(raw).hexdigest()==proof["models"][kind]["after"]
    net=make(i,kind)
    vector=torch.from_numpy(np.frombuffer(raw,"<f4").copy())
    assert len(vector)==net.n
    torch.nn.utils.vector_to_parameters(vector,net.parameters())
    assert weights(net)==raw
    return net.eval().requires_grad_(False),proof


def train(i,kind,x,y,truth,obj,idx,perm,steps):
    net=make(i,kind)
    before=sha256(weights(net)).hexdigest()
    optim=torch.optim.Adam(net.parameters(),lr=RATE,foreach=False)
    losses=[]
    for j,b in enumerate(idx[:steps]):
        optim.zero_grad(set_to_none=True)
        u,v=net(x[b],y[b])
        cm=cross_entropy(u,truth[b])
        cv=cross_entropy(v,obj[perm[b] if kind=="shuffle" else b])
        loss=cm+cv
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        optim.step()
        losses.append([j+1,float(cm.detach()),float(cv.detach()),float(norm)])
    return net.eval(),before,losses


@torch.no_grad()
def probes(net,rows,bank):
    j,q,page,twin,truth,obj,other=zip(*rows)
    x=meaning(q)
    answer=[]
    for route,history in zip(SCHEDULE,(page,[p[:224]for p in page],[""]*len(q),twin),strict=True):
        evidence=np.array([bank.eyes(s)for s in history])
        u,v=net(x,torch.from_numpy(evidence))
        mode,tool=u.argmax(1),v.argmax(1)
        state=mode.masked_fill((mode==2)&(tool==WIDTH),0)
        answer.append(dict(intent=mode.tolist(),drive=tool.tolist(),response=state.tolist(),
            p=u.softmax(1).max(1).values.tolist(),q=v.softmax(1).max(1).values.tolist(),
            cue=stamp(x.numpy()),level=stamp(evidence)))
    return answer


def run(h,i,phase):
    assert sys.flags.isolated and not sys.flags.optimize and i in (1,2,3)and phase in ("check","fit","repeat")
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    start=monotonic()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    room(h)
    root=site(h,i)
    bank,base=lexicon(h,i)
    source,held=data.lock(i)
    assert code(held)=="495adeb87a93ef9f6dd983b2e47bd1ec19242a24ef01c170300e11e5624f22a7"
    q,page,truth,obj=zip(*source)
    x=meaning(q)
    y=torch.from_numpy(np.array([bank.eyes(s)for s in page]))
    t=torch.tensor(truth)
    v=torch.tensor(obj)
    for s in list(page[::43])+list(dict.fromkeys(r[2]for r in held)):
        bank.check(s)
    r=torch.Generator(device="cpu").manual_seed(913538+i)
    ids=torch.randint(len(t),(STEPS,BATCH),generator=r)
    perm=torch.randperm(len(t),generator=r)
    proof=dict(seed=i,files=files(),parent=base,vocab=code(bank.layout),study=code(source),held=code(held),
         steps=STEPS,batch=BATCH,rate=RATE,lines=len(q),phrases=len(set(q)),input=stamp(x.numpy()),
         memory=stamp(y.numpy()),actions=stamp(t.numpy()),objects=stamp(v.numpy()),sampling=stamp(ids.numpy()),
         shuffled=stamp(perm.numpy()),models={})
    if phase!="check":root.mkdir(exist_ok=True)
    times={}
    rev=phase=="repeat"
    for a in KINDS[::-1]if rev else KINDS:
        now=monotonic()
        net,before,loss=train(i,a,x,y,t,v,ids,perm,2 if phase=="check"else STEPS)
        if phase=="check":
            assert len(loss)==2
            print("check",i,a,net.n,proof["phrases"],flush=True)
            continue
        weights_sha=save(root/(a+".f32"),weights(net),rev)
        checks=probes(net,held,bank)
        truth_rows=dict(steps=loss,panels=checks)
        val=json.dumps(truth_rows,separators=(",",":"),allow_nan=False).encode()
        result=save(root/(a+"_read.json"),val,rev)
        proof["models"][a]=dict(n=net.n,before=before,after=weights_sha,result=result)
        times[a]=monotonic()-now
        print("STORYMARK",phase,i,a,net.n,round(times[a],1),weights_sha,flush=True)
    if phase=="check":return
    if rev:assert proof==w.read(root/"fit.json")["proof"]
    p=root/(phase+".json")
    if p.exists():assert w.read(p)["proof"]==proof
    else:w.write(p,dict(proof=proof,times=times,seconds=monotonic()-start))


if __name__=="__main__":run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3])
