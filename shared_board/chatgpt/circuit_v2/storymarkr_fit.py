"""STORYMARKR. Hold the background steady while the task varies."""
from pathlib import Path
import os
import sys
from time import monotonic
from hashlib import sha256
import json
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import storymark_fit as parent
from storymark_fit import (make,meaning,stamp,code,w,room,train,weights,
                           save,probes,KINDS,SCHEDULE,STEPS,BATCH,RATE,lexicon)
import storymarkr_cases as data


def site(h,i):
    return h/f"v2storymarkr{i}"


def files():
    return {**parent.files(),**{k:w.digest(Path(__file__).with_name(k+".py"))for k in
             ("storymarkr_fit","storymarkr_cases")}}


@torch.no_grad()
def old_posts(net):
    texts=[q for _,_,_,q,_,_ in data.posts()]
    x=meaning(texts)
    obs=torch.zeros(len(texts),131)
    v=net(x,obs)[0]
    return dict(word=v.argmax(1).tolist(),scores=v.softmax(1).tolist(),stimulus=stamp(x.numpy()))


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
    assert code(held)=="1ad3ae980691208a31186079104edfdfef336513381b326ecfde8bc712915bcc"
    assert code(list(data.posts()))=="8c9313248cfa576888bc1799a6fd79992c38e7c9f8ce9da7380446c7a2d7071f"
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
         shuffled=stamp(perm.numpy()),posts=code(list(data.posts())),models={})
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
        old,desc=parent.load(h,i,a)
        assert desc["sampling"]==proof["sampling"] and desc["shuffled"]==proof["shuffled"]
        assert desc["models"][a]["before"]==before
        control=probes(old,held,bank)
        stand=w.read(parent.site(h,i)/(a+"_read.json"))["panels"]
        for test_row,z in zip(control,stand,strict=True):
            for col in ("intent","drive","response"):assert test_row[col][:576]==z[col]
        truth_rows=dict(steps=loss,panels=checks,base=control,
                         earlier=old_posts(old),current=old_posts(net))
        val=json.dumps(truth_rows,separators=(",",":"),allow_nan=False).encode()
        result=save(root/(a+"_read.json"),val,rev)
        proof["models"][a]=dict(n=net.n,before=before,after=weights_sha,result=result)
        times[a]=monotonic()-now
        print("STORYMARKR",phase,i,a,net.n,round(times[a],1),weights_sha,flush=True)
    if phase=="check":return
    if rev:assert proof==w.read(root/"fit.json")["proof"]
    p=root/(phase+".json")
    if p.exists():assert w.read(p)["proof"]==proof
    else:w.write(p,dict(proof=proof,times=times,seconds=monotonic()-start))


if __name__=="__main__":run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3])
