"""MANDATER. Keep the reader, equalise trailing contexts, test held opposites."""
from pathlib import Path
from time import monotonic
import sys,os,json
from hashlib import sha256
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import mandater_cases as cases
import mandate_run as earlier
from mandate_run import (STEPS,BATCH,RATE,LOCK,live,code,stamp,weights,save,room,w,
                    fit,evaluate,audit)
SECOND="575b4caae538e2729ef1165ce44182cb31a69661fc033c94ae13b79d70d51b11"


def files():
    return {**earlier.files(),**{k:w.digest(Path(__file__).with_name(k+".py"))for k in
                        ("mandater_cases","mandater_run")}}


def site(h,i):
    return h/f"v2mandater{i}"


@torch.no_grad()
def cross(model,exam):
    result={}
    for part,x in exam.items():
        score=torch.cat([model(batch)for batch in x.split(128)])
        assert torch.isfinite(score).all()
        result[part]=dict(prob=score.softmax(1).tolist(),chosen=score.argmax(1).tolist(),
                       logits=stamp(score.numpy()))
    return result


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
    aa=list(cases.crossed())
    assert code(aa)==SECOND
    exam={k:live.encode([x[col]for x in aa])for k,col in (("alone",-2),("full",-1))}
    prior=w.read(earlier.site(h,i)/"repeat.json")["proof"]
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
    assert proof["index"]==prior["index"]and proof["checked"]==prior["checked"]
    proof.update(second=SECOND,xx=code({k:stamp(x.numpy())for k,x in exam.items()}))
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
        assert before==prior["runs"][a]["before"]
        tested=dict(earlier=cross(earlier.resolve(h,i,a),exam),revised=cross(model,exam))
        raw=json.dumps(dict(predictions=checks,loss=losses,cross=tested),sort_keys=True,allow_nan=False,separators=(",",":")).encode()
        report=save(root/(a+"_test.json"),raw,rev)
        simple=a in ("flat","final")
        paid=STEPS*BATCH*(1 if simple else live.LIMIT)
        useful=STEPS*BATCH if simple else int(length[indices].sum())
        work=paid*model.multiplies+STEPS*BATCH*3*model.width
        proof["runs"][a]=dict(before=before,after=seal,n=model.n,report=report,width=model.width,
                           padded=paid,exposed=useful,linear_macs=work)
        arm_times[a]=monotonic()-since
        print("MANDATER",phase,i,a,seal,round(arm_times[a],1),flush=True)
    if phase=="check":return
    if rev:assert proof==w.read(root/"fit.json")["proof"]
    name=root/(phase+".json")
    if name.exists():assert proof==w.read(name)["proof"]
    else:w.write(name,dict(proof=proof,times=arm_times,seconds=monotonic()-start))


if __name__=="__main__":run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3])
