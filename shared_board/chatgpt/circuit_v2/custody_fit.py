"""One-thread practice with no role IDs or generated answers in the targets."""
from pathlib import Path
import hashlib
import sys
from time import monotonic
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import custody_cases as topic
import custody_cell as c
from custody_cell import w
import twill_cases as cases
import twill_fit as baseline
from twill_fit import check,free,write
from wicker_cases import prepare


def scripts():
    return {k:w.digest(Path(__file__).with_name(k+".py"))for k in
        ("custody_cell","custody_cases","custody_fit","twill_cases","twill_fit","wicker_cases",
         "wicker_cell","rattan_cell","rattan_pack","wickerr_cell","wickerr_cases","twoendsr_cases")}


def folder(h,i):
    assert i in (1,2,3)
    return h/f"v2custody{i}"


def arrays(text):
    assert len(text)==32
    vocab,parts,_=prepare([[(s,0)for s in text[j:j+16]]for j in (0,16)])
    width=max(x.shape[1]for x,n,y in parts)
    return (torch.cat([torch.nn.functional.pad(torch.from_numpy(vocab[x]),(0,0,0,width-x.shape[1]))
                       for x,n,y in parts]),
            torch.cat([torch.from_numpy(n)for _,n,y in parts]))


def pack(core,group):
    src,ref,wrong,kind=map(list,zip(*group,strict=True))
    x,n=arrays(src)
    a=c.features(core,x,n)
    y=c.read(core,*core.signals(*arrays(ref)))[:,:c.R]
    index=torch.tensor([j^2 if k not in ("unchanged","keep") else j for j,k in enumerate(kind)])
    assert [ref[j]for j in index.tolist()]==wrong
    return a,y,y[index]


@torch.no_grad()
def test(h,core,i,gate,group,neutral):
    cs=c.original.alphabet(h)
    table=c.original.constants(cs)
    baseline.check_spelling(h,cs)
    encode=cases.alphabet(h)
    text=[s for s,*_ in group]
    data=[[1,*encode(s),3,2]for s in text]
    f,teacher,other=pack(core,group)
    expected,_=c.parallel(gate,f)
    old=c.read(core,*core.signals(*arrays(text)))
    contact=c.Contact(core,table,gate)
    before=(expected-old).abs().max().item()
    if neutral:assert before<.00001
    actual=baseline.recover(data,contact)
    err=(actual-expected).abs().max().item()
    assert err<.001,err
    prior=baseline.recover(data,c.original.Contact(core,table))
    neutral_error=(prior-actual).abs().max().item()
    if neutral:assert neutral_error<.00001
    assert (prior[:,c.R:]-actual[:,c.R:]).abs().max()<.00001
    return dict(change=before,original=neutral_error,parallel=err,
                input=w.stamp(data),proof=baseline.parity(contact,data),
                target=w.stamp(teacher.tolist()),different=int((teacher!=other).any(1).sum()),
                ordinary=w.stamp(prior.tolist()),reply=w.stamp(actual.tolist()))


def create(i):
    nets={a:c.Permission(i,a)for a in c.ARMS[1:]}
    opts={a:torch.optim.Adam(net.parameters(),lr=topic.RATE,foreach=False,fused=False)
          for a,net in nets.items()}
    return nets,opts


def restore(d,i,config):
    prior=w.read(d/"pre.json")["proof"]
    p=d/"step100.pt"
    assert prior["config"]==config and prior["checkpoint"]==w.digest(p)
    record=torch.load(p,map_location="cpu",weights_only=True)
    assert record["step"]==topic.MARK and record["course"]==config["practice"]
    nets,opts=create(i)
    for name in nets:
        nets[name].load_state_dict(record["weights"][name],strict=True)
        opts[name].load_state_dict(record["optimizer"][name])
        assert w.flat(nets[name])==prior["boundary"][name]
    torch.set_rng_state(record["random"])
    return prior,nets,opts


def run(h,i,phase):
    check(h)
    assert phase in ("check","pre","fit","confirm")
    d=folder(h,i)
    d.mkdir(exist_ok=True)
    start=monotonic()
    core,dependency=c.original.load(h,i,"linked")
    assert all(not p.requires_grad for p in core.parameters())
    plans=topic.checks(i)
    config=dict(**plans,seed=i,rate=topic.RATE,steps=topic.STEPS,
            cost=topic.L2,scripts=scripts(),dependency=dependency,version=str(torch.__version__))
    torch.manual_seed(topic.SEED+i)
    times={a:0. for a in c.ARMS[1:]}
    course=topic.lessons(i)
    example=next(topic.lessons(i))
    proof=dict(config=config)
    def save():
        write(d/(phase+".json"),dict(proof=proof,seconds=monotonic()-start,timing=times))
        print(i,phase,round(monotonic()-start,2),flush=True)
    if phase=="check":
        nets,_=create(i)
        proof["tests"]={k:test(h,core,i,v,example,True)for k,v in nets.items()}
        proof["counts"]={a:c.count(net)for a,net in nets.items()}
        proof["width"]=c.SIZE
        print([(a,t["parallel"],t["original"])for a,t in proof["tests"].items()])
        save()
        return

    assert config==w.read(d/"check.json")["proof"]["config"]
    proof["check"]=w.digest(d/"check.json")
    if phase=="confirm":
        earlier=w.read(d/"fit.json")["proof"]
        assert config==earlier["config"] and earlier["pre"]==w.digest(d/"pre.json")
        nets,_=create(i)
        for name,net in nets.items():
            w.load_flat(d/(name+".f32"),net,c.count(net),earlier["final"][name])
        proof["fit"]=w.digest(d/"fit.json")
        proof["tests"]={k:test(h,core,i,v,example,False)for k,v in nets.items()}
        assert earlier["tests"]==proof["tests"]
        save()
        return
    early=phase=="pre"
    if early:
        nets,opts=create(i)
        proof["initial"]={k:w.flat(v)for k,v in nets.items()}
        start_step=0
    else:
        prior,nets,opts=restore(d,i,config)
        proof["pre"]=w.digest(d/"pre.json")
        start_step=topic.MARK
    trace=[]
    first=hashlib.sha256()
    for step,group in enumerate(course,1):
        if step<=start_step:continue
        if early and step>topic.MARK+10:break
        f,good,bad=pack(core,group)
        for z in (good,bad):first.update(z.numpy().tobytes())
        trace_row={}
        for arm,net in nets.items():
            t=monotonic()
            guess,reg=c.parallel(net,f)
            target=bad if arm=="wrong"else good
            residual=(guess[:,:c.R]-target).square().mean()
            loss=residual+topic.L2*reg
            opts[arm].zero_grad(set_to_none=True)
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            assert torch.isfinite(loss)
            if step==1:assert norm>0
            opts[arm].step()
            trace_row[arm]=[loss.item(),residual.item(),reg.item(),norm.item()]
            times[arm]+=monotonic()-t
        trace.append(trace_row)
        if step==topic.MARK:
            assert early
            free(h)
            path=d/"step100.pt"
            if not path.exists():
                torch.save(dict(step=step,course=config["practice"],random=torch.get_rng_state(),
                    weights={k:v.state_dict()for k,v in nets.items()},
                    optimizer={k:v.state_dict()for k,v in opts.items()}),path)
            proof["checkpoint"]=w.digest(path)
            proof["boundary"]={k:w.flat(v)for k,v in nets.items()}
        if step==topic.MARK+10:
            proof["restart"]={k:w.flat(v)for k,v in nets.items()}
            if not early:
                assert proof["restart"]==prior["restart"] and trace==prior["trace"][topic.MARK:]
        if step%256==0:
            print(i,step,[round(v[0],6)for v in trace_row.values()],flush=True)
            free(h)
    assert len(trace)==(topic.MARK+10 if early else topic.STEPS-start_step)
    proof.update(trace=trace,supervision=first.hexdigest())
    if not early:
        free(h)
        proof["tests"]={k:test(h,core,i,v,example,False)for k,v in nets.items()}
        proof["final"]={k:w.flat(v)for k,v in nets.items()}
        for name,net in nets.items():
            path=d/(name+".f32")
            if not path.exists():w.dump_flat(path,net)
            assert proof["final"][name]==w.digest(path)
    save()


if __name__=="__main__":run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3])
