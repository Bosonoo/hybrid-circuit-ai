"""REFRAIN contact examiner. Each fit receives the same position-wise random input."""
from pathlib import Path
from hashlib import sha256
import sys
import argparse
import json
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from refrain_cases import SALT,LIMIT,CASES,TEMP,WHO,WHAT,cases,mark,grade
from ribbon_direct import speaker
from book_reply import where
from book_train import digest,store
from galley_run import replay,state_distance
from keyway_run import source

PARENTS=("rivetbase","briefbase","equalres","rivetwide","balladlarge")
TREATMENTS=("before","bare","once","four")


def noise(seed):
    generator=torch.Generator().manual_seed(SALT+seed)
    return torch.rand(LIMIT,6,generator=generator,dtype=torch.float64).repeat_interleave(2,dim=1)


def decode_batch(reader,start,mask,signals,maximum,greedy):
    logits,state=start
    n=len(logits)
    outputs=[[] for _ in range(n)]
    end=["limit"]*n
    lives=torch.ones(n,dtype=torch.bool)
    assert logits.shape==(12,4096) and logits.device.type=="cpu"
    forbidden=[0]*n
    for j in range(maximum):
        filtered=logits.float().masked_fill(~mask,-torch.inf)
        if greedy:
            choices=filtered.argmax(-1)
        else:
            prob=(filtered.double()/TEMP).softmax(-1)
            acc=prob.cumsum(-1)
            assert torch.allclose(acc[:,-1],acc.new_ones(n))
            choices=(acc<=signals[j,:,None]).long().sum(-1)
        raw=logits.argmax(-1)
        assert mask[choices].all()
        for i,k in enumerate(choices.tolist()):
            if not lives[i]:
                continue
            forbidden[i]+=int(not bool(mask[raw[i]]))
            if k==3:
                end[i]="end"
            else:
                outputs[i].append(k)
        y,candidate=reader.net(choices[:,None],state)
        logits=y[:,0]
        state=where(lives,candidate,state)
        lives=lives&(choices!=3)
        if not lives.any():
            break
    observed=[dict(ids=x,text=reader.decode(x),reason=e,blocked=c)
              for x,e,c in zip(outputs,end,forbidden,strict=True)]
    return observed,state


def prompt(reader,items,mode,probe):
    out=reader.advance([[0,1,*reader.tokens(r[mode]),3,2] for r in items])
    if probe!="exchange":
        return out
    # Re-evaluate the final reply contact after swapping just the new
    # current bank with the same-age state of the other paired request.
    _,s=reader.advance([[0,1,*reader.tokens(r[mode]),3] for r in items])
    idx=torch.arange(len(items))^1
    s=s[:-1]+(tuple(x.index_select(0,idx) for x in s[-1]),)
    y,s=reader.net(torch.full((len(items),1),2,dtype=torch.long),s)
    return y[:,-1],s


def run_case(reader,device,signals,mode,probe,folder,proof):
    start=time.monotonic()
    examples=list(cases())
    out=prompt(reader,examples,mode,probe)
    narrative=mode in ("long","short")
    decoded,state=decode_batch(reader,out,device.mask,signals,LIMIT if narrative else 32,not narrative)
    copy=replay(state)
    checks={}
    total=0.
    if narrative:
        for wh,ask in (("item",WHAT),("name",WHO)):
            prompts=[[1,*reader.tokens(ask),3,2] for _ in examples]
            def probe_reply(s):
                return decode_batch(reader,reader.advance(prompts,s),device.mask,signals,16,True)
            first,tail=probe_reply(state)
            repeated,candidate=probe_reply(copy)
            gap=state_distance(tail,candidate)
            assert first==repeated and gap==0.
            total=max(total,gap)
            checks[wh]=first
    rows=[]
    private=[]
    for i,(r,d) in enumerate(zip(examples,decoded,strict=True)):
        data=dict(output=d)
        qa={}
        if narrative:
            for wh in ("item","name"):
                ans=checks[wh][i]
                data[wh]=ans
                key="person" if wh=="name" else wh
                qa[key]=ans["text"]
                qa[key+"_end"]=ans["reason"]
        row=grade(r,mode,d["text"],d["reason"],**qa)
        private.append(data)
        rows.append(dict(index=i,mode=mode,pair=i//2,side=i%2,probe=probe,contacts=len(d["ids"]),
                         blocked_argmax=d["blocked"],end=d["reason"],length=len(d["text"]),
                         text_hash=sha256(d["text"].encode()).hexdigest(),**row))
    b=json.dumps(private,separators=(",",":"),ensure_ascii=True).encode()
    out=folder/(probe+"_"+mode)
    pub=dict(tag=proof["model"],mode=mode,probe=probe,rows=rows,seconds=time.monotonic()-start,
             restart=narrative,drift=total,sha256=sha256(b).hexdigest(),config=digest(folder/"settings.json"))
    if out.with_suffix(".private").exists():
        assert out.with_suffix(".private").read_bytes()==b
    else:
        with out.with_suffix(".private").open("xb") as f:
            f.write(b)
    store(out.with_suffix(".json"),pub)
    print(proof["model"],probe,mode,len(rows),*[sum(q[n] for q in rows) for n in
          ("stopped","early","late","object_right","name_right","ok","complete")],
          round(pub["seconds"],2),flush=True)


@torch.inference_mode()
def run(root,arm,i,mode):
    assert mode in TREATMENTS and arm in PARENTS and 1<=i<=3
    tag=arm+str(i)
    folder=root/("v2refrain"+mode+tag)
    folder.mkdir(exist_ok=True)
    if mode=="before":
        reader,port,info=speaker(root,tag)
    else:
        from refrain_load import fitted
        reader,port,info=fitted(root,tag,mode)
    signals=noise(i)
    cfg=dict(**info,trial=mode,mark=mark(),draws=sha256(signals.numpy().tobytes()).hexdigest(),
             temp=TEMP,limit=LIMIT,code={k:source(k) for k in
                ("refrain_cases","refrain_run","ribbon_direct","ribbon_port","book_reply")})
    record=folder/"settings.json"
    if record.exists():
        assert json.loads(record.read_bytes())==cfg
    else:
        store(record,cfg)
    for probe in (("ordinary","silent","exchange") if mode in ("once","four") else ("ordinary",)):
        if mode in ("once","four"):
            reader.net.silent=probe=="silent"
        for key in (CASES if probe=="ordinary" else ("long",)):
            if (folder/(probe+"_"+key+".json")).exists():
                continue
            run_case(reader,port,signals,key,probe,folder,info)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("family",choices=PARENTS)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    cli.add_argument("--trial",choices=TREATMENTS,default="before")
    opts=cli.parse_args()
    run(opts.root,opts.family,opts.seed,opts.trial)
