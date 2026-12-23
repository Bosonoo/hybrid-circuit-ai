"""BEFOREWORD. Frozen CPU interventions at a writer's own decision points.

The examiner picks a site in a previously generated response. Nothing is
generated from the action inventory. Only the legal distribution at the
same, unchanged pre-action state is interrogated.
"""
from pathlib import Path
from time import monotonic
import os
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import cuebookr_run as experiment
from cuebookr_run import w,b,room
import cuebookr_read as view
from cuebookr_read import r
from tokenizers import Tokenizer
import verbclock as timing
from verbclock import c

ARMS=("base","linked","permuted","exchange","role","repeat")
N=r.N
LARGE="onceballadlarge"


def starts(tok):
    def code(s):return tok.encode(" "+s).ids[0]+8
    return {a[0]:sorted({code(s) for s in a[2:4]})for a in c.DEVICES}


def inspect(tok,table,ref,seq):
    # Include erroneous events. The first action must already have been
    # produced by the baseline and be classifiable without seeing the label.
    valid=seq[:seq.index(3)]if 3 in seq else seq
    assert valid and all(8<=x<4096 for x in valid)
    codes=[x-8 for x in valid]
    text=tok.decode(codes)
    events=sorted((a,pos,name)for name in table for pos,a,known,_ in timing.occurrences(text,name)
                  if known>=0 and a is not None)
    left,right=map(set,(table[ref["tool"]],table[ref["other"]]))
    item=dict(source=w.stamp(seq),present=int(bool(events)),site=-1,ambiguous=0,eligible=0,
              good=sorted(left-right),bad=sorted(right-left),shared=len(left&right),
              own=0,read="",position=-1,before=0)
    if not events:return item
    a,pos,name=events[0]
    j=timing.which(tok,text,codes,a)
    word=timing.which(tok,text,codes,pos)
    item.update(position=word,own=int(name==ref["tool"]),ambiguous=int(sum(e[0]==a for e in events)!=1))
    if not 0<=j<word or a<1 or text[a-1]!=" "or tok.decode(codes[:j])!=text[:a-1]:return item
    item.update(site=j,read=w.stamp(valid[:j]),before=valid[j],
                eligible=int(bool(item["good"]and item["bad"]) and not item["ambiguous"]))
    return item


def judge(row,p):
    assert row["eligible"]
    x=p.double().log_softmax(0)
    a=x[row["good"]].logsumexp(0)
    z=x[row["bad"]].logsumexp(0)
    m=float(a-z)
    mass=float(a.exp()+z.exp())
    assert 0<mass<=1.000000001
    return dict(gap=m,both=mass,result=1 if abs(m)<=1.e-6 else int(m>0)*2,
        winner=int(p.argmax()),stop=float(x[3].exp()),allowed=int(p.argmax()) in row["good"])


def single(clock,token):
    clock.x[:,0].copy_(token)
    frame=clock.one()
    clock.buf.copy_(frame[:,r.WIDTH:])
    return frame[:,:r.WIDTH].clone()


def frozen(clock,gate,current,sight,trial,mask,draws,tok,table,idx,seq):
    form,d,batch=idx
    start=N*batch
    def block(seq):return seq[start:start+N]
    q=trial[form][d]
    _,account=clock.advance(block(q["context"]))
    raw,state=clock.advance(block(q["story"]),account)
    rows=[]
    for i,s in enumerate(seq):
        desc=c.trial(form,start+i,*c.DIRECTIONS[d])
        row=inspect(tok,table,desc,s)
        row.update(j=start+i,d=d,form=form,first_disagreement=-1,mismatches=0,seen=0,
                   states="",results={},sampled=int(row["before"]>0))
        rows.append(row)
    features,own=sight.first(idx,0)
    _,opposite=sight.first((form,d^1,batch),0)
    _,role=sight.first((form,d^2,batch),0)
    assert torch.equal(own,sight.first(idx,0)[1])
    choices=dict(linked=own,permuted=own,exchange=opposite,role=role,repeat=own)
    first=torch.ones(N,dtype=torch.bool)
    pending=gate.initial(N)
    top=max(z["site"] for z in rows)
    initial=r.freeze(state)
    for j in range(top+1):
        base,_,active=gate.currents(raw,features,own,first,pending)
        # Recheck the actual original CUEBOOK sampling path. Preserve its
        # archived prefix even if CPU and GPU arithmetic crossed a boundary.
        legal=base.masked_fill(~mask,-torch.inf)
        cdf=(legal.double()/.8).softmax(-1).cumsum(-1)
        pick=(cdf<=draws[j,start:start+N,None]).long().sum(-1)
        token=torch.tensor([max(0,x[j]) if j<len(x) else 0 for x in seq])
        for h,row in enumerate(rows):
            if row["site"]>=j:
                row["seen"]+=1
                if int(pick[h])!=int(token[h]):
                    row["mismatches"]+=1
                    if row["first_disagreement"]<0:row["first_disagreement"]=j
        targets=[h for h,row in enumerate(rows) if row["site"]==j and row["eligible"]]
        if targets:
            cached=clock.buf.clone()
            assert torch.equal(cached,state)
            expanded={k:current["permuted"if k=="permuted"else"linked"].add(raw,base,v,first)
                for k,v in choices.items()}
            assert torch.equal(expanded["repeat"],expanded["linked"])
            assert torch.equal(cached,clock.buf)
            for h in targets:
                row=rows[h]
                row["states"]=r.freeze(torch.cat((state[h],raw[h],pending[h].flatten(),own[h].flatten())))
                row["results"]={k:judge(row,value[h].masked_fill(~mask,-torch.inf))
                                for k,value in dict(base=base,**expanded).items()}
                assert row["results"]["repeat"]==row["results"]["linked"]
        if j==top:break
        pending=gate.commit(token,active)
        first.zero_()
        raw=single(clock,token)
        if j==0:compare_step(clock,token,raw,state)
        state=clock.buf.clone()
    assert len(rows)==N
    return dict(rows=rows,start=initial)

def compare_step(clock,token,raw,state):
    # Replay identical initial predictions and incoming symbols in a second
    # one-tick call, including every carried writer component.
    keep=clock.buf.clone()
    clock.buf.copy_(state)
    y=single(clock,token)
    assert torch.equal(y,raw) and torch.equal(clock.buf,keep)


def local(p,v):
    if p.exists():
        assert w.read(p)==v
        return w.digest(p)
    return w.write(p,v)


@torch.inference_mode()
def run(h,a,i,mode):
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    assert sys.flags.isolated and not sys.flags.optimize and i in (1,2,3)
    assert a in experiment.FAMILIES and mode in ("sample","exam","replay")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    prior,p=experiment.folders(h,a,i)
    root=h/("v2beforeword"+a+str(i))
    reverse=mode=="replay"
    if mode!="sample" and not reverse:root.mkdir(exist_ok=True)
    now=monotonic()
    room.wait_disk(h)
    if a==LARGE:assert (h/("v2dramaturgyr"+str(i))/"marks.json").exists()
    settings=w.read(p/"settings.json")
    record=w.read(p/"training.json")
    assert w.digest(p/"settings.json")==record["settings"] and settings["seed"]==i
    assert settings["prior"]["modules"]==view.provenance(prior)["modules"]
    reference=w.read(prior/"exam.json")["proof"]
    assert w.read(prior/"replay.json")["proof"]==reference
    net,gate,raw,_,_=experiment.load(h,a,i)
    assert w.flat(net)==settings["author"] and w.flat(gate)==settings["reader"]
    current={k:view.load(p,i,settings,record,k) for k in ("linked","permuted")}
    exam=b.pack.prompts(h,i)
    draws=torch.tensor(exam["noise"],dtype=torch.float64)
    tok=Tokenizer.from_file(str(h/"v2books/edition1/alphabet.json"))
    table=starts(tok)
    mask=torch.tensor(exam["legal"],dtype=torch.bool)
    assert all(bool(mask[t])for group in table.values()for t in group)
    clock=r.Clock(net,"cpu")
    sight=view.Sight(gate,raw)
    meta=dict(actor=a,seed=i,author=w.flat(net),prior=w.digest(prior/"exam.json"),
              reader=w.flat(gate),training=w.digest(p/"training.json"),starts=list(table.values()),
              deck=w.stamp(exam),clock=clock.proof,settings=record["settings"],arms=list(ARMS),
              code={s:w.digest(Path(__file__).parent/(s+".py"))for s in
                ("beforeword_run","cuebookr_run","verbclock","incharacter_cases")},panels={})
    for t,idx in enumerate(reversed(r.RANGE) if reverse else r.RANGE,1):
        room.wait_disk(h)
        name=r.part(idx)
        source=prior/("learned_"+name)
        assert w.digest(source)==reference["results"]["learned"][name]
        story=w.read(source)["output"]["story"]
        rows=frozen(clock,gate,current,sight,exam,mask,draws,tok,table,idx,story["ids"])
        rows.update(source=w.digest(source),same_start=int(rows["start"]==story["start"]))
        if mode=="sample":
            print("sample",a,i,len(rows["rows"]),sum(x["eligible"]for x in rows["rows"]),flush=True)
            return
        if reverse:assert (root/name).exists()
        meta["panels"][name]=local(root/name,rows)
        if t in (1,8,16):print(a,i,t,round(monotonic()-now,2),flush=True)
    assert w.flat(net)==meta["author"] and w.flat(gate)==meta["reader"]
    if reverse:assert w.read(root/"exam.json")["proof"]==meta
    f=root/(mode+".json")
    if f.exists():assert w.read(f)["proof"]==meta
    else:w.write(f,dict(proof=meta,seconds=monotonic()-now))


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve(),sys.argv[2],int(sys.argv[3]),sys.argv[4])
