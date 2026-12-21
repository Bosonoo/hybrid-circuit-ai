"""VIOLIN. Eight queries fork the same recurrent state. No answer list or outside memory."""
from pathlib import Path
import sys
import argparse
import time
import torch
from tokenizers import Tokenizer
sys.path.insert(0,str(Path(__file__).resolve().parent))
import violin_cases as deck
from violin_cases import WORLDS,TELLINGS,WORDINGS,SELECTION,LIMIT,QUERIES,signature
from violin_grade import audit
import autograph_play as host
from autograph_play import (PARENTS,fingerprint,read,digest,private,store,decode_batch)
from book_train import atomic

BATCH=12
MODE="independent"
SEAL="14b12239f1072a1134de878786ed6349f4a440cf826b874a299bdaab4ce5cde5"
FILES=("violin_run","violin_grade","violin_cases","autograph_play","book_reply",
       "longview_run","refrain_run","refrain_cell","book_cell","longview_cell")
PHASES=("test","restart")


def folder(h,a,i):
    return h/("v2violin"+a+str(i))


def settings(h,a,i):
    p=host.folder(h,a,i,MODE)
    origin=read(p/"settings.json")
    assert (origin["arm"],origin["seed"],origin["version"])==(a,i,MODE)
    assert origin["seal"]==host.lock() and origin["signature"]==host.conf(host.code())
    assert origin["alphabet"]==digest(h/"v2books/edition1/alphabet.json")
    assert deck.lock()==SEAL and a in PARENTS and i in (1,2,3)
    return dict(actor=a,seed=i,parent=MODE,origin=digest(p/"settings.json"),body=origin["loaded"],
         weights=origin["count"],alphabet=origin["alphabet"],test=SEAL,limit=LIMIT,batch=BATCH,
         worlds=WORLDS,software=str(torch.__version__),checks=[list(t) for t in SELECTION],
         code={k:digest(Path(__file__).with_name(k+".py")) for k in FILES})


def group(b):
    # The first chunk covers transfers, removals and both observations.
    # Only the first four worlds in the last batch are scored. Padding is
    # independent and receives no influence from any other sample.
    ids=list(range(b*BATCH,(b+1)*BATCH))
    return [((j%WORLDS)*29)%WORLDS for j in ids]


def record_start(p,b,v,s,again):
    if b:
        return s,None
    # Store only numerical tensors. The checkpoint contains no story or
    # printable answers. On replay reload after checking every tensor.
    f=p/(v+".pt")
    if not again and not f.is_file():
        atomic(f,lambda temp:torch.save(s,temp))
    if again:
        assert read(p/"result.json")["checkpoints"][v]==digest(f)
    other=torch.load(f,map_location="cpu",weights_only=True)
    assert fingerprint(other)==fingerprint(s)
    assert all(torch.equal(a,c) for x,y in zip(s,other,strict=True) for a,c in zip(x,y,strict=True))
    return other if again else s,digest(f)


def unassisted(reader,mask,state,suffix):
    prompt=[[*([] if state is not None else [0,1]),*reader.tokens(suffix),3,2]]*BATCH
    start=reader.advance(prompt,state)
    # Greedy generation does not draw any random numbers.
    logits=start[0].clone()
    outputs,tail=decode_batch(reader,start,mask,torch.zeros(LIMIT,BATCH),LIMIT,True)
    return outputs,logits,fingerprint(tail)


def observed(reader,mask,numbers,logits,report,q):
    # The reference word is computed after the free answer has finished.
    visible=logits.double().masked_fill(~mask,-torch.inf)
    probability=visible.softmax(-1)
    assert torch.isfinite(probability).all()
    ranks=[]
    for row,j in enumerate(numbers):
        k=reader.tokens(deck.gold(j)[q])[0]
        assert mask[k]
        raw=visible[row]
        peak=int(raw.argmax().item())
        assert peak==(report[row]["ids"]+[3])[0]
        ranks.append(dict(first_gold=k,winner=peak,p_gold=probability[row,k].item(),
          p_winner=probability[row,peak].item(),rank=1+int((raw>raw[k]).sum()),ties=int((raw==raw[k]).sum())))
    return ranks


def make(reader,mask,p,again):
    blind=[]
    for t in range(2):
        for q in range(8):
            result,_,_=unassisted(reader,mask,None,deck.ask(t,q))
            assert all(row==result[0] for row in result)
            blind.append(dict(wording=t,q=q,reply=result[0]))
    branches=[]
    checkpoints={}
    for v in TELLINGS:
        for b in range((WORLDS+BATCH-1)//BATCH):
            if again and b:
                continue
            numbers=group(b)
            text=[deck.tell(j,v) for j in numbers]
            prompts=[[0,1,*reader.tokens(s)] for s in text]
            _,s=reader.advance(prompts)
            s,chk=record_start(p,b,v,s,again)
            if chk:
                checkpoints[v]=chk
            pre=fingerprint(s)
            for t in range(len(WORDINGS)):
                for q in range(len(QUERIES)):
                    if again and (v,b,t,q) not in SELECTION:
                        continue
                    query=" "+deck.ask(t,q)
                    for msg,seq in zip(text,prompts,strict=True):
                        assert seq[2:]+reader.tokens(query)==reader.tokens(msg+query)
                    result,logits,tail=unassisted(reader,mask,s,query)
                    assert fingerprint(s)==pre
                    top=observed(reader,mask,numbers,logits,result,q)
                    for k,j in enumerate(numbers):
                        if b*BATCH+k>=WORLDS:
                            continue
                        branches.append(dict(telling=v,wording=t,j=j,q=q,reply=result[k],chunk=b,
                              initial=pre,state=tail,input=signature(reader.tokens(text[k]+query)),**top[k]))
            print(v,b,len(branches),flush=True)
    return dict(empty=blind,branches=branches),checkpoints


def encoding(h):
    codec=Tokenizer.from_file(str(h/"v2books/edition1/alphabet.json"))
    return lambda x:[k+8 for k in codec.encode(x).ids]


def verify(p,encoded,doc):
    f=p/"answers.private"
    assert doc["config"]==digest(p/"settings.json") and doc["text"]==digest(f)
    for v in TELLINGS:
        assert doc["checkpoints"][v]==digest(p/(v+".pt"))
    trace=read(f)
    rows,gate=audit(trace,encoded)
    assert doc["score"]==gate and rows["panels"]==doc["panels"]
    assert doc["grade"]==signature(rows)
    return rows


def check(p,data):
    keep=[r for r in data["branches"] if (r["telling"],r["chunk"],r["wording"],r["q"]) in SELECTION]
    assert len(keep)==BATCH*len(SELECTION)
    return dict(source=digest(p/"result.json"),branches=len(keep),blind=len(data["empty"]),
               proof=signature(keep),control=signature(data["empty"]))


@torch.inference_mode()
def run(h,a,i,phase):
    start=time.monotonic()
    cfg=settings(h,a,i)
    p=folder(h,a,i)
    p.mkdir(exist_ok=True)
    again=phase=="restart"
    if not again and not (p/"settings.json").is_file():
        store(p/"settings.json",cfg)
    assert read(p/"settings.json")==cfg
    reader,port,weights=host.inherited(h,a,i,MODE)
    assert weights["sha256"]==cfg["body"]
    assert host.settings(h,a,i,MODE,weights)==read(host.folder(h,a,i,MODE)/"settings.json")
    report=p/"result.json"
    copy=p/"answers.private"
    if not again and not report.exists():
        tape,points=make(reader,port.mask,p,False)
        rows,gate=audit(tape,reader.tokens)
        private(copy,tape)
        store(report,dict(config=digest(p/"settings.json"),text=digest(copy),checkpoints=points,
                  grade=signature(rows),score=gate,panels=rows["panels"],seconds=time.monotonic()-start))
    doc=read(report)
    verify(p,encoding(h),doc)
    if again:
        repeat,points=make(reader,port.mask,p,True)
        assert points==doc["checkpoints"]
        earlier=check(p,read(copy))
        new=check(p,repeat)
        assert earlier==new
        if not (p/"restart.json").exists():
            store(p/"restart.json",new)
        assert read(p/"restart.json")==new
    print(a,i,phase,doc["panels"],doc["score"],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("h",type=Path)
    cli.add_argument("a",choices=PARENTS)
    cli.add_argument("i",type=int,choices=(1,2,3))
    cli.add_argument("phase",choices=PHASES)
    run(**vars(cli.parse_args()))
