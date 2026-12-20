"""Resume from full, previously scored parents. Keep all old and new answers separately."""
from hashlib import sha256
from pathlib import Path
import argparse
import json
import sys
import time
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import ligature_run as prior
from ligature_cases import ARMS,PANELS,NEW
from ligaturer_cell import Selective,gates,CHOICES,NATIVE
from book_train import signature,store,digest


def source():
    return {**prior.scripts(),**{k:digest(Path(__file__).with_name(k+".py"))
                                 for k in ("ligaturer_cell","ligaturer_run")}}


def parent(root,arm,i,doc,aud):
    tag=arm+str(i)
    f=root/("v2ligature"+tag)
    older,_=prior.archive(root,doc,tag)
    p=json.loads((f/"result.json").read_bytes())
    assert p["settings"]==prior.config(arm,i,aud,older)
    assert len(p["parts"])==9
    return f,p,dict(arm=arm,seed=i,parent=digest(f/"result.json"),source=source(),
                    choices=list(CHOICES),body=p["settings"]["proof"]["sha256"])


def block(folder,panel,ref):
    receipt=folder/(panel+".json")
    assert digest(receipt)==ref["parts"][panel]
    doc=json.loads(receipt.read_bytes())
    raw=(folder/(panel+".private")).read_bytes()
    assert sha256(raw).hexdigest()==doc["private"] and doc["settings"]==signature(ref["settings"])
    return json.loads(raw)


def counter(net,before,seq):
    count=dict(interior=0,terminal=0,kept=0)
    for tok in seq.unbind(1):
        active=(before[1].square().sum(1,keepdim=True)>.5)&(before[2][:,:1]==1)
        joined,_,denied=gates(net.rule,before,tok,net.join)
        count["interior"]+=int((active&joined).sum())
        count["terminal"]+=int((active&~joined).sum())
        count["kept"]+=int((active&~joined&~denied).sum())
        _,before=net.tick(tok,before)
    return before,count


def activity(reader,rows,k):
    # Replay only the new branch on the prescribed user histories for counting.
    net=reader.net
    parts=[[0,1,*reader.tokens(x["text"]),3] for x in rows]
    width=max(map(len,parts))
    x=torch.tensor([[0]*(width-len(v))+v for v in parts])
    start,first=counter(net,net.silent(12),x)
    y=torch.tensor([[1,*reader.tokens(prior.FILLER),3]]*12)
    after,middle=counter(net,start,y)
    reports=[first,middle]
    for prompt in prior.QUESTIONS[prior.KEYS.index(k)]:
        z=torch.tensor([[1,*reader.tokens(prompt),3,2]]*12)
        _,extra=counter(net,after,z)
        reports.append(extra)
    return reports


@torch.inference_mode()
def run(root,arm,i):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    doc,aud=prior.references(root)
    elder,parent_doc,cfg=parent(root,arm,i,doc,aud)
    dest=root/("v2ligaturer"+arm+str(i))
    dest.mkdir(exist_ok=True)
    out=dest/"result.json"
    if out.exists():
        assert json.loads(out.read_bytes())["settings"]==cfg
        return
    reader,port,proof=prior.prepared(root,arm[4:]+str(i),arm[:4])
    assert proof==parent_doc["settings"]["proof"]
    net=Selective(reader.net,reader.codec).eval()
    reader.net=net
    count=sum(t.numel() for x in net.initial(1) for t in x)
    assert count==parent_doc["state"]+2
    assert {x:prior.digest_tensor(v) for x,v in net.named_buffers()
            if "." not in x}==parent_doc["wiring"]
    clock=time.monotonic()
    for deck,k in PANELS:
        panel=deck+"_"+k
        file=dest/(panel+".json")
        if file.exists():
            assert json.loads(file.read_bytes())["settings"]==signature(cfg)
            continue
        start=time.monotonic()
        rows=prior.lessons(doc["pool"],deck,k)
        base=block(elder,panel,parent_doc)["prefix"]
        outputs={}
        targets={}
        counts={}
        n=0
        for v in CHOICES:
            net.choose(v)
            # The observer's first slot initialises the head reference.
            # This call leaves net.mode at prefix for the full original comparison.
            slot="muted" if v=="full" else v
            answers,m=prior.recall(reader,port.mask,slot,rows,k,None,targets)
            if v=="full":
                assert answers==base
            outputs[v]=answers
            if v in NATIVE:
                counts[v]=activity(reader,rows,k)
            n+=m
        assert counts["turned"]==counts["select"]
        stored=prior.save(dest/(panel+".private"),outputs)
        store(file,dict(settings=signature(cfg),seconds=time.monotonic()-start,
                        private=stored,restarts=n,counts=counts))
        print(arm,i,panel,round(time.monotonic()-clock,1),flush=True)
    file=dest/"other_checks.json"
    if not file.exists():
        start=time.monotonic()
        base=block(elder,"other_checks",parent_doc)["prefix"]
        outputs={v:{} for v in NATIVE}
        for example in prior.other():
            same=None
            for v in NATIVE:
                net.choose(v)
                group,head,replies=prior.suite(reader,port.mask,example)
                if same is None:
                    same=head
                assert torch.equal(head,same)
                if v=="full":
                    assert replies==base[group]
                outputs[v][group]=replies
        stored=prior.save(dest/"other_checks.private",outputs)
        store(file,dict(settings=signature(cfg),seconds=time.monotonic()-start,
                        private=stored,restarts=0))
    files=[d+"_"+k for d,k in PANELS]+["other_checks"]
    store(out,dict(settings=cfg,parts={v:digest(dest/(v+".json")) for v in files},state=count))
    print(arm,i,"complete",round(time.monotonic()-clock,1),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("arm",choices=ARMS)
    p.add_argument("seed",type=int,choices=(1,2,3))
    a=p.parse_args()
    run(a.root,a.arm,a.seed)
