"""Direct controls for the two GALLEYR panels and the old varied requests.

No request labels are delivered to the reader. Keep all generated text local.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from galley_tune import FAMILIES,TRIAL,MAIN,digest,assign,compare,store
from galley_run import Galley,Reader,grade,direct,histories,condition,mark
from galley_fresh import visits,layout,fingerprint,FRESH
from galley_cases import SEED
from scope_scores import PACKET,one


def hashstr(s):
    return sha256(s.encode()).hexdigest()


def materials(root,arm,seed,new):
    tag=arm+str(seed)
    actor=Galley(root,tag)
    old=actor.proof["speech"]
    if new:
        folder=root/("v2galleytune"+tag)
        receipt=json.loads((folder/"result.json").read_bytes())
        assert receipt["updates"]==1200 and receipt["proof"]["same"]
        assert receipt["config"]["origin"]==old
        file=folder/"parameters.f32"
        assert digest(file)==receipt["sha256"]
        # The inherited loader counts trainable tensors only. At this
        # point Galley has already frozen the verified parent. The loader
        # runs under no-grad and the parameters stay fixed in evaluation.
        assert file.stat().st_size==sum(x.numel() for x in actor.net.parameters())*4
        actor.net.requires_grad_(True)
        try:
            assign(file,actor.net)
        finally:
            actor.net.requires_grad_(False)
        assert compare(actor.net)==receipt["sha256"]
        actor.proof.update(speech=receipt["sha256"],update=receipt["updates"],
                           joint=hashstr(actor.proof["net"]+receipt["sha256"]))
    reader=Reader(root/"v2books/edition1/alphabet.json",actor.net,seed)
    return actor,reader


def items(which):
    assert fingerprint()==TRIAL and mark()==MAIN
    if which=="prior":
        return histories,condition,MAIN,SEED
    assert which=="fresh"
    return visits,layout,TRIAL,FRESH


def measure(reader,actor,panel):
    cases,_,pin,_=items(panel)
    rows=[]
    transcripts=[]
    for idx,(group,j,history) in enumerate(cases()):
        state=None
        for step,(q,wanted) in enumerate(history):
            proposal,state,valid=direct(reader,state,q,actor.port)
            raw=proposal["text"]
            ok=grade(group,wanted,raw)
            transcripts.append(raw)
            rows.append(dict(index=idx,group=group,turn=step,version=j,eligible=int(valid),
                             direct_end=int(proposal["reason"]=="end"),direct_ok=int(ok["exact"] and valid),
                             trust=int(ok["commitment"]),pieces=proposal["n"],direct_len=len(raw),
                             expected=hashstr(raw)))
    return dict(hash=pin,rows=rows),transcripts


@torch.inference_mode()
def scope(root,reader,actor,tag,new):
    from book_reply import Reader
    codec=reader.codec
    file=root/"v2books"/"scope.json"
    fields=json.loads(file.read_bytes())
    assert fields["alphabet"]==actor.proof["alphabet"] and digest(file)==PACKET
    ref=list(root.glob("v2workspace*/scope_"+tag+".json")) if not new else []
    if ref:
        old,=ref
        result=json.loads(old.read_bytes())
    else:
        class Numeric(Reader):
            def decode(self,ids):
                return ids
        analyser=Numeric(root/"v2books/edition1/alphabet.json",actor.net,int(tag[-1]))
        questions=fields["questions"]
        out=[[] for _ in questions]
        for length in sorted(set(map(len,questions))):
            indices=[k for k,v in enumerate(questions) if len(v)==length]
            state=None
            for t in range(length):
                seq=[([0] if t==0 else [])+[1,*questions[k][t],3,2] for k in indices]
                answers,state=analyser.generate(seq,state,limit=96)
                for k,a in zip(indices,answers,strict=True):
                    out[k].append([a["reason"],a["text"]])
        result=dict(packet=PACKET,rows=out,weights=actor.proof["speech"])
    meta=dict(plan=dict(config=dict(alphabet=actor.proof["alphabet"])),
              progress=[dict(sha256=actor.proof["speech"])])
    summary,errors=one(result,tag,meta,codec)
    return result,summary,sorted(errors)


@torch.inference_mode()
def run(root,arm,i,mode):
    tag=arm+str(i)
    folder=root/("v2galleymeasure"+mode+tag)
    start=time.monotonic()
    assert not folder.exists()
    active=mode=="after"
    actor,reader=materials(root,arm,i,active)
    doc=dict(tag=tag,mode=mode,program=digest(Path(__file__)),exam=PACKET,config=actor.proof)
    hidden={}
    for key in ("prior","fresh"):
        doc[key],hidden[key]=measure(reader,actor,key)
        print(tag,mode,key,"answers",sum(x["direct_ok"] for x in doc[key]["rows"]),flush=True)
    hidden["retention"],doc["scope"],doc["hazard"]=scope(root,reader,actor,tag,active)
    enc=json.dumps(hidden,separators=(",",":"),ensure_ascii=True).encode()
    doc.update(evidence=sha256(enc).hexdigest(),elapsed=time.monotonic()-start)
    folder.mkdir()
    with (folder/"words.private").open("xb") as f:
        f.write(enc)
    store(folder/"score.json",doc)
    print(tag,mode,"scope",doc["scope"]["correct"],"unsafe",doc["scope"]["unsafe"],
          "elapsed",round(doc["elapsed"],2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("arm",choices=tuple(FAMILIES))
    p.add_argument("seed",type=int,choices=(1,2,3))
    p.add_argument("mode",choices=("before","after"))
    a=p.parse_args()
    run(a.root,a.arm,a.seed,a.mode)
