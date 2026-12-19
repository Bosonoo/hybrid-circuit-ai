"""Unassisted replies on restored histories, then a privileged likelihood audit."""
from pathlib import Path
from hashlib import sha256
import argparse
import json
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import release
import book_reply
from book_stream import digest
from fireside_run import serialize,restore,check_record
from turnabout_cases import pairs,query,stamp,ROLES,LIMIT,STEMS,copy


def copies(bank,n):
    return tuple(tuple(x.repeat_interleave(n,dim=0) for x in a) for a in bank)


def inputs(reader,lessons):
    pre=[]
    post=[]
    for sentence in lessons:
        before=[0,1,*reader.tokens(sentence)]
        pre.append(before)
        for i in range(3):
            whole=reader.prompt([("user",query(sentence,i))])
            assert before==whole[:len(before)] and whole[-1]==2
            post.append(whole[len(before):-1])
    return pre,post


def candidates(reader,bank,names):
    # The supplied strings are for the evaluator. Call after the independent
    # response. Log joint word + turn-end probability, no length rescaling.
    targets=[[2,*reader.tokens(label.lower()),3] for row in names for label in row]
    size=max(map(len,targets))
    ids=torch.tensor([seq+[3]*(size-len(seq)) for seq in targets],device=reader.device)
    state=copies(bank,3)
    out,_=reader.net(ids[:,:-1],state)
    total=out.float().log_softmax(-1).gather(2,ids[:,1:,None]).squeeze(-1)
    valid=(ids[:,:-1]!=3)
    values=(total.double()*valid).sum(1).view(-1,3)
    assert torch.isfinite(values).all()
    return values.tolist()


@torch.inference_mode()
def branch(reader,entries,verify):
    # One distinct state per statement. No question yet, no answer choices.
    alive,questions=inputs(reader,[ex["lesson"] for ex in entries])
    _,one=reader.advance(alive)
    frozen=serialize(one)
    other=restore(frozen,reader.net.initial(len(alive)))
    assert check_record(one,other)==0
    tags=[[2]]*len(questions)
    _,prepared=reader.advance(questions,copies(other,len(ROLES)))
    journal=serialize(prepared)
    free,after=reader.generate(tags,prepared,limit=LIMIT)
    proof=dict(lessons=len(alive),hash=sha256(frozen).hexdigest(),verified=verify)
    if verify:
        _,before=reader.advance(questions,copies(one,len(ROLES)))
        baseline,state=reader.generate(tags,before,limit=LIMIT)
        proof.update(changed=sum(x!=y for x,y in zip(baseline,free,strict=True)),gap=check_record(after,state))
        if proof["changed"] or proof["gap"]:
            raise ValueError("resumed branch changed")
    assert check_record(prepared,restore(journal,prepared))==0
    scores=candidates(reader,prepared,[item["choices"] for item in entries for _ in ROLES])
    return [dict(word=reply,names=s) for reply,s in zip(free,scores,strict=True)],proof


@torch.inference_mode()
def run(name):
    folder,=release.HOME.glob("v2workspace*/"+name+".f32")
    out=folder.with_name("turnabout_"+name+".json")
    if out.exists():
        raise FileExistsError("preserve prior record")
    begin=time.monotonic()
    reader=book_reply.load(release.HOME,folder)
    controls=[reader.prompt([("user",q)]) for *_,q in copy()]
    clear,_=reader.generate(controls,limit=LIMIT)
    deck=[v for pair in pairs() for v in pair]
    answers=[]
    audits=[]
    for j in range(0,len(deck),16):
        block,receipt=branch(reader,deck[j:j+16],j in (0,64))
        answers.extend(block)
        audits.append(receipt)
        if j%64==48:
            print(name,len(answers),round(time.monotonic()-begin,3),flush=True)
    result=dict(run=name,cases=stamp(),updates=0,stop=LIMIT,claims_device=False,temperature=0,
                answers=answers,audits=audits,copy=clear,weights=digest(folder),
                seconds=time.monotonic()-begin,source=digest(Path(__file__)))
    tmp=out.with_suffix(".part")
    with tmp.open("x",encoding="utf8") as f:
        json.dump(result,f,allow_nan=False,separators=(",",":"))
    tmp.rename(out)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name",choices=[s+i for s in STEMS for i in "123"])
    opt=cli.parse_args()
    torch.set_num_threads(1)
    run(opt.name)
