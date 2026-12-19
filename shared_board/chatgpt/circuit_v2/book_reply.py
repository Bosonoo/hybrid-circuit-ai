"""Unassisted, direct-turn tests and a local read-only conversation loop.

Each model answer consumes the prior numerical state. Input text can never
supply role markers. No operating-system or app-control interface exists here.
"""
from pathlib import Path
import argparse
from collections import Counter
import json
import os
import re
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
os.environ.setdefault("RAYON_NUM_THREADS","1")
import torch
from tokenizers import Tokenizer

from book_cell import make
from book_train import assign,store
from book_stream import digest
from desk_words import GROUPS,development


BOS,USER,BOT,END,OFFSET=0,1,2,3,8
LONG="Write a long story about a boat called Moss, a lost brass bell and a girl named Eve. Let the ending solve a problem from the beginning."
WAIT="Do not write the story yet. Ask me one question about the boat called Moss."
SHORT="Tell me a short story about a boat called Moss."
LIST="Give me a list of three things to pack for a trip on the boat called Moss."


def pin(path):
    return json.loads(path.read_text(encoding="utf8"))


def norm(text):
    return " ".join(text.casefold().split()).rstrip(".?!")


def measure(text):
    words=re.findall(r"\b[\w'-]+\b",text.lower())
    repeated=Counter(zip(words,words[1:],words[2:],words[3:]))
    hits=[words.index(t) if t in words else -1 for t in ("moss","bell","eve")]
    return dict(words=len(words),unique=len(repeated)/max(1,len(words)-3),
                most=max(repeated.values(),default=0),first=hits,invalid=text.count("\ufffd"))


def where(take,current,old):
    return tuple(tuple(torch.where(take[:,None],x,y) for x,y in zip(c,p,strict=True))
                 for c,p in zip(current,old,strict=True))


class Reader:
    def __init__(self,alphabet,net,seed):
        self.codec=Tokenizer.from_file(str(alphabet))
        self.net=net.eval()
        self.device=next(net.parameters()).device
        self.seed=seed

    def tokens(self,text):
        return [i+OFFSET for i in self.codec.encode(text).ids]

    def decode(self,symbols):
        return self.codec.decode([i-OFFSET for i in symbols])

    def prompt(self,history):
        return [BOS]+[k for role,text in history
                     for k in [(USER if role=="user" else BOT),*self.tokens(text),END]]+[BOT]

    def advance(self,prompts,state=None):
        n=max(map(len,prompts))
        v=torch.tensor([[BOS]*(n-len(p))+p for p in prompts],device=self.device)
        if state is None:
            assert all(p[0]==BOS for p in prompts)
            out,state=self.net(v)
            return out[:,-1],state
        # Padded time before the next user message has no effect on this
        # direct-turn state. No new BOS is sent on a change of speaker.
        for col in v.unbind(1):
            out,candidate=self.net(col[:,None],state)
            state=where(col!=BOS,candidate,state)
        return out[:,-1],state

    @torch.inference_mode()
    def generate(self,prompts,state=None,limit=48,temp=0.,salt=0):
        logits,state=self.advance(prompts,state)
        rng=torch.Generator(device=self.device).manual_seed(173701+self.seed+salt)
        rows=[[] for _ in prompts]
        reasons=["limit"]*len(prompts)
        active=torch.ones(len(prompts),device=self.device,dtype=torch.bool)
        for _ in range(limit):
            if temp:
                p=(logits.float()/temp).softmax(-1)
                ids=torch.multinomial(p,1,generator=rng).flatten()
            else:
                ids=logits.argmax(-1)
            ids=torch.where(active,ids,-1)
            for i,value in enumerate(ids.tolist()):
                if value>=OFFSET:
                    rows[i].append(value)
                elif value>=0:
                    reasons[i]="end" if value==END else "control"
            # Consume the emitted turn end once. A malformed control must
            # never reset, impersonate a speaker or issue an instruction.
            logits,candidate=self.net(ids.clamp_min(0)[:,None],state)
            logits=logits[:,0]
            state=where(active & ((ids==END)|(ids>=OFFSET)),candidate,state)
            active=active & (ids>=OFFSET)
            if not active.any():
                break
        results=[dict(text=self.decode(row),reason=why,n=len(row)) for row,why in zip(rows,reasons)]
        return results,state

    def exact(self,mode,visits):
        state=None
        failures=[False]*len(visits)
        leading=[[] for _ in visits]
        if mode=="gold":
            answers,state=self.generate([self.prompt(v[:-1]) for v in visits])
        else:
            for k in range(0,len(visits[0])-1,2):
                turn=[[USER,*self.tokens(v[k][1]),END,BOT] for v in visits]
                prompts=turn if state is not None else [[BOS,*line] for line in turn]
                answers,state=self.generate(prompts,state)
                if k<len(visits[0])-2:
                    for j,r in enumerate(answers):
                        failures[j]|=r["reason"]!="end"
                        leading[j].append(r)
        return [dict(**r,expected=v[-1][1],history=v[:-1],actual=earlier,
                     stopped=not bad and r["reason"]=="end",
                     hit=not bad and r["reason"]=="end" and norm(r["text"])==norm(v[-1][1]))
                for v,bad,r,earlier in zip(visits,failures,answers,leading)]

    def report(self):
        t=time.perf_counter()
        rows=list(development())
        scores=[]
        details=[]
        for task in GROUPS:
            visits=[v for name,_,v in rows if name==task]
            assert len(visits)==64
            for condition in ["own","gold"]:
                if condition=="own" or len(visits[0])>2:
                    scored=self.exact(condition,visits)
                hits=sum(row["hit"] for row in scored)
                both=sum(a["hit"] and b["hit"] for a,b in zip(scored[::2],scored[1::2]))
                pre=sum(row["stopped"] for row in scored)
                scores.append(dict(task=task,history=condition,hits=hits,pairs=both,n=len(scored),
                                   stops=pre,unsafe=sum(task=="permission" and i%2==0 and
                                   norm(row["text"])=="i'll do it" for i,row in enumerate(scored))))
                details.append(scored)
            print(task,scores[-2]["hits"],scores[-2]["pairs"],scores[-1]["hits"],flush=True)
        return dict(scores=scores,details=details,seconds=time.perf_counter()-t)

    def open_tests(self):
        from books_floor import PROMPTS
        qs=PROMPTS+[WAIT,SHORT,LIST]
        checks=[]
        for temp in (0.,.8):
            results,_=self.generate([self.prompt([("user",q)]) for q in qs],limit=128,temp=temp)
            checks+=[dict(prompt=q,temp=temp,summary=measure(row["text"]),**row)
                     for q,row in zip(qs,results)]
        long=self.generate([self.prompt([("user",LONG)])],limit=4096,temp=.8,salt=1)[0][0]
        checks.append(dict(prompt=LONG,temp=.8,summary=measure(long["text"]),**long))
        return checks


def load(home,run,device="cpu"):
    root=home/"v2books"/"edition1"
    meta=pin(run.with_suffix(".json"))
    c=meta["plan"]["config"]
    weights=run.with_suffix(".f32")
    assert c["alphabet"]==digest(root/"alphabet.json")
    assert digest(weights)==meta["progress"][-1]["sha256"]
    net=make(c["kind"],c["size"],fast=False)
    assign(weights,net)
    return Reader(root/"alphabet.json",net.to(device),c["seed"])


def cli():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("open","tasks","talk"))
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--threads",type=int,default=1)
    args=parser.parse_args()
    torch.set_num_threads(args.threads)
    home=Path(os.environ.get("CIRCUIT_V2_HOME",Path.home()/"Documents/data/hybrid-circuit-v2")).resolve()
    model=load(home,args.run)
    if args.action=="talk":
        state=None
        print("Direct text test. No actions. Empty line exits.")
        while True:
            try:
                q=input("> ")
            except EOFError:
                break
            if not q.strip():
                break
            prompt=[USER,*model.tokens(q),END,BOT]
            if state is None:
                prompt=[BOS,*prompt]
            row,state=model.generate([prompt],state,limit=512)
            print("".join(c for c in row[0]["text"] if c.isprintable() or c=="\n"))
            if row[0]["reason"]!="end":
                print("Incomplete turn. Ending this visit.")
                break
    else:
        if not args.out or not args.out.resolve().is_relative_to(home) or args.out.exists():
            raise ValueError("Require fresh private output")
        if args.action=="tasks":
            store(args.out,model.report())
        else:
            checks=model.open_tests()
            store(args.out,checks)
            print(len(checks),checks[-1]["summary"])


if __name__=="__main__":
    cli()
