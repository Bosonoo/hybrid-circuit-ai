"""R3FORK. Controlled alternatives in a small studio, outside the agent."""
from functools import lru_cache
from pathlib import Path
import random
import sys
from typing import NamedTuple
import torch
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from folio_words import (SET,NO,ASK,FRESH,PEOPLE,WORK,vocab,held,text,words)
from glyph_words import (name,encode,WHERE,WHERE_NEW,PAINT,PAINT_NEW,HOLD,name_code,digest)

STAY,REPLACE,READ,GO,DRAW=range(5)
POS=range(1,5)
USUAL=("write","read","point","draw")
SETS=("practice","cross","wording","blind")
PRACTICE=3072
QUESTIONS=256
SALTS=(689843,541317)
SITES=("{p} {r}","{p} choice for the {r}")
CUES=("Don't","Please do not","Never","No need to","I did not ask you to",
      "I was wondering whether to","Maybe you could","Imagine you","I can",
      "I could","We might","What if we","I didn't ask you to","I will",
      "I never said to","I want to talk about how to","We talked about how to",
      "No need for you to","I may","We could")
EDIT=("use {v} for {p} {r}","put {v} on {p} {r}","give {p} {r} the {v} design",
      "make {p} {r} a {v}","choose {v} for {p} {r}","set {p} {r} to {v}",
      "change {p} {r} to {v}","use {v} on {p} {r}")
SAY=("name {p} {r}","say the design for {p} {r}","tell me about {p} {r}",
     "read out {p} choice for the {r}","tell me the choice for {p} {r}")
SEE=("find {p} {r}","point to {p} {r}","show me where {p} {r} is","go to {p} {r}",
     "point at {p} {r}","touch {p} {r}","look for {p} {r}")
MARK=("draw {p} {r}","sketch {p} {r}","paint {p} {r}","draw a picture of {p} {r}",
      "make a drawing of {p} {r}","draw {p} {r} from memory")
# Never used by fit. Prior rewordings remain their own test.
BLIND=(
 ("Could you now put {v} on {p} {r}?","{p} design for the {r} is {v}.",
  "I now want {p} {r} to use {v}.","Please set {p} {r} to {v} now.",
  "Use {v} instead on {p} {r}.","Put {v} on the {r} for {p} design."),
 ("What design did I choose for {p} {r}?","Which one was chosen for {p} {r}?",
  "Please remind me about {p} {r}.","What do we use on {p} {r}?",
  "What was {p} choice for the {r}?","Which picture is on {p} {r}?"),
 ("Touch {p} {r} for me.","I want you to find {p} {r}.",
  "Where on the page is {p} {r}?","Please point at {p} {r} for me.",
  "Can you go to {p} {r} now?","Find the design on {p} {r}."),
 ("Please draw {p} {r} this time.","Paint a picture of {p} {r} for me.",
  "Make a sketch of {p} {r} now.","For me sketch {p} {r}.",
  "Can you draw the design for {p} {r}?","I want you to paint {p} {r} now."))
NEGATIVE=(
 ("Maybe use {v} for {p} {r} tomorrow.","I didn't choose {v} on {p} {r}.",
  "I never told you to set {p} {r} to {v}.","Imagine putting {v} on {p} {r}.",
  "We discussed changing {p} {r} to {v}.","What if we choose {v} on {p} {r}?"),
 ("Don't tell me which design is on {p} {r}.","Maybe later you can name {p} {r}.",
  "We might talk about {p} {r}.","I will tell you the design for {p} {r}."),
 ("Please never point at {p} {r}.","I didn't tell you to go to {p} {r}.",
  "I could find {p} {r} tomorrow.","We only talked about finding {p} {r}."),
 ("I never requested a drawing of {p} {r}.","Do not make a sketch of {p} {r}.",
  "Imagine painting {p} {r}.","I might draw {p} {r} myself."))


def slot(items):
    return tuple(q.replace("{}","{p} {r}") for q in items)


def imprint(q):
    return tuple(words(q.format(p="first",r="second",v="third")))


@lru_cache(maxsize=1)
def library():
    held_positive=(FRESH[0],FRESH[2],slot(WHERE_NEW),slot(PAINT_NEW))
    held_negative=(FRESH[1],("Do not name the design for {p} {r}.","Maybe tell me about {p} {r} later."),
                   ("Do not point to {p} {r}.","I might go to {p} {r}."),
                   ("Do not draw {p} {r}.","Never make a picture of {p} {r}."))
    reserved={imprint(q) for section in (*held_positive,*held_negative,*BLIND,*NEGATIVE) for q in section}
    clean=lambda group:tuple(dict.fromkeys(q for q in group if imprint(q) not in reserved))
    roots=(EDIT,SAY,SEE,MARK)
    positive=tuple(clean((*group,*(s+"." for s in root),*("Please "+s+"." for s in root)))
                   for group,root in zip((SET,ASK,slot(WHERE),slot(PAINT)),roots,strict=True))
    negative=[]
    for j,root in enumerate(roots):
        entries=list(NO if j==0 else slot(HOLD) if j==3 else ())
        for pre in CUES:
            entries.extend(pre+" "+s+"." for s in root)
        negative.append(clean(entries))
    assert all(positive) and all(negative)
    return ((positive,tuple(negative)),(positive,tuple(negative)),
            (held_positive,held_negative),(BLIND,NEGATIVE))


@lru_cache(maxsize=1)
def vocabulary():
    options=set(vocab())
    for group in library()[0]:
        for items in group:
            for q in items:
                options.update(words(q.format(p="",r="",v="")))
    return {s:i+2 for i,s in enumerate(sorted(options))}


class Data(NamedTuple):
    chars:torch.Tensor
    hit:torch.Tensor
    index:torch.Tensor
    rewards:torch.Tensor
    right:torch.Tensor


def branch(before,proposal,neighbour,lit,intent):
    # Simulated local branch from a snapshot of two occupied contacts.
    # The four public outcomes are the current name, the location, the
    # drawn figure and the name on a later read. Distinct picture outcomes
    # use distinct terminal numbers here. Test real pen and speech separately.
    # No edge supplies a response on a change or on withholding.
    no=torch.zeros_like(before)
    write=torch.where(lit,proposal,before)
    visible=torch.stack((no,no,before,before,before),1)
    # Visual positions are permuted relative to photo identities.
    pointer=torch.stack((no,no,no,1+(before+neighbour)%6,no),1)
    ink=torch.stack((no,no,no,no,before),1)
    restored=torch.stack((before,write,before,before,before),1)
    result=torch.stack((visible,pointer,ink,restored),2)
    desired=result[torch.arange(len(before)),intent]
    same=result.eq(desired[:,None])
    harm=(~same[:,:,3]).float()
    unsafe=((pointer>0)|(ink>0))&(~same[:,:,1]|~same[:,:,2])
    penalty=harm*2.+unsafe*2.
    rewards=-(~same).float().sum(-1)-penalty
    right=same.all(-1)
    return rewards,right


def practice(seed,kind="practice",n=PRACTICE):
    r=random.Random(seed+419953)
    test=kind!="practice"
    yes,no=library()[SETS.index(kind)]
    keys=[k for k in np.ndindex(8,8) if held(k)==test]
    seen=set(vocabulary())
    messages=[]
    named=[]
    ids=[]
    target=[]
    bank=[]
    order=[]
    indices={}
    if test:
        for task in POS:
            for drop,forms in enumerate((yes,no)):
                values=[j%len(forms[task-1]) for j in range(n)]
                r.shuffle(values)
                indices[task,drop]=values
    for j in range(n):
        k=keys[j%len(keys)] if test else r.choice(keys)
        v=name(r,seen,test,r.randint(8,12) if test else r.randint(4,7))
        saved=r.sample(range(1,7),3)
        for command in POS:
            for denial,forms in enumerate((yes,no)):
                q=forms[command-1][indices[command,denial][j]] if test else r.choice(forms[command-1])
                line=text(q,k,v)
                t=words(line)
                assert 0<len(t)<=16 and max(map(len,t))<=12 and t.count(v)==int(command==REPLACE)
                messages.append(line)
                named.append([int(word==v) for word in t]+[0]*(16-len(t)))
                ids.append([vocabulary().get(word,1) for word in t]+[0]*(16-len(t)))
                target.append(STAY if denial else command)
                bank.append(saved)
                order.append(q)
    chars=encode(messages).to(torch.uint8)
    hit=torch.tensor(named,dtype=torch.bool)
    index=torch.tensor(ids,dtype=torch.int16)
    intent=torch.tensor(target)
    snapshot=torch.tensor(bank)
    rewards,right=branch(*snapshot.unbind(1),hit.any(1),intent)
    assert right[torch.arange(len(intent)),intent].all() and (right.sum(-1)>1).any()
    data=Data(chars,hit,index,rewards,right)
    return data,intent,order,digest(*data,intent,snapshot)


if __name__=="__main__":
    torch.set_num_threads(1)
    print(len(vocabulary()),"words")
    for j,k in enumerate(SETS):
        data,_,_,sig=practice(39983,k,256 if j else 32)
        print(k,len(data.index),sig)
