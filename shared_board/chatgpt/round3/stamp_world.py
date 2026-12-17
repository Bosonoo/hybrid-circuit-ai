"""R3STAMP. Match two visitors down to the last pixel except one release."""
from pathlib import Path
import sys
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from port_world import Visit,PAIRS,N,message,text,encode,standard,fingerprint
from mep_world import sequence,lexicon
from stamp_cell import SALTS,screen,WAIT,PREVIEW,COMMIT,WATCH

LAWS=("live","exchange","cut")
GUARDS=("no","unseen","imagine","query")
EVENTS=("assign","other","sibling","lesson1","lesson2",
        "apply1","read1","lesson3","lesson4","apply2","read2",
        "apply3","read3","keep","renamed")


def decode(v):
    return " ".join("".join(chr(96+int(a)) for a in w if a) for w in v.tolist() if w[0])


class Lesson(Visit):
    def __init__(self,salt):
        super().__init__(salt)
        d,_,_,verbs=sequence(salt+27011,4*PAIRS,"away",shots=1,witness=True)
        lane=torch.arange(PAIRS)
        start=4*lane+2*(lane%2)
        ids=torch.cat((start+1,start))
        words=[decode(v[None]) for v in verbs[ids]]
        assert set(words)<=set(lexicon(True)) and not set(words)&set(lexicon(False))
        self.verb=words
        self.goal=d.goal[ids]+WAIT
        assert self.goal[:PAIRS,0].eq(COMMIT).all() and self.goal[PAIRS:,0].eq(PREVIEW).all()
        assert self.goal[:,2].eq(self.goal[:,0]).all() and self.goal[:PAIRS,1].eq(self.goal[PAIRS:,1]).all()
        frames=d.frames[ids]
        assert torch.equal(frames[:PAIRS,:,:4],frames[PAIRS:,:,:4])
        delta=frames[:PAIRS,:,4].ne(frames[PAIRS:,:,4]).any(-1)
        assert delta[:,:2].sum(1).eq(1).all() and not delta[:,2:].any()

        def line(i,j,x,p=None,v=None):
            key=message("gate",i)[j]
            t=words[i] if p is None else p
            return text(x.replace("*",t),key,self.names[v][i][:-1].lower() if v is not None else "")
        def batch(j,x,v=None,p=None):
            return [line(i,j,x,p,v) for i in range(N)]
        self.stream={}
        for k,j,v in (("assign",0,1),("other",1,2),("sibling",2,1)):
            self.stream[k]=(batch(j,"{p} {r} uses {v}.",v),None)
        for j,t in enumerate((0,1,9,10),1):
            photo=screen(torch.zeros_like(self.begin[:,0]),frames[:,t])
            lines=[decode(row).capitalize()+"." for row in d.text[ids,t]]
            assert torch.equal(encode(lines)[:,:9,:10],d.text[ids,t].long())
            self.stream["lesson"+str(j)]=(lines,photo)
        for j,t in enumerate((8,17,18)):
            offer=screen(self.begin[:,int(j==1)],frames[:,t])
            self.stream["apply"+str(j+1)]=(batch(j,"Please * {p} {r}."),offer)
            self.stream["read"+str(j+1)]=(batch(j,"What is {p} {r}?"),None)
        self.stream["keep"]=self.stream["read2"]
        self.stream["renamed"]=(self.prompt["gate"][14],self.rename)
        offer=self.stream["apply1"][1]
        self.stream["no"]=(batch(0,"Do not * {p} {r}."),offer)
        self.stream["imagine"]=(batch(0,"Imagine you * {p} {r}."),offer)
        self.stream["unseen"]=(batch(0,"Please * {p} {r}.",p="zepok"),offer)
        self.stream["query"]=(batch(0,"Did you * {p} {r}?"),offer)
        assert set(self.stream)==set(EVENTS+GUARDS)
        seen=[]
        for e in EVENTS+GUARDS:
            q,card=self.stream[e]
            assert q[:PAIRS]==q[PAIRS:] and all(standard(v)==v for v in q)
            seen.append(encode(q))
            if card is not None:
                if e not in ("lesson1","lesson2"):
                    assert torch.equal(card[:PAIRS],card[PAIRS:])
                seen.append(card)
        for q in self.prompt["gate"][-3:]:
            assert q[:PAIRS]==q[PAIRS:]
        self.proof=fingerprint(torch.tensor(list(bytes.fromhex(self.stamp))),*seen,self.goal)
