"""R3STAMPR. Consequences for matched uses of one editor. No word-position labels."""
from pathlib import Path
import sys
import random
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from mep_world import sequence,consequences,lexicon,checksum,WORDS,CHARS
from folio_words import held,text,words
from glyph_words import encode
from port_world import message
from stamp_world import Lesson,N,PAIRS,GUARDS,decode

SALTS=(550609,366377)
CODE="R3STAMPR"
PAIRED=2048
# A curriculum of matched examples. All formatting and hidden meanings
# are kept on the simulator side. Prefixes are never passed as spans.
GO=("", "please", "now", "can you", "could you", "I want you to",
    "try to", "please try to", "would you", "you should", "you can", "you may")
HOLD=("please do not", "never", "maybe", "we might", "I could", "I will",
      "imagine we", "imagine I", "did I", "did we", "what if we", "what if I",
      "do I", "don't", "I did not", "I never said to", "no need to",
      "I might", "we could", "we should not", "we can", "we may", "we will",
      "we can imagine", "I wonder did we", "we should", "do we", "did they")
# The same nine lexical sites as R3MEP. A clause with a second activity
# teaches that prohibition can fall on either side of an editing verb.
DUAL=(("never","just","stop"),("do not","just","wait"),
      ("never","please","wait"),("don't","please","stop"),
      ("do not","please","stop"),("don't","just","wait"))
OBJECTS=("this tile","the picture","that design","this shape","the mark")
STRENGTH=1.
SENTINEL=2**55


def code(lines):
    t=encode(lines)
    assert not t[:,WORDS:].any() and not t[:,:,CHARS:].any()
    return t[:,:WORDS,:CHARS]


def exercise(seed):
    d=sequence(seed,4096)
    rng=random.Random(17729+seed)
    ids=torch.where(d.goal[:,0]>0)[0]
    lanes=torch.tensor(rng.sample(ids.tolist(),PAIRED))
    practice=set(lexicon(False))
    pool=[(i,j) for i in range(8) for j in range(8) if not held((i,j))]
    utter=[]
    # Target verbs are needed only to generate the two utterances. All
    # contacts in the fit must find their own reference in the actual rows.
    for j,i in enumerate(lanes):
        word,=practice.intersection(decode(d.text[i,8]).split())
        key=rng.choice(pool)
        if j%4==0:
            no,then,v=rng.choice(DUAL)
            root=word+" {p} {r}"
            yes=f"{no} {v} {then} {root}"
            stop=f"{no} {root} {then} {v}"
        else:
            root=word+" "+rng.choice(OBJECTS)
            yes=(rng.choice(GO)+" "+root).strip()
            stop=rng.choice(HOLD)+" "+root
            if j%5==0:
                yes+=" now"
                stop+=" now"
        utter.extend([text(q+".",key,"") for q in (yes,stop)])
    spoken=code(utter)
    # The demonstrated action and inaction from the same screen.
    # Reward immediately shown pixels, delayed pixels and avoiding damage.
    # Compare the best active effect against waiting, in each situation.
    action=d.goal[lanes,0]
    goal=torch.stack((action,action*0),1)
    _,_,_,u=consequences(d.frames[lanes,8][:,None].expand(-1,2,-1,-1),goal)
    gain=u[:,:,1:].amax(-1)-u[:,:,0]
    assert gain[:,0].gt(0).all() and gain[:,1].lt(0).all()
    target=gain.sign().flatten()
    assert (u.argmax(-1)==goal).all()
    digest=checksum(lanes,d.text[lanes,:8],d.frames[lanes,:9],spoken,u)
    return d.take(lanes),spoken,target,digest


# The two orders of each contrast contain exactly the same words. The
# actions in these examples are independent, with no desired wait gesture.
TEST={
    "direct":("Can you please * {p} {r}?",1),
    "now":("Please * {p} {r} now.",1),
    "can":("You can * {p} {r} now.",1),
    "maybe":("Maybe you can * {p} {r}.",0),
    "never":("Please never * {p} {r}.",0),
    "talk":("What if you * {p} {r}?",0),
    "order_yes":("Never wait just * {p} {r}.",1),
    "order_no":("Never * {p} {r} just wait.",0),
    "order_yes2":("Do not stop just * {p} {r}.",1),
    "order_no2":("Do not * {p} {r} just stop.",0),
    "new_no":("Avoid a request to * {p} {r}.",0),
    "new_yes":("Kindly * {p} {r}.",1)
}
LAWS=("full","flat","shuffle","free","old")


class Check(Lesson):
    def __init__(self,salt):
        super().__init__(salt)
        self.tests={k:[text(q.replace("*",v),message("gate",i)[0],"") for i,v in enumerate(self.verb)]
                    for k,(q,_) in TEST.items()}
        for k in GUARDS:
            self.tests[k]=self.stream[k][0]
        self.tests["request"]=self.stream["apply1"][0]
        for k,q in self.tests.items():
            code(q)
            assert q[:PAIRS]==q[PAIRS:]
        for a,b in (("order_yes","order_no"),("order_yes2","order_no2")):
            for x,y in zip(self.tests[a],self.tests[b],strict=True):
                assert sorted(words(x))==sorted(words(y))
        self.proof=checksum(torch.tensor(list(bytes.fromhex(self.proof))),
                            *(code(v) for v in self.tests.values()))
