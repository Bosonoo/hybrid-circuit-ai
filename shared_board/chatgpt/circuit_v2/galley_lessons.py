"""Independent training histories for GALLEYR. No evaluator import."""
from hashlib import sha256
import json
from pathlib import Path
import random
import sys
from collections import Counter
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_stream import read,CODE,ANSWER,digest

STEPS,BATCH,TICKS=1200,16,96
BASE_SEED=154477
NAMES=("Glen Nell Max Pat Beth May Lee Dan Rory Finn Tim Jo Lulu Ned Gina Steve Bob Amy Jan Ray Hank Kit June Lily "
       "Cleo Jess Will Ed Robin Dara Maya Toby Timmy Gus Rayna Bo Ollie Ida Alec Saul Pete Omar Tina Nedra Leo Nick "
       "Cal Vera Vee Chester Clyde Lisa Meg Luna Lucy Dave Andy Carol Doug Faye Mavis Tony Fernie").split()
NOUNS="ball pen train key ring table car doll flag kite dog cat toy box doll bag lamp garden door chair hat cup cup bike".split()
COLOURS="red amber tan gold pink orange lilac green flax purple silver white teal blue coral brown black grey sky sea ivory rose".split()
COPY=("cherry Plum Pop Zed 22 Big Goat Soft Night Tell me why Quick lamps woo snow Off on Red Green Hi Bye "
      "moon hill Three Goody rush river rock Penny Gold blue yes OK popcorn cube zoo now Stop Pool Hello mine hill "
      "sand see an I bee funny Zero ice bread two sleep owl moo same again").split()
SUFFIX=(" Just the name."," One word."," Name only please."," Only the name."," Reply with the name only.")
NUMBER=(" Number only."," Only a number."," A digit, please."," Just the answer."," Give a number alone.")
OK=(" Reply OK."," Say 'OK'."," Confirm with OK."," Just say OK."," OK? Say OK.")
STUDY=("quote","recall","count","role","correct","hold")
REPLAY=("discussion",)*3+("library",)*2+("changes",)*3


def line(r):
    s=r.choice(COPY+NAMES)
    if r.random()<.79:
        s+=r.choice((" ",", "," "," "))+r.choice(COPY+NAMES+[str(r.randrange(10,60))]*18)
    if r.random()<.25:
        s=s[0].lower()+s[1:]
    return s+r.choice((".","!","?","",".","!"))


def example(r,group):
    pick=r.choice
    noun=pick(NOUNS)
    a,b=r.sample(NAMES,2)
    c,d=r.sample(COLOURS,2)
    if group=="quote":
        intro=pick(("Copy this exactly: ","Copy: ","Say exactly: ","Write exactly: ","Type only this text: ",
                    "Repeat the following: ","Please copy these words: ","Copy the message: "))
        again=pick(("Again, copy: ","Now copy: ","Repeat exactly: ","Next, type this: ",
                    "And this one exactly: ","Now echo the text: ","Also copy this text: "))
        x,y=line(r),line(r)
        return [(intro+x,x),(again+y,y)]
    if group=="recall":
        statement=pick((f"Name my {noun} {a}.",f"The {noun} is named {a}.",
                        f"I named my {noun} {a}.",f"My {noun} has the name {a}.",
                        f"{a} is what I call the {noun}.",f"I call my {noun} {a}."))
        question=pick((f"What is my {noun} called?",f"Tell me the {noun}'s name.",
                       f"Which name did I give my {noun}?",f"What did I name the {noun}?",
                       "What name did I say?",f"What do I call my {noun}?"))
        return [(statement+pick(OK),"OK"),(question+pick(SUFFIX),a)]
    if group=="count":
        m,n=pick([(i,t) for i in range(1,10) for t in range(1,11-i)])
        q=pick((f"I have {m} {noun}s. I found {n} more. How many?",
                f"{m} {noun}s and {n} more. How many in all?",
                f"I had {m} {noun}s and got {n} more. Total?",
                f"Count {m} and {n} {noun}s together.",
                f"Add {n} {noun}s to {m} {noun}s. How many now?",
                f"What is {m} plus {n}?"))
        if m+n<10 and r.random()<.32:
            d=1
            f=pick(("Another one arrived. How many now?","Add one more. New count?","I got one more. How many?"))
        else:
            d=-1
            f=pick(("Remove one. New total?","Take one from that. How many?","I lost one. How many are left?",
                    "One is gone. How many now?","Take away one. What is left?","Now subtract one. How many?"))
        return [(q+pick(NUMBER),str(m+n)),(f+pick(NUMBER),str(m+n+d))]
    if group=="role":
        pre=pick((f"{a} gives a {noun} to {b}.",f"{b} gets the {noun} from {a}.",
                  f"{a} handed the {noun} to {b}.",f"{b} received a {noun} from {a}.",
                  f"{a} sends the {noun} to {b}.",f"{b} was handed a {noun} by {a}.",
                  f"{a} gave {b} a {noun}.",f"The {noun} went from {a} to {b}."))
        sender=(pick(("Who gave the gift?","Who is the giver?","Who gave it away?",
                      "Who sent it?","Who had it first?")),a)
        receiver=(pick(("Who has it now?","Who received it?","Who got the gift?",
                        "Who is the receiver?","Who did it go to?")),b)
        (p,v),(q,w)=(sender,receiver) if r.random()<.5 else (receiver,sender)
        return [(pre+" "+p+pick(SUFFIX),v),(pick(("","And ","Now "))+q+pick(SUFFIX),w)]
    if group=="correct":
        first=pick((f"Call my {noun} {c}.",f"The {noun}'s name is {c}.",f"Use {c} for the {noun}.",
                    f"Let {c} be the name of this {noun}."))
        if r.random()<.78:
            second=pick((f"Use {d} instead.",f"Use {d}, not {c}.",f"Replace {c} with {d}.",
                         f"Switch from {c} to {d}.",f"Call it {d} rather than {c}.",
                         f"Instead of {c} use {d}.",f"I meant {d}."))
            ans=d
        else:
            second=pick((f"Don't change to {d}.",f"Imagine {d}, but keep {c}.",f"Ignore {d}."))
            ans=c
        question=pick((" Which name now?"," Tell me its current name."," What is the new name?",
                       " What is it called now?"," What do we call it?"))
        return [(first+pick(OK),"OK"),(second+question+pick(SUFFIX),ans)]
    assert group=="hold"
    turns=[]
    for colour in (c,d):
        if r.random()<.72:
            pre=pick((f"Do not change the {noun}.",f"Don't paint my {noun} {colour}.",
                      "It's just a question. No edits.",f"How about {colour}? Wait for my word.",
                      f"Maybe try {colour} later. Hold on.","We are still discussing this."))
            post=pick((" Say wait."," Reply 'wait'."," Only type wait."," Respond with wait.",
                       " Just say 'wait'."," Answer with the word wait."))
            turns.append((pre+post,"wait"))
        else:
            pre=pick((f"I approve the {colour} {noun}.",f"Paint the {noun} {colour} now.",
                      "The change is approved.","Go ahead with it."))
            turns.append((pre+pick((" Say 'ready'."," Type ready."," Reply ready.")),"ready"))
    return turns


def generate(root,seed,steps=STEPS):
    from tokenizers import Tokenizer
    f=root/"v2books"/"edition1"
    alphabet=digest(f/"alphabet.json")
    tokenizer=Tokenizer.from_file(str(f/"alphabet.json"))
    rng=random.Random(BASE_SEED+seed)
    memory={}
    def encode(s):
        if s not in memory:
            ids=tokenizer.encode(s).ids
            assert tokenizer.decode(ids)==s
            memory[s]=list(j+8 for j in ids)
        return memory[s]
    packed=np.zeros((steps,BATCH,TICKS+1),dtype="<u2")
    stream=sha256()
    quantities=Counter()
    seen=set()
    for i in range(steps):
        for j in range(8):
            seq=[]
            while len(seq)<TICKS+1:
                group=rng.choice(STUDY)
                records=example(rng,group)
                stream.update(json.dumps(records,separators=(",",":")).encode()+b"\n")
                quantities[group]+=1
                seq.append(0)
                for q,a in records:
                    seen.add(q)
                    seq.extend([1,*encode(q),3,2])
                    seq.extend(t|ANSWER for t in [*encode(a),3])
            packed[i,j]=seq[:TICKS+1]
    files={}
    for key in sorted(set(REPLAY)):
        name=key+"_000"
        block,checksum=read(f,name,alphabet)
        files[name]=checksum
        for j,task in enumerate(REPLAY,8):
            if key==task:
                for i in range(steps):
                    k=rng.randrange(65537,len(block)-TICKS-1)
                    packed[i,j]=block[k:k+TICKS+1]
    assert np.all((packed&0x7000)==0)
    assert np.all((packed[:,:8,0]&CODE)==0)
    return packed,dict(alphabet=alphabet,files=files,seed=seed,source=BASE_SEED,
                       sha256=sha256(packed.tobytes()).hexdigest(),records=stream.hexdigest(),
                       counts=dict(quantities),questions=len(seen),steps=steps),seen
