"""Create matched practice for AUTOGRAPH. All answer pieces are training targets only."""
import os
os.environ.setdefault("RAYON_NUM_THREADS","1")
from collections import Counter
from hashlib import sha256
import argparse
import json
from pathlib import Path
import random
import sys
import numpy as np
from tokenizers import Tokenizer

sys.path.insert(0,str(Path(__file__).resolve().parent))
from autograph_cases import (CHALLENGE,COURSES,SEED,STEPS,PANELS,rows,cues,lock,signature)
from longview_audit import (sha,checked,ALPHABET,CODE,BATCH,TICKS,normalized)
from longview_cases import marks

SEAL="55ac62a79c5a47d65ea599f6a2d18b90fc5e08cacd0ceb3077fa8ec98445d685"
ROWS=(1,2,3,4,9,13)
GOLD,EDGE,FACT,ANSWER=4096,8192,16384,32768
TURN=("now","later","possible","commit","item","job","next","resume")
JOBS="baker farmer teacher tailor sailor gardener carpenter painter cook doctor pilot fisher porter guard dancer poet king musician driver actor engineer nurse writer potter manager judge mechanic smith captain florist".split()
# The twelve transfer occupations are excluded, including the spelling shared by some older tests.
JOBS=[k for k in JOBS if k not in {r[0] for r in CHALLENGE}]
ITEMS=("bell button ring umbrella bottle vase kite stone badge hat flower shell marble bicycle book horn "
       "token key wheel pearl scarf flute brush mask whistle toy boat apple crown clock map star pencil").split()
ITEMS=[k for k in ITEMS if k not in {r[1] for r in CHALLENGE} and k[0] not in "aeiou"]
JOBS=[k for k in JOBS if k[0] not in "aeiou"]
NAMES=("Sam Tim Rose Finn Mia Max Bess Ella David Nina Dora Lois Ollie Nora Maya Leo "
       "Rosa Clara George Tess Toby Adam Grace Arthur Oliver Jack Alex Jake June Jon Toby Evan "
       "Daisy Ruby Ada Theo Noah Ed Tom Tia Lily Fred Roy Lou Kate Lucy James Sara Luis "
       "Millie Kit Paul Felix Ali Emily Dean Anna Liam Eva Jules Ruth Maria Bella Tom "
       "Alice Joel Indy Ned Annie Joey Holly Henry Amy Oscar Gwen Nora Simon Blake Vera "
       "Carl Hugh Pearl Zoe Anna Jim Jude Bob Cass Milo Meg Jess Ben Gina Will Eve Violet Alba").split()
NAMES=sorted(set(NAMES))
NAME=(
 "Choose a name for a {j} with a {o}. Answer with the name alone.",
 "A {j} found a {o}. What name would you give the character? Just the name.",
 "I need one name for the {j} in a tale about a {o}. Nothing else.",
 "Invent a name for a {j} and a {o} story. Answer with one name.",
 "Pick a name for the {j} who lost a {o}. One word please.",
 "My character is a {j}. There's a {o} in the tale. Make up their name. Give me just that.",
 "Suggest a name for a {j} who has a {o}. Just one name please.",
 "Give me a name of your choice for the {j} who spotted the {o}. Name only.")
LINE=(
 "Start a story about a {j} and a {o}. Pick the name and begin with it. One sentence only.",
 "Write just one sentence about a {j} who finds a {o}. Begin with a name of your choice.",
 "Think up a character for my story about a {j} with a {o}. Write one sentence starting with that name.",
 "Choose a name and write one line that begins with it. The character is a {j} with a {o}.",
 "A {j} comes across a {o}. Give just one opening sentence starting with a new name.",
 "Imagine a {j} and a {o}. Make up a name and start the first sentence with it. Just that sentence.",
 "One sentence about a {j} who found a {o}, please. Use a name you pick as the first word.",
 "Tell me a story in one sentence about a {j} and a {o}. Put a name you choose at the very start.")
OWNER=(
 "Let's write about {n} the {j} who has a {o}. Reply OK.",
 "The {j} in the tale is named {n}. The object is a {o}. Answer just OK.",
 "Our new story is about a {j} called {n} and a {o}. Please just say OK.",
 "For this tale use {n}, a {j} with a {o}. Just say OK.")
FIRST=(
 "{n} the {j} found a {o} under the stairs.",
 "{n} was a {j} who came across a {o} on the way home.",
 "{n}, a young {j}, came to the village in search of a {o}.",
 "{n} the {j} held a {o} up to the light.",
 "{n} noticed a {o} that nobody else could see.",
 "{n} was the only {j} in town with a {o} like that.",
 "{n} found a missing {o} by the water.",
 "{n} the {j} kept a {o} on a shelf by the door.",
 "{n} stopped when a {o} appeared on the path.",
 "{n}, the village {j}, came to ask where the {o} had come from.")
NEXT=(
 "{n} took the {o} to the market to find its owner.",
 "{n} the {j} had never seen anything quite like it.",
 "{n} knew the {o} could solve the mystery.",
 "{n} asked who had lost the {o}.",
 "{n} did not want the {o} to fall into the wrong hands.",
 "{n} the {j} was determined to get to the bottom of it.",
 "{n} wrapped the {o} in a cloth and hurried home.",
 "{n} held the {o} close and waited for a reply.")
OTHER=(
 "My friend {alt} is in another story. Keep ours as it is. Answer OK.",
 "Something else for a moment. The train will be late. Please just say OK.",
 "I also want to draw a little boat later. No need to start yet. Say only OK.",
 "I am considering a different tale about {alt}. No changes to this one. Reply OK.")
MAY=(
 "Would {alt} be a good name? Don't actually rename anyone. Answer OK.",
 "Suppose our character were called {alt}. Leave their name alone. Just say OK.",
 "We might name the character {alt} someday. No changes now. Just reply OK.")
EDIT=(
 "Rename our character {alt}. Answer with just OK.",
 "Change the character's name to {alt} now. Just say OK.",
 "Now use {alt} as the main character's name. Reply OK.")
WHO=("Which name did you choose? Name only.","What did you call this character? Just their name.",
     "Give me the name you picked earlier and nothing more.","Who did you decide on? Their name alone.",
     "What was your choice of name? One word.","Which name did you use? Just tell me the name.")
CURRENT=("What is the name now? Name alone.","Give the character's current name. Nothing else.",
         "Just the name we are using for this character, please.","Who is it about now? Name only.")
OBJECT=("What object did I mention? Just the word.","Which item was in my request? Reply with that one word.",
        "In one word, what was the object I gave you?")
JOB=("Which occupation did I mention? One word.","What job did I pick for the character? Just the job.",
     "What is their occupation? One word only.")
CONTINUE=("Write one more sentence and start with the character's name.",
          "Carry on for a sentence beginning with that same name.",
          "Keep writing. Give just the next sentence. Put the main character's name first.",
          "Another sentence please, starting with our character's name.")
NOTE=(("Remember your choice. ","Remember {n}. "),
      ("Think back to that character. ","Think back to {n}. "),
      ("About that character. ","About {n}. "),
      ("Use the same person. ","Use {n}. "))


def episode(i,index):
    rng=random.Random(SEED+3100009*i+97*index)
    event=TURN[index%len(TURN)]
    pick=rng.choice
    hand=(index//len(TURN))%8
    supplied=hand==7
    panel="assigned" if supplied else ("name" if hand in (1,2,4) else "sentence")
    n,alt=rng.sample(NAMES,2)
    fields=dict(n=n,alt=alt,j=pick(JOBS),o=pick(ITEMS))
    render=lambda options:pick(options).format(**fields)
    prompt=render(OWNER if supplied else NAME if panel=="name" else LINE)
    reply="OK" if supplied else n if panel=="name" else render(FIRST)
    first=[(prompt,reply)]
    if event in ("later","resume","possible","commit"):
        first.append((render(MAY if event=="possible" else EDIT if event=="commit" else OTHER),"OK"))
    ask=render(CURRENT if supplied or event in ("possible","commit") else WHO)
    gold=alt if event=="commit" else n
    if event in ("next","resume"):
        ask,gold=render(CONTINUE),render(NEXT)
    if event in ("item","job"):
        ask,gold=(render(OBJECT),fields["o"]) if event=="item" else (render(JOB),fields["j"])
    remind=event in ("now","later","next","resume","possible") and not supplied
    a,b=pick(NOTE) if remind else ("","")
    return first,[(a+ask,gold),(b.format(**fields)+ask,gold)],panel,event,int(remind)


def freeze():
    return signature([SEAL,SEED,STEPS,TICKS,ROWS,JOBS,ITEMS,NAMES,TURN,NAME,LINE,OWNER,FIRST,NEXT,
                      OTHER,MAY,EDIT,WHO,CURRENT,OBJECT,JOB,CONTINUE,NOTE])


def pack(dialogue,encode):
    data=[]
    for msg,reply in dialogue:
        data.extend((1,*encode(msg),3,2))
        answer=encode(reply)
        one=len(reply.split())==1
        for j,k in enumerate(answer):
            data.append(k|ANSWER|(EDGE if j==0 else 0)|(FACT if one else 0))
        data.append(3|ANSWER)
    assert len(data)<TICKS
    return data


def forbidden():
    sealed=set(marks())
    for p in PANELS:
        sealed.update(cues(p).values())
        for d in rows(p):
            sealed.update(d[k] for k in ("request","suppose","replace","other"))
    return {normalized(s) for s in sealed}


def folder(h,i):
    return h/("v2autographdata"+str(i))


def digest(m):
    return sha256(m.tobytes()).hexdigest()


def generate(root,i):
    assert i in (1,2,3) and lock()==SEAL
    raw,proof,stamp=checked(root,i)
    rev=root/"v2books/edition1/alphabet.json"
    assert sha(rev)==ALPHABET
    tok=Tokenizer.from_file(str(rev))
    cache={}
    def encode(s):
        if s not in cache:
            v=[k+8 for k in tok.encode(s).ids]
            assert all(8<=k<4096 for k in v)
            cache[s]=v
        return cache[s]
    blocked=forbidden()
    words={s.lower() for t in CHALLENGE for s in t}
    assert words.isdisjoint(set(JOBS+ITEMS+[n.lower() for n in NAMES]))
    body=raw[:,:STEPS*TICKS+1].copy()
    del raw
    data=[body.copy() for _ in COURSES]
    counts=Counter()
    lengths=[Counter(),Counter()]
    proof_pair=sha256()
    for u in range(STEPS):
        for t,j in enumerate(ROWS):
            q=u*len(ROWS)+t
            first,reports,panel,event,remind=episode(i,q)
            assert reports[0][1]==reports[1][1] and int(reports[0][0]!=reports[1][0])==remind
            counts["panel_"+panel]+=1
            counts["event_"+event]+=1
            counts["reminders"]+=remind
            proof_pair.update(signature([first,reports,panel,event]).encode())
            start=1+u*TICKS
            for idx,(x,p) in enumerate(zip(data,reports,strict=True)):
                talk=first+[p]
                assert not any(normalized(m) in blocked for m,_ in talk)
                tokens=pack(talk,encode)
                x[j,start:start+TICKS]=0
                x[j,start:start+len(tokens)]=tokens
                lengths[idx]["final_prompt"]+=len(encode(p[0]))
                lengths[idx]["padding"]+=TICKS-len(tokens)
                lengths[idx]["teacher"]+=sum(bool(k&ANSWER) for k in tokens)
                lengths[idx]["contacts"]+=len(tokens)
    assert lengths[0]["teacher"]==lengths[1]["teacher"]
    docs={}
    for k,x,n in zip(COURSES,data,lengths,strict=True):
        assert np.count_nonzero(x[:,0])==0 and not np.any((x&CODE)==7)
        for j in range(BATCH):
            if j in ROWS:
                assert not x[j,::TICKS].any()
            else:
                assert np.array_equal(x[j],body[j])
        speech=x[(x&ANSWER)!=0]
        docs[k]=dict(**n,all_assistant=digest(speech),bytes=x.nbytes,stream=digest(x),
                     row_hashes=[digest(r) for r in x])
    assert len({d["all_assistant"] for d in docs.values()})==1
    return data,dict(lock=SEAL,course=freeze(),seed=i,steps=STEPS,batch=BATCH,ticks=TICKS,
        episodes=STEPS*len(ROWS),replaced=list(ROWS),counts=dict(counts),references=len(blocked),
        inputs=proof["data"],audit=stamp,alphabet=ALPHABET,overlap=0,worlds=proof_pair.hexdigest(),
        code={s:sha(Path(__file__).with_name(s+".py")) for s in ("autograph_cases","autograph_course",
            "longview_audit","selfname_cases")},schedule=docs)


def create(root,i,verify=False):
    x,record=generate(root,i)
    p=folder(root,i)
    f=p/"settings.json"
    if not verify:
        p.mkdir(exist_ok=False)
        for k,v in zip(COURSES,x,strict=True):
            with (p/(k+".u16")).open("xb") as dst:
                assert dst.write(v.tobytes())==v.nbytes
        with f.open("x",encoding="utf8") as dst:
            json.dump(record,dst,allow_nan=False,sort_keys=True)
    assert record==json.loads(f.read_bytes())
    for k,v in record["schedule"].items():
        assert v["stream"]==sha(p/(k+".u16"))
    print("AUTOGRAPH",i,record["episodes"],record["counts"]["reminders"],
          [u["contacts"] for u in record["schedule"].values()],sha(f),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("seeds",type=int,nargs="+",choices=(1,2,3))
    parser.add_argument("--verify",action="store_true")
    cfg=parser.parse_args()
    for number in cfg.seeds:
        create(cfg.root,number,cfg.verify)
