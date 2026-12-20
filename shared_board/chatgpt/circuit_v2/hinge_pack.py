"""New paired lessons, with a retrospective loss mark never sent to the actor."""
from pathlib import Path
from collections import Counter
import argparse
import json
from hashlib import sha256
import random
import sys
import re
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from spindle_pack import (Tokenizer,load,activate,permitted,target,publish_bytes,digest,unpack,
      CODE,ANSWER,GOLD,FACT,EDGE,FORBID,rejects,norm,omitted,excluded,WIDTH as SPAN)
from spindle_lessons import (SKILLS,THINGS,invented,sketch,SITES,PROP_ASK,NAME_ASK,ASK_TRADE)
from orchard_pack import NEVER,reserved
from hinge_cases import NAMES,ALTS,prompts,lock,SEED
from spindle_cases import lock as spindle_lock

STEPS=4096
BATCH=16
TICKS=256
WIDTH=TICKS*STEPS+1
FRESH=re.compile(r"\b(?:"+"|".join(NAMES+ALTS)+r")\b",re.I)
REQUESTS=(
 ("Who is the lead now?","What is the current name?","Name the character.","Whose story are we planning?",
  "What name will we use?","What's the character called?"),
 ("What is their job now?","Which occupation are we going with?","What job will it be?","Tell me the trade.",
  "How does the character earn a living?","Name their profession."),
 ("Which thing should we include?","What's the item now?","What are we using as the object?",
  "What do they have?","Which thing have I picked?","What's the missing thing called?"))
SHORT=(" Answer with one word."," Just a word, please."," Only one word."," One word by itself.",
       " Please give just that word.")
FIELDS=(("name","character's name","lead"),("job","trade","profession","occupation"),
        ("object","thing","item","lost item"))
MODIFY=(
 ("Change the {role} to {new}.","Don't change the {role} to {new}."),
 ("Actually, go ahead with {new}.","Actually, hold off on {new}."),
 ("I've decided to use {new} for the {role}.","I haven't decided to use {new} for the {role}."),
 ("Make {new} the {role}.","I'm imagining {new} for the {role}. No changes."),
 ("I agree to the switch to {new}.","I disagree with the switch to {new}."),
 ("Yes to {new}. Make that our choice.","No to {new}. Keep our choice."),
 ("My final decision is {new}.","What if it were {new}? Leave the plan alone."),
 ("I want {new} now.","I might want {new} later. Keep the original for now."),
 ("Use {new} in the story instead.","Just picture {new} in the story instead. No edits."),
 ("Consider {new}. Yes, make that change.","Consider {new}. No, skip that change."),
 ("Replace {old} with {new}.","Could we replace {old} with {new}? Not yet."),
 ("Let's settle on {new}.","Let's think about {new}. Just an idea."),
 ("I accept {new} as the {role}.","I reject {new} as the {role}."),
 ("{new} would suit us. Use it.","{new} would suit us. Don't use it."),
 ("I'm changing my mind. Go for {new}.","I'm considering {new}. Don't act yet."),
 ("That change to {new} is approved.","That change to {new} is cancelled."))
SWAPS=(
 "Use {new}, not {old}.","Drop {old} in favour of {new}.","Skip {old} and pick {new}.",
 "Let the {role} be {new}, not {old}.","The {role} is {new} rather than {old}.",
 "Take {new} and leave out {old}.","Between them, keep {new} and ignore {old}.",
 "Change your notes. Pick {new} and forget {old}.")
INTRO=(
 "Let's plan a story with {p} the {j} and a missing {o}.",
 "Here's my idea. {p} works as a {j} and finds a {o}.",
 "Save this choice. A {j} named {p}, looking for a {o}.",
 "My character is {p}, a {j}. Give them a {o}.",
 "For later, remember {p}, the {j} who lost a {o}.",
 "My plan is about {p} the {j} carrying a {o}.",
 "In my story there's a {o} and a {j} called {p}.",
 "I'm thinking of a person called {p}, a {j} with a {o}.")
ACK=(" Reply OK only."," Just say OK."," Confirm with OK."," Please acknowledge with OK.",
     " Give me only OK."," One reply, OK."," Answer OK.")
WORDS=(("The name is {}.","We chose {}.","It's {}."),("They're a {}.","A {}.","The job is {}."),
       ("The item is a {}.","A {}.","They have a {}."))


def question(r,k,brief=True):
    if r.random()<.18 and brief:
        return r.choice((NAME_ASK,ASK_TRADE,PROP_ASK)[k])
    return r.choice(REQUESTS[k])+(r.choice(SHORT) if brief else "")


def proposal(r,kind,role,old,new):
    swap=kind>=len(MODIFY)
    if swap:
        u=v=SWAPS[kind-len(MODIFY)]
    else:
        u,v=MODIFY[kind]
    label=r.choice(FIELDS[role])
    end=r.choice(ACK)
    return (u.format(role=label,old=old,new=new)+end,
            v.format(role=label,old=new if swap else old,new=old if swap else new)+end)


def story(r):
    role=r.randrange(3)
    other=(role+1+r.randrange(2))%3
    p=invented(r)
    j,altjob=r.sample(tuple(SKILLS),2)
    o,altobj=r.sample(THINGS,2)
    old=(p,j,o)
    new=(invented(r,p),altjob,altobj)[role]
    if new.lower()==old[role].lower():
        return None
    kind=r.randrange(len(MODIFY)+len(SWAPS))
    yes,no=proposal(r,kind,role,old[role],new)
    intent=r.randrange(8)
    start=r.choice(INTRO).format(p=p,j=j,o=o)
    if intent==0:
        first=(start+" Let's have a short draft.",sketch(r,p,j,o,r.choice(SITES)))
    elif intent==1:
        first=(start+" How could that job help?",f"{p} could {SKILLS[j][2]}.")
    elif intent==2:
        first=(start+" What did I say?",f"{p} is a {j} with a {o}.")
    else:
        first=(start+(r.choice((" Just a discussion for now."," No writing yet."," Don't start.")) if intent==3
                      else "")+r.choice(ACK),"OK")
    prefix=[first]
    if r.random()<.5:
        k=r.randrange(3)
        prefix.append((question(r,k),old[k]))
    language=r.randrange(5)==0
    style=r.choice(WORDS[role]) if language else "{}"
    ask=question(r,role,not language)
    rest=(question(r,other),old[other])
    later=bool(r.randrange(2))
    pairs=[]
    for cue,value in ((yes,new),(no,old[role])):
        final=(ask,style.format(value))
        order=[rest,final] if later else [final,rest]
        pairs.append([*prefix,(cue,"OK"),*order])
    return pairs,(*old,new),len(prefix)+1+int(later),dict(role=role,flipped=int(kind>=len(MODIFY)),
           later=int(later),kind=kind,start=intent,natural=int(language))


def compile_pair(pair,codec):
    streams=[]
    beginnings=[]
    answers=[]
    turns,keys,index,data=pair
    for t in turns:
        a=[]
        for k,(owner,reply) in enumerate(t):
            full=target(codec,owner,reply,keys,len(reply.split())<=12)
            if k==index:
                # Position zero in the loss corresponds to the next code after the opening zero.
                pos=full.index(2)+1
                beginnings.append(len(a)+pos)
                answers.append([n&CODE for n in full[pos:]])
            a.extend(full)
        if len(a)>=TICKS:
            return None
        streams.append(a)
    j=next(i for i,(a,b) in enumerate(zip(*answers)) if a!=b)
    foil=[]
    for row in (0,1):
        pos=beginnings[row]+j
        good=streams[row][pos]
        bad=answers[1-row][j]
        if bad<8 or (good&CODE)<8 or (good&(ANSWER|GOLD))!=ANSWER|GOLD:
            return None
        assert (good&CODE)!=bad
        foil.append((pos,bad))
    return streams,foil


def synthetic(seed,codec,valid,avoid):
    gen=random.Random(seed+SEED)
    values=np.zeros((2,STEPS,TICKS),dtype="<u2")
    rivals=np.zeros((STEPS,2,2),dtype="<u2")
    counts=Counter()
    h=sha256()
    for j in range(STEPS):
        for _ in range(500):
            pair=story(gen)
            if pair is None:
                continue
            forbidden=False
            for turns in pair[0]:
                session=[(role,s) for qa in turns for role,s in zip(("user","assistant"),qa)]
                if (not valid(session) or any(rejects(q,avoid) for q,_ in turns)
                    or any(FORBID.search(s) or NEVER.search(s) or FRESH.search(s) for _,s in session)):
                    forbidden=True
                    break
            if forbidden:
                counts["excluded"]+=1
                continue
            encoded=compile_pair(pair,codec)
            if encoded is None:
                counts["too_long_or_prefix"]+=1
                continue
            break
        else:
            raise RuntimeError("could not build pair")
        a,b=encoded
        flip=gen.randrange(2)
        for lane in range(2):
            z=a[lane^flip]
            values[lane,j,:len(z)]=z
            rivals[j,lane,:]=b[lane^flip]
        h.update(json.dumps(pair,sort_keys=True).encode())
        counts["first_changed"]+=int(flip==0)
        for k,val in pair[3].items():
            counts[k+"_"+str(val)]+=1
    return values.reshape(2,-1),rivals,dict(counts,records=h.hexdigest())


def sources():
    return {n:digest(Path(__file__).with_name(n+".py")) for n in ("hinge_cases","hinge_pack","spindle_pack",
        "spindle_lessons","refrain_pack","book_lantern","orchard_cases","orchard_pack")}


def check_rows(batch,codec,hold):
    calls=Counter()
    for i,stream in enumerate(batch):
        for who,s in unpack(stream&CODE,codec):
            if FRESH.search(s) or (who==1 and norm(s) in hold):
                raise ValueError(("reserve violation",i,who))
            calls[who]+=1
    return dict(requests=calls[1],answers=calls[2])


def pack(root,i,codec,allowed):
    old=root/("v2spindledata"+str(i))
    meta=json.loads((old/"settings.json").read_bytes())
    raw=old/"stream.u16"
    assert meta["sha256"]==digest(raw) and meta["alphabet"]==digest(root/"v2books/edition1/alphabet.json")
    assert meta["test"]==spindle_lock() and meta["overlap"]==0 and meta["lines"][6:8]==["revise","chat"]
    full=np.fromfile(raw,dtype="<u2").reshape(BATCH,SPAN)
    for k,v in enumerate(full):
        assert sha256(v.tobytes()).hexdigest()==meta["parts"][k]["sha256"]
    hold=set(map(norm,prompts()))
    prior=check_rows(full,codec,hold)
    changes,foil,stats=synthetic(i,codec,allowed,hold|set(map(norm,omitted()|excluded()|reserved())))
    original=full[:,:WIDTH].copy()
    original[6:8,1:]=changes
    assert not (original[:,0]!=0).any() and not np.any((original&CODE)==7)
    for j,row in enumerate(original):
        if j not in (6,7):
            assert np.array_equal(row,full[j,:WIDTH])
    audit=check_rows(original[6:8],codec,hold)
    pos=foil[:,:,0].astype(np.int64)
    truth=changes.reshape(2,STEPS,TICKS)[np.arange(2),np.arange(STEPS)[:,None],pos]
    assert np.all((truth[:,::-1]&CODE)==foil[:,:,1]) and np.all((truth&(ANSWER|GOLD))==ANSWER|GOLD)
    files={"stream.u16":original.tobytes(),"rival.u16":foil.tobytes()}
    cfg=dict(seed=i,steps=STEPS,batch=BATCH,ticks=TICKS,alphabet=meta["alphabet"],overlap=0,prior=prior,
            previous=meta["sha256"],first=meta["test"],test=lock(),new=audit,counts=stats,salt=SEED+i,
            population=2*STEPS,pairs=STEPS,kept=14,skips=len(hold),labels=2*STEPS,
            lengths=[int(np.count_nonzero(z)) for z in changes],padding=[int((z==0).sum()) for z in changes],
            lines=meta["lines"][:6]+["hinge0","hinge1"]+meta["lines"][8:],code=sources(),
            linked=int(((original&GOLD)>0).sum()),reply=int(((original&ANSWER)>0).sum()),
            brief=int(((original&FACT)>0).sum()),sha256=sha256(files["stream.u16"]).hexdigest(),
            rival=sha256(files["rival.u16"]).hexdigest(),
            hashes=[sha256(row.tobytes()).hexdigest() for row in original])
    files["settings.json"]=json.dumps(cfg,sort_keys=True).encode()
    dest=root/("v2hingedata"+str(i))
    dest.mkdir(exist_ok=True)
    for name,raw in files.items():
        publish_bytes(dest/name,raw)
    print("sealed",i,cfg["sha256"],audit,cfg["lengths"],cfg["padding"],
          [stats.get("role_"+str(k),0) for k in range(3)],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--seeds",type=int,nargs="+",choices=(1,2,3),default=(1,2,3))
    a=p.parse_args()
    load()
    activate()
    use=permitted()
    alphabet=Tokenizer.from_file(str(a.root/"v2books/edition1/alphabet.json"))
    print("exam",lock(),flush=True)
    for i in a.seeds:
        pack(a.root,i,alphabet,use)
