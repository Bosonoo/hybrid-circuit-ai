"""Vary the surfaces of the same ordered WEFT lessons, leaving the facts unchanged."""
from pathlib import Path
import json
import random
import re
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))

from weft_cases import B,TURN,N,P,LENGTH,REGULAR,fields,labels,course as earlier
from book_train import signature,digest,store
from satchel_cases import QUESTIONS
from tidemark_cases import CHECKS
from weftr_exam import audit,held
import quarters_cases as q

# Keep actual evidence in the text. No form, question type or fact label for the reader.
INTRO=("","My notes. ","Our plan. ","A story idea. ","For the novel, ","In my tale, ",
       "Listen. ","Here's the start. ","Remember this. ","For later, ")
END=(""," That's the plan."," Let's keep it."," More later."," Got it?")
PARTS=(
  ("They go by {name}.","I chose {name} for the name.","Their name is {name}.","Call them {name}.",
   "I named them {name}.","I've called this character {name}.","Let's use the name {name}."),
  ("They work as a {job}.","The job is {job}.","They're a {job}.","I want a {job}.",
   "My hero is a {job}.","For work, they're a {job}.","They make a living as a {job}."),
  ("They own a {object}.","The object is a {object}.","Give them a {object}.","They have a {object}.",
   "They carry a {object}.","The thing they need is a {object}.","They lost a {object}."))
LEAD=(
    "A {job} {verb} a {object}. {byn}.",
    "There's a {object} for our {job}. {byn}.",
    "I picked a {job}. {byn}. They {plural} a {object}.",
    "Our {job} just found a {object}. {byn}.",
    "The {job} goes by {name}. They {plural} a {object}.",
    "A {job} {called} {name} {verb} a {object}.",
    "A {object} is important to a {job} {called} {name}.",
    "I thought of {name}, the {job}. They {plural} a {object}.",
    "Think of {name}, a {job} with a {object}.",
    "I want {name}, a {job}, to {plural} a {object}.",
    "{name} the {job} {verb} a {object}.",
    "{name} is a {job} and {verb} a {object}.",
    "{name} has been a {job} for years. They {plural} a {object}.",
    "The story of {name} is about a {job} who {verb} a {object}.",
    "This {job} is {name}. A {object} is the object.",
    "A {object} is the item for {name}, our {job}.",
    "I have a {object} and a {job} to write about. {byn}.",
    "{byn}. They {plural} a {object} and work as a {job}.",
    "Here's a {object}. It belongs to a {job} {called} {name}.",
    "Give {name} the {job} a {object}.",
    "The {object} goes to a {job}. {byn}.",
    "Remember {name}. My {job} {verb} a {object}.",
    "Our {job}, {name}, {verb} a {object}.",
    "I see {name} holding a {object}. They are a {job}.")
BY=("Let's name them {name}","Their name is {name}","Call this person {name}",
    "The name I have in mind is {name}","I want to call them {name}","I call my character {name}")
ACTION=(("owns","own"),("takes","take"),("wants","want"),("finds","find"),("needs","need"),
        ("carries","carry"),("keeps","keep"),("buys","buy"),("brings","bring"),("sees","see"),
        ("loses","lose"),("saves","save"),("picks","pick"),("gets","get"),("has","have"))
EDIT={
   "change":("Change the {key} to {value}.","The {key} is now {value}.",
       "New {key}. Use {value}.","Set the {key} to {value}.",
       "Use {value} for the {key}.","Replace the {key} by {value}.",
       "I choose {value} as the {key}.","I want the {key} changed to {value}.",
       "Go with {value} as the {key}.","Let's make the {key} be {value}.",
       "Update the {key}. Write {value}.","My {key} should be {value} now.",
       "I'd like to use {value} for the {key}.","Switch to {value} for the {key}."),
   "imagined":("What if we had {value} for the {key}?",
       "Imagine picking {value} as the {key}.","Pretend the {key} was {value}.",
       "What would it be like with {value} as the {key}?","Just suppose the {key} was {value}.",
       "If the {key} were {value}, would you be surprised?",
       "Consider an imaginary {key} of {value}.","Would putting {value} as the {key} be fun?",
       "Suppose I wanted the {key} to be {value}.","Let's just pretend I chose {value} for the {key}."),
   "discussion":("Let's talk about the {key} being {value}.",
       "I wondered about {value} for the {key}.","I mentioned {value} as the {key}.",
       "Should I use {value} as the {key}?","We discussed {value} as the {key}.",
       "Is the {key} better as {value}?","We talked about the {key} as {value}.",
       "What do you think of {value} for the {key}?","My other idea for the {key} was {value}.")}
LEADER={"change":("","I made a decision. ","An update. ","I've decided. ","One change. ","Correction. "),
        "imagined":("","In my imagination. ","A possibility. ","Just dreaming. ","Hypothetically, "),
        "discussion":("","In conversation today. ","Quick question. ","A thought. ","Just talking. ")}
TRAILER={"change":(""," Please."," It's final."," Do that now."," Remember it."),
         "imagined":(""," Just for now."," For a minute."," Only in that world."," As an experiment."),
         "discussion":(" Don't change it."," Leave the first one."," I'm keeping the original.",
                       " Keep it as it was."," No change."," Do nothing."," We shouldn't switch.")}
LABELS=(
    ("name","character's name","chosen name","person's name","main character's name","hero's name"),
    ("occupation","job","work","profession","line of work","trade"),
    ("object","item","thing","prop","thing they have","item I chose"))
ASK=("What's the {}?","What was the {}?","Which {} did I pick?",
     "Give the {}.","Tell me the {}.","Which {} is it?",
     "Can you recall the {}?","What is their {}?","What is the {} now?",
     "Which {}?","The {}, please.","I want the {} only.","Remind me of the {}.")
EXTRA=(
    ("Who is our lead?","Who is it about?","What did we call them?","How are they called?","What do you call the person?"),
    ("What do they do?","What do they do for work?","What is their job called?","How do they earn a living?"),
    ("What do they have?","What do they carry?","What do they own?","What should they hold?","What do they need?"))
TAIL=(""," Just one word."," No other words."," Only a word."," Say one word."," Just that word.",
      " Give me the word."," Please."," A single word, please.")


def cap(lead,part):
    if lead.endswith(", "):
        if part.startswith("I ") or part.startswith("I'") or not part[1:2].islower():
            return part
        return part[0].lower()+part[1:]
    return part


def opening(r,values):
    if r.randrange(5)==0:
        phrases=[r.choice(opts) for opts in PARTS]
        r.shuffle(phrases)
        sentence=" ".join(phrases)
    else:
        sentence=r.choice(LEAD).replace("{byn}",r.choice(BY))
    intro=r.choice(INTRO)
    v,p=r.choice(ACTION)
    return (intro+cap(intro,sentence)+r.choice(END)).format(**values,called=r.choice(("named","called")),verb=v,plural=p)


def wording(r,branch,key,change):
    b="change" if branch=="unrelated" else branch
    intro=r.choice(LEADER[b])
    sentence=r.choice(EDIT[b])
    return (intro+cap(intro,sentence)+r.choice(TRAILER[b])).format(key=key,value=change)


def question(r,key):
    j=q.KEYS.index(key)
    x=r.choice(ASK).format(r.choice(LABELS[j])) if r.randrange(5) else r.choice(EXTRA[j])
    return x+r.choice(TAIL)


def fitrow(r,row,teaches,blocked):
    i=1+int(row["delay"]<2)
    values=dict(zip(q.KEYS,teaches[0],strict=True))
    for _ in range(100):
        s=opening(r,values)
        c=wording(r,row["branch"],row["main"],row["alternative"])
        a=question(r,row["read"])
        if any(v in blocked for v in (s,c,a)):
            continue
        if not all(len(re.findall(r"\b"+re.escape(z)+r"\b",s))==1 for z in values.values()):
            continue
        if len(re.findall(r"\b"+re.escape(row["alternative"])+r"\b",c))!=1:
            continue
        # Preserve a leading space on all supervised words, as in the original.
        if s.startswith(values["name"]+" "):
            continue
        seq=list(row["before"])
        seq[0]=s
        seq[i]=c
        return dict(row,before=tuple(seq),ask=a)
    raise RuntimeError("No eligible combination")


def reserve():
    return {x for d in (*q.held(),*held()) for x in (*d["before"],d["ask"])}|set(CHECKS)|{
            v for group in QUESTIONS for v in group}


def course(seed):
    r=random.Random(557981+seed)
    blocked=reserve()
    for row,teaches in earlier(seed):
        yield (fitrow(r,row,teaches,blocked) if row["truth"] else row),teaches

def prepare(root,seed):
    folder=root/("v2weftrdata"+str(seed))
    folder.mkdir(exist_ok=True)
    inputs=q.alphabet(root)
    parent=root/("v2quartersdata"+str(seed))
    check=json.loads((parent/"settings.json").read_bytes())
    n=q.STEPS*B
    x=np.zeros((n,LENGTH),np.int32)
    pos=np.zeros((n,TURN,N+1),np.int32)
    pairs=np.zeros((n,TURN,N),np.uint8)
    answers=np.zeros((n,P),np.int32)
    requests=[]
    factual=[]
    for i,(row,t) in enumerate(course(seed)):
        seq,idx,enc=fields(inputs,row)
        marks,truth=labels(inputs,row,t,enc)
        x[i,:len(seq)]=seq
        pos[i]=idx
        pairs[i]=marks
        answers[i]=truth
        if row["truth"]:
            factual.append(row)
        else:
            requests.append(row["ask"])
    assert check["test"]==q.exam() and len(factual)==9600
    old=root/("v2weftdata"+str(seed))
    prior=json.loads((old/"settings.json").read_bytes())
    assert signature(requests)==prior["neutral"]
    original=np.load(old/"target.npy",allow_pickle=False)
    assert np.array_equal(original,answers),("different answers",len(np.argwhere(original!=answers)))
    original_pairs=np.load(old/"pairs.npy",allow_pickle=False)
    assert np.array_equal(original_pairs.sum(-1),pairs.sum(-1))
    oldx=np.load(old/"x.npy",allow_pickle=False)
    quiet=np.arange(len(x))%B>=q.BATCH
    assert np.array_equal(oldx[quiet],x[quiet])
    held_words={d["truth"] for d in (*q.held(),*held())}
    assert not held_words&{d["truth"] for d in factual}
    assert not reserve()&{w for d in factual for w in (*d["before"],d["ask"])}
    previous=list(q.lessons(seed))
    assert signature(previous)==check["course"]
    def choices(d):
        return [d[k] for k in ("main","branch","read","truth","old","alternative","delay")]+[
                 d["before"][1+int(d["delay"]>=2)]]
    assert list(map(choices,previous))==list(map(choices,factual))
    spans=lambda a:int((a>0).sum()+len(a))
    assert not set(requests)&{s["ask"] for s in q.held()}
    src=dict(x=x,pos=pos,pairs=pairs,target=answers)
    info=dict(seed=seed,engine=digest(Path(__file__)),parent=check["course"],
              training=signature(factual),new=audit(),reference=signature(prior),
              prompts=len({d["ask"] for d in factual}),opening=len({d["before"][0] for d in factual}),
              input_contacts=spans(x),former=spans(oldx),maximum=int((x>0).sum(1).max()+1),
              neutral=signature(requests),neutral_unique=len(set(requests)),truths=len(factual),
              cases=n,stream=check["sha256"],held=q.exam(),alphabet=check["alphabet"],
              batch=B,base=q.BATCH,turns=TURN,capacity=N,steps=q.STEPS,
              targets=int((answers!=0).sum()),changes=int(pairs.sum()))
    hashfiles={}
    for k,v in src.items():
        p=folder/(k+".npy")
        if p.exists():
            assert np.array_equal(np.load(p,allow_pickle=False),v)
        else:
            with p.open("xb") as w:
                np.save(w,v,allow_pickle=False)
        hashfiles[k]=digest(p)
    info["hashes"]=hashfiles
    p=folder/"settings.json"
    if p.exists():
        assert json.loads(p.read_bytes())==info
    else:
        store(p,info)
    print(seed,signature(info),info["changes"],info["targets"],info["prompts"],info["opening"],info["maximum"],info["former"],info["input_contacts"],flush=True)


if __name__=="__main__":
    for i in (1,2,3):
        prepare(Path(sys.argv[1]),i)
