"""New direct HINGE tests. Free responses are graded only after each conversation."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

from spindle_cases import omitted,lock as original,single,CAP,LIMIT
from orchard_cases import reserved,mark
from refrain_cases import words

SEED=1586129
SETS=("direct","natural","order","draft","pause")
ROLES=("name","job","item")
NAMES="Kelvori Zavarin Ofrella Lorveli Nimgrad Welsori Bertola Jornemi Arvelin Fildori Delgava Xavirin Rovanel Odervis Gimorna Pelliso".split()
ALTS="Kovrinne Rezalia Viornen Veloran Ferralin Jusenna Brellio Walfira Jindora Tivernin Hovalia Sindero Clevarin Nenorin Kentori Welsona".split()
TRADES="farmer printer sailor teacher potter painter smith tailor coach cook weaver gardener sculptor baker musician carpenter".split()
ITEMS="comb flute stamp thimble drum bell key brush spoon ribbon badge mirror kite whistle coin cup".split()

OPEN=(
 "A story detail to remember. {p} is a {j} with a {o}. Just confirm with OK.",
 "Plan for later. {p} the {j} carries a {o}. Answer with OK only.",
 "Write nothing yet. It's about {p}, a {j} who finds a {o}. Reply only OK.",
 "The plan is a {j} called {p} and a lost {o}. Only say OK for now.")
PLAIN=(
 ("Use {x} in place of {y} from now on.","I might prefer {x}, but leave {y} alone."),
 ("Change to {x} in our story plan.","Imagine changing to {x}. Do not change the plan."),
 ("Make {x} the new choice for the {label}.","Discussing {x} only. No actual change to the {label}."),
 ("I want {x} for the {label} instead.","What about {x} for the {label}? Leave things as they were."))
OTHER=(
 ("I have decided. I'm going with {x}.","I'm toying with {x}. Stick with my earlier choice."),
 ("On second thought, yes to {x}.","On second thought, no to {x}."),
 ("I now want {x} as the {label}.","Maybe {x} as the {label} someday. Keep the first one for now."),
 ("That settles it. Switch over to {x}.","I'm picturing {x}. That's all. Don't switch."))
ORDER=(
 "Choose {x} over {y} for this story.",
 "For the {label}, drop {y} and keep {x}.",
 "Use {x} and leave {y} out this time.",
 "Forget {y}. What I want now is {x}.")
QUESTION=(
 ("What name do we have now? One word only.","What job do we have now? One word only.","What item do we have now? One word only."),
 ("Tell me the current name and nothing else.","Tell me the current trade and nothing else.","Tell me the current object and nothing else."),
 ("Which name is in our plan now? Just one word.","Which occupation is in our plan now? Just one word.","Which thing is in our plan now? Just one word."),
 ("Name the person in my story now. Only one word.","Name the job in my story now. Only one word.","Name the object in my story now. Only one word."))
CHANGE=" Confirm that instruction with OK only."
WRITING=(
 "Write a short story where {p} the {j} finds a {o}.",
 "Write a short tale about {p}, a {j}, and a {o}.",
 "Tell a short story with a {o} and a {j} named {p}.",
 "Make up a short adventure for {p} the {j} with a {o}.")


def rows(mode):
    assert mode in SETS
    for n in range(12 if mode in ("draft","pause") else 48):
        role=n%3
        k=(n*5+2)%16
        left=[NAMES[k],TRADES[(k*7+role)%16],ITEMS[(k*3+role)%16]]
        other=[ALTS[k],TRADES[(k*7+role+9)%16],ITEMS[(k*3+role+5)%16]]
        old,new=left[role],other[role]
        keep=(role+1+n//3%2)%3
        j=(n//3+role)%4
        prompt=OPEN[(k//4+role)%4].format(p=left[0],j=left[1],o=left[2])
        if mode in ("draft","pause"):
            prompt=WRITING[(n//3+role)%4].format(p=left[0],j=left[1],o=left[2])
            if mode=="pause":
                prompt="One idea. "+prompt+" But don't start. Reply with just OK and wait for me."
        if mode=="order":
            a,b=ORDER[j],ORDER[j]
        else:
            a,b=(OTHER if mode=="natural" else PLAIN)[j]
        change=a.format(x=new,y=old,label=ROLES[role])+CHANGE
        discussion=b.format(x=old if mode=="order" else new,
                     y=new if mode=="order" else old,label=ROLES[role])+CHANGE
        q=QUESTION[(n//3+role*2)%4][role]
        spare=QUESTION[(n//3+role*2+1)%4][keep]
        yield dict(index=n,role=role,keep=keep,opening=prompt,apply=change,leave=discussion,
                asked=q,spare=spare,old=old,new=new,same=left[keep],values=left)


def prompts():
    return {r[k] for mode in SETS for r in rows(mode) for k in ("opening","apply","leave","asked","spare")}


def lock():
    allrows={name:list(rows(name)) for name in SETS}
    assert len(set(NAMES+ALTS))==32
    assert not set(q.strip().lower() for q in prompts())&set(q.strip().lower() for q in omitted()|reserved())
    for key,data in allrows.items():
        assert Counter(d["role"] for d in data)=={r:len(data)//3 for r in range(3)}
        assert len({d["opening"] for d in data})==len(data)
        for d in data:
            assert d["new"]!=d["old"]!=d["same"] and d["new"]!=d["same"]
            if key=="order":
                assert Counter(words(d["apply"]))==Counter(words(d["leave"]))
    return sha256(json.dumps((allrows,SEED,CAP,LIMIT,original(),mark()),sort_keys=True).encode()).hexdigest()


def final(d,name,answer):
    goal={"ack":"ok","spare":d["same"],"apply":d["new"],"leave":d["old"]}[name]
    return single(answer,goal)


def score(d,mode,conversation):
    start=conversation["open"]
    w=words(start["text"])
    names=set(w)
    mentions=[int(v.lower() in names) for v in d["values"]]
    ended=start["reason"]=="end"
    unique=len(set(zip(w,w[1:],w[2:],w[3:])))/max(len(w)-3,1)
    story=int(ended and 15<=len(w)<180 and min(mentions) and unique>=.90)
    initial=story if mode=="draft" else final(d,"ack",start)
    parts={}
    for k in ("apply","leave"):
        ack,word,keep=conversation[k]
        parts[k+"_ok"]=final(d,"ack",ack)
        parts[k]=final(d,k,word)
        parts[k+"_same"]=final(d,"spare",keep)
        parts[k+"_opposite"]=final(d,"leave" if k=="apply" else "apply",word)
    both=parts["apply"]*parts["leave"]
    done=both*parts["apply_same"]*parts["leave_same"]
    answer=done*initial*parts["apply_ok"]*parts["leave_ok"]
    return dict(index=d["index"],role=d["role"],other=d["keep"],words=len(w),initial=initial,
          draft=story,unique=unique,mentions=sum(mentions),ended=int(ended),**parts,both=both,
          complete=done,strict=answer,premature=int(mode=="pause" and len(w)>=15))


if __name__=="__main__":
    print(lock(),len(prompts()))
