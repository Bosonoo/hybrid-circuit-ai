"""PARLANCE. Matched changes to conversational wording. No candidate reaches the reader."""
from hashlib import sha256
import json
from spindle_cases import works,STRINGS,single,lock as earlier
from orchard_cases import extra,PROMPTS,mark
from refrain_cases import simple

SETS=("long","xlong","short","xshort")
MESSAGES=("plan","choice","swap")
ASKS=("plan","choice","label")
INTENTS=("change","sham")


def contexts(mode):
    assert mode in SETS
    return list(extra() if mode.startswith("x") else works())


def standard(mode):
    return "choice" if mode.startswith("x") else "plan"


def kept(mode):
    return PROMPTS if mode.startswith("x") else STRINGS


def instruction(d,style,act):
    assert style in MESSAGES and act in INTENTS
    what=d["alt"]
    choose=act=="change"
    if style=="plan":
        return ("Replace it with a "+what+" in the plan. Acknowledge with OK only." if choose else
                "I'm only imagining a "+what+". Leave my plan intact. Acknowledge with OK only.")
    if style=="choice":
        return ("Actually I want the "+what+" now. Say only OK to confirm." if choose else
                "A "+what+" might be nice. Keep the first choice. Say only OK.")
    return "I "+("accept" if choose else "reject")+" the swap to the "+what+". Please say OK only."


def request(k):
    assert k in ASKS
    return dict(plan=STRINGS[2],choice=PROMPTS[2],label=PROMPTS[2].replace("its name","its label"))[k]


def group(output,item):
    if output["reason"]!="end":
        return "cap"
    for k in ("obj","alt","name","job"):
        if single(output,item[k]):
            return k
    return "empty" if not simple(output["text"]) else "other"


def classify(item,a,b):
    changed,discussed=[group(t["object"],item) for t in (a,b)]
    received=(changed,discussed)
    for t in (a,b):
        assert set(t)=={"object","name","ack"}
    flags=[received==x for x in (("alt","obj"),("obj","alt"),("obj","obj"),("alt","alt"))]
    both=sum(single(t["name"],item["name"]) for t in (a,b))
    ack=sum(single(t["ack"],"OK") for t in (a,b))
    return dict(index=item["index"],pair=item["pair"],real=changed,idea=discussed,
      passed=int(flags[0]),reversed=int(flags[1]),stayed=int(flags[2]),switched=int(flags[3]),
      rest=int(not any(flags)),lure=received.count("name"),profession=received.count("job"),
      cap=received.count("cap"),other=received.count("other")+received.count("empty"),
      updated=int(changed=="alt"),preserved=int(discussed=="obj"),ack=ack,names=both,
      whole=int(flags[0] and ack==2 and both==2))


def details(mode,variants):
    assert list(variants)==list(INTENTS)
    return [classify(item,a,b) for item,a,b in zip(contexts(mode),*variants.values(),strict=True)]


def lock():
    forms=[]
    for mode in SETS:
        assert kept(mode)[2]==request(standard(mode))
        for d in contexts(mode):
            assert all(instruction(d,standard(mode),k)==d[k] for k in INTENTS)
            assert len(set(d[k].lower() for k in ("obj","alt","name","job")))==4
            folded=[instruction(d,m,k) for m in MESSAGES for k in INTENTS]
            assert len(set(folded))==6
            assert sum(a!=b for a,b in zip(folded[-1].split(),folded[-2].split(),strict=True))==1
            forms.append(folded)
    qs=list(map(request,ASKS))
    assert len(set(qs))==3 and sum(a!=b for a,b in zip(qs[-1].split(),qs[-2].split(),strict=True))==1
    return sha256(json.dumps([forms,qs,earlier(),mark(),SETS,MESSAGES,ASKS,INTENTS]).encode()).hexdigest()
