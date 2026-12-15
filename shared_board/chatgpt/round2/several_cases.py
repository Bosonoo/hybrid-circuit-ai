"""V2 held cases. No training script imports this file."""
from itertools import permutations
from pathlib import Path
import hashlib
import json
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from several_words import (START,WITNESS,ROLES,ASK,CHANGES,FORMS,say,target,
                           normal,fresh,held,materials)
from lessons import words,Q,CODES,WORK,load_json
from guest_book import forbidden

SALT = 927012
N = 192
PANELS = "DPSWFC"
NEW = (
    "I call my {r} {x}, my {s} {y} and my {t} {z}.",
    "It's {x} for my {r}, {y} for my {s} and {z} for my {t}.",
    "Here are their names. {r} {x}, {s} {y}, {t} {z}.",
    "The names are {x} for {r}, {y} for {s} and {z} for {t}.",
    "Names for you. My {r} {x}, my {s} {y} and my {t} {z}.",
    "It's {x} the {r}, {y} the {s} and {z} the {t}.")
ASK_NEW = ("What was my {r} called again?","What name did I give you for my {r}?",
           "What did I say my {r}'s name was?","What was the name I told you for my {r}?",
           "Can I check the name of my {r}?","Tell me what I called my {r} earlier.")


def build(seed,kind,salt=SALT):
    # D, P and S use literally the same facts and question strings.
    key = "D" if kind in "PS" else kind
    assert key in "DWFC" and seed in (1,2,3)
    rng = np.random.default_rng([salt,seed,ord(key)])
    used = set()
    k = 4 if key=="F" else 3
    deck = list(permutations(range(4),k))
    ask = ASK_NEW if key=="W" else ASK
    rows = []
    for i,j in enumerate(rng.permutation(np.arange(N)%len(deck))):
        role = deck[j]
        chosen = rng.choice(list(START),k+2,replace=False)
        values = [fresh(rng,ch,used,True) for ch in chosen[:k]]
        if key=="W":
            r,s,t = [ROLES[h] for h in role]
            intro = NEW[i%len(NEW)].format(r=r,s=s,t=t,x=values[0],y=values[1],z=values[2])
        else:
            fm = FORMS if k<4 else FORMS[5:]
            intro = say(fm[rng.integers(len(fm))],role,values)
        separate = [say(FORMS[0],[h],[v]) for h,v in zip(role,values)]
        queries = [ask[i%len(ask)].format(r=ROLES[h]) for h in role]
        order = rng.permutation(k).tolist()
        final,changed = values.copy(),[]
        history = separate if kind=="P" else [intro]
        if key=="C":
            changed = list(permutations(range(3),2))[i%6]
            edits = [fresh(rng,ch,used,True) for ch in chosen[-2:]]
            history.append(say(FORMS[rng.integers(len(FORMS))],[role[h] for h in changed],
                               edits,CHANGES[rng.integers(len(CHANGES))]))
            for h,v in zip(changed,edits):
                final[h] = v
        targets = [target(h,v) for h,v in zip(role,final)]
        donor = [target(h,v) for h,v in zip(role,values[1:]+values[:1])]
        rows.append(dict(role=list(role),history=history,queries=queries,old=values,current=final,
                         targets=targets,donor=donor,order=order,changed=list(changed)))
    h = hashlib.sha256(json.dumps(rows,separators=(",",":"),sort_keys=True).encode()).hexdigest()[:32]
    return rows,h


def check():
    from project import Spoken
    from position_fit import Workshop
    d,p = [load_json(WORK/f"{k}.json") for k in ("practice","panels")]
    c = Spoken(d)
    previous = set(materials())|{normal(q) for q,a,f in d["ordinary"]}
    old = Workshop(d,c,"cpu")
    previous.update(normal(" ".join(c.pool[i] for i in r if i)) for r in np.unique(old.old,axis=0))
    previous.update(normal(q) for forms in d["extra"] for q in forms)
    banned = forbidden(d,c)|set(p["known"])
    seen,unseen = set(),set()
    for seed in (1,2,3):
        for k in PANELS:
            rows,h = build(seed,k)
            if k=="D":
                base = rows
            for i,r in enumerate(rows):
                q = r["queries"]
                v = r["current"]
                x = r["old"]
                prompts = q+r["history"]
                assert all(0<len(words(u))<=Q for u in prompts)
                assert all(not(vv.lower() in banned or vv in c.out) and held(vv) for vv in set(v+x))
                assert len(set(v+x))==len(v)+len(r["changed"])
                assert len({tuple(c.inp.get(w.lower(),1) for w in words(z)) for z in q})==len(q)
                assert all(w in c.lex for ans in r["targets"] for w in words(ans) if w not in v)
                if k in "PS":
                    assert all(r[key]==base[i][key] for key in ("old","targets","queries","order"))
                else:
                    group = {vv.lower() for vv in v+x}
                    assert not seen&group
                    seen.update(group)
                if k=="W":
                    unseen.update(normal(text,v) for text in prompts)
                if k=="D":
                    starts = [a[0] for a in x]
                    assert len(set(starts))==3 and CODES[WITNESS]<min(map(CODES.get,starts))
                    assert all(WITNESS not in {w[0] for w in words(y)} for y in prompts)
                    assert all(set(starts).isdisjoint(w[0] for w in words(y)) for y in q)
            print(seed,k,h)
    assert not previous&unseen,previous&unseen
    print(len(seen),"held names,",len(unseen),"new forms checked against",len(previous))


if __name__=="__main__":
    check()
