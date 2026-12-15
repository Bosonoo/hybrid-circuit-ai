"""R1. Matched conversations with independent draws for one sentence only.
No part of the question generator or scorer is used by the model.
"""
from pathlib import Path
import json
import hashlib
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from reply_book import Words,FAMILIAR,FILL,OK,OWN,USER,check_words
from guest_book import held,forbidden,names
from scenes import scene,COLOURS,Scene
from lessons import load_json,WORK,words,Q,ans

KIND = ("D","W","L")
N = 384
SALT = 953207
ALTERNATE = Words(
    ("Which colour would you pick for yourself?","Please make your own pick of colour.",
     "Why don't you pick a colour first?","This time pick one colour for yourself.",
     "Would you pick a colour to use?","I want you to pick your own colour."),
    ("For my choice I'll take {v}.","I think I'll pick {v}.",
     "I'll go for {v} as my colour.","The colour I picked is {v}.",
     "I would like {v} for myself.","My own choice will be {v}."),
    ("Did I tell you I call my dog {v}?","Now I'll tell you my dog's name. It is {v}.",
     "By the way I named my dog {v}.","There is a dog I own called {v}.",
     "My own dog's name is {v}.","Let me tell you my dog is called {v}."),
    ("I want to change my pick to {v}.","I'd like to take {v} instead now.",
     "Actually I think I'll go with {v}.","No, I want my colour to be {v}.",
     "Wait, I've picked {v} instead.","My choice needs to be {v} now."),
    ("What did I tell you I call my dog?","Could you remind me what I named my dog?",
     "What name does my own dog have?","Do you know what I called my dog earlier?",
     "Tell me again what name I gave my dog.","Now what did I call my dog?"),
    ("Which colour was it that you picked?","Remind me of your own choice.",
     "What did you pick for yourself?","Could you tell me your pick again?",
     "What colour did you end up picking?","Which colour did you decide on?"),
    ("Which colour was it that I picked?","Remind me of my own choice.",
     "What did I pick for myself?","Could you tell me my pick again?",
     "What colour did I end up picking?","Which colour did I decide on?"),
    ("Show me which one you picked.","Take the hand to your colour.",
     "Point at the colour you picked for yourself.","Can you reach your choice?",
     "Move over to the colour you chose.","Please point to your own colour."))


def scenarios(seed,kind,salt=SALT,held_book=ALTERNATE):
    assert seed in (1,2,3) and kind in KIND
    rng = np.random.default_rng([salt,seed,KIND.index(kind)])
    book = held_book if kind=="W" else FAMILIAR
    # Exactly 32 of each user change and question order.
    design = rng.permutation(np.arange(N)%12)
    latest = design%3
    before = (latest+1+(design//3)%2)%3
    first = design<6
    dog = names(rng,2,N,set(),True)
    out = []
    for i in range(N):
        values = ("",COLOURS[before[i]],dog[i],COLOURS[latest[i]],"","","","")
        user = [v[rng.integers(len(v))].format(v=token) for v,token in zip(book,values)]
        if not first[i]:
            user[5],user[6] = user[6],user[5]
        filler = []
        if kind=="L":
            filler = [FILL[x] for x in rng.choice(len(FILL),24,replace=False)]
            user[4:4] = [q for q,a in filler]
        out.append(dict(user=user,dog=dog[i],before=int(before[i]),latest=int(latest[i]),
                        self_first=bool(first[i]),filler=[a for q,a in filler]))
    view = scene(rng,N,True)
    draws = rng.random((len(user)+1,N,24),dtype=np.float64)
    h = hashlib.blake2b(digest_size=12)
    h.update(json.dumps(out,sort_keys=True,separators=(",",":")).encode())
    for x in (*view,draws):
        h.update(x.tobytes())
    return out,view,draws,h.hexdigest()


def exact_id(q):
    return tuple(s.lower().replace("'","") for s in words(q) if any(k.isalpha() for k in s))


def inventory(book):
    return {exact_id(s.format(v=v)) for row in book for s in row for v in (*COLOURS,"zzz")}


def verify(d,p,c,additional=()):
    check_words(FAMILIAR)
    check_words(ALTERNATE)
    old = inventory(FAMILIAR)|{exact_id(q) for q,a,f in d["ordinary"]}
    old.update(exact_id(q) for q,a in FILL)
    old.update(exact_id(q) for q in additional)
    new = inventory(ALTERNATE)
    assert not old&new,sorted(old&new)
    print("Prior forms screened",len(old),"reserved",len(new))
    base = forbidden(d,c)|set(p["known"])
    seen = set()
    for s in (1,2,3):
        for k in KIND:
            rows,view,rnd,h = scenarios(s,k)
            assert len(rows)==N and rnd.shape==(9+24*(k=="L"),N,24)
            assert (view.xy%2==0).all() and (rnd[0]!=rnd[1]).all()
            assert all(r["before"]!=r["latest"] for r in rows)
            assert len({tuple(r["user"]) for r in rows})==N
            assert all(1<=len(words(q))<=Q for r in rows for q in r["user"])
            added = {r["dog"].lower() for r in rows}
            assert len(added)==N and all(held(w) for w in added)
            assert not (base|seen)&added
            seen.update(added)
            print(s,k,h)
    assert all(w in c.lex for y in (*OWN,*USER,OK,ans(d,0).format(v="")) for w in words(y))
    print("Names withheld",len(seen))


if __name__=="__main__":
    from project import Spoken
    from position_fit import Workshop
    d,p = [load_json(WORK/f"{k}.json") for k in ("practice","panels")]
    c = Spoken(d)
    extra = Workshop(d,c,"cpu")
    verify(d,p,c,(" ".join(c.pool[i] for i in row if i) for row in np.unique(extra.old,axis=0)))
