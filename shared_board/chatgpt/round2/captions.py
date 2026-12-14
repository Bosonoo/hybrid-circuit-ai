"""M1R. Vary request grammar within the same whole-picture practice."""
import sys
from pathlib import Path
import argparse
import hashlib

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import WORK,Codec,load_json,words
from train import setup
from picture import Gallery,load_gallery
from picture_fit import Pictures,train,losses,ORDERS
from picture_book import TEST,TRAIN,PROMPTS,COMMENTS,sentence
from picture_test import HELD,CHAT,draw,panels,score

FURTHER = ("Please draw the {0}, the {1} and the {2} for me.",
           "A {0}, a {1} and a {2}, please sketch them.",
           "Make a picture with a {0}, a {1} and a {2}.",
           "I want a {0}, a {1} and a {2}. Draw them.",
           "Could you sketch the {0} with the {1} and the {2}?",
           "Paint the {0} and the {1} and the {2}, please.")
OTHER = ("Those are a {0}, a {1} and a {2}.",
         "The {0} and the {1} and the {2} are nice.",
         "I can see a {0}, a {1} and a {2}.",
         "I saw the {0} with the {1} and the {2}.")


def key(p):
    return tuple(s.lower() for s in words(p.format("one","two","three")))


def forms(count,ask):
    """Reserve complete forms, even if only capitalization would differ."""
    rng = np.random.default_rng([31815,int(ask)])
    def choose(items):
        return items[rng.integers(len(items))]
    exclude = {key(p) for p in HELD+FURTHER+CHAT+OTHER}
    seen = set(exclude)
    pool = []
    while len(pool)<count:
        start = choose(["","","Please ","Now ","Can you ","Will you ","Could you ","I want you to ",
                        "Okay, ","Would you ","For me, ","Today ","Can you please ","Could you please "])
        verb = choose(["draw ","draw ","paint ","sketch ","draw me ","make a picture of ",
                       "make a picture with ","make a drawing of ","make me a picture of "])
        if not ask:
            start = choose(["","","I ","Now ","Look, ","Yes, ","Today "])
            verb = choose(["see ","look at ","like ","have ","want to see ","can see ","saw ","remember "])
        item = lambda j:choose(["","a ","the ","the ","a "])+"{"+str(j)+"}"
        join = lambda:choose([", ",", "," with "," and "," ",", and "," plus "])
        objects = item(0)+join()+item(1)+join()+item(2)
        tail = choose(["","",""," now"," please"," for me"," today"," too"," right now"," again"," here"])
        end = choose([".","?","!",".",".",""])
        if ask and rng.random()<.23:
            text = objects+choose([", ",". "," "])+start+choose(["draw","sketch","paint"])+choose([""," them"," them all"])+tail+end
        else:
            text = start+verb+objects+tail+end
        text = text[:1].upper()+text[1:]
        k = key(text)
        if k not in seen and len(k)<=16:
            seen.add(k)
            pool.append(text)
    return pool


def pool(ask):
    original = PROMPTS if ask else COMMENTS
    # 1/4 original forms and 3/4 varied forms, every order for each.
    return list(original)*16+forms(len(original)*48,ask)


class Varied(Pictures):
    def __init__(self,d,c,device):
        super().__init__(d,c,device)
        def encode(ask):
            templates = pool(ask)
            return np.array([[c.ids(sentence(p,t,o)) for p in templates for o in ORDERS] for t in TRAIN],np.int32)
        self.prompt = encode(True)
        self.comment = encode(False)
        self.table = torch.tensor(c.points(),device=device)


def preflight(d,p):
    c = Codec(d)
    ask,comment = pool(True),pool(False)
    practice = {key(f) for f in ask+comment}
    reserved = [key(f) for f in HELD+FURTHER+CHAT+OTHER]
    assert len(set(reserved))==len(reserved)
    assert practice.isdisjoint(reserved)
    assert set(map(tuple,TEST)).isdisjoint(set(map(tuple,TRAIN)))
    assert all(len(t)<=16 for t in reserved)
    for k in (1,2,3):
        original,_ = panels(k,p)
        other,_ = fresh(k,p)
        assert all(set(original[u][1]).isdisjoint(other[u][1]) for u in ("new","changed","statements"))
    earlier = {tuple(s.lower() for s in words(q)) for q,_,_ in d["ordinary"]}
    for t in TEST:
        for o in ORDERS:
            for form in FURTHER+HELD+CHAT+OTHER:
                q = sentence(form,t,o)
                assert tuple(s.lower() for s in words(q)) not in earlier
    ds = Varied(d,c,"cpu")
    batch = ds.batch(1947,3,hashlib.blake2b())
    for arm in "CG":
        model = Gallery(arm,c,1)
        cost = losses(model,batch)
        cost.sum().backward()
        assert torch.isfinite(cost).all()
        assert all(t.grad is not None and t.grad.isfinite().all() for t in model.ink.parameters())
    print("Checked request and comment split, all noun orders, both panels, lengths, gradients and earlier questions.")
    print(ds.prompt.shape,ds.comment.shape)


def fresh(seed,p):
    return panels(seed,p,salt=784713,held=FURTHER,chat=OTHER)


def endpoint(name,c,device,prefix):
    assert prefix in ("M1R","M1Rf")
    return load_gallery(name,c,device,"M1R")


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage",choices=("check","fit","pictures","language","retention"))
    ap.add_argument("names",nargs="*")
    ap.add_argument("--device",default="cuda")
    args = ap.parse_args()
    setup(args.device)
    d,p = [load_json(WORK/f"{f}.json") for f in ("practice","panels")]
    c = Codec(d)
    if args.stage=="check":
        preflight(d,p)
    elif args.stage=="fit":
        ds = Varied(d,c,args.device)
        for name in args.names:
            assert name in [a+s for a in "CG" for s in "123"]
            train(name,c,ds,args.device,"M1R")
    elif args.stage=="pictures":
        for name in args.names:
            draw(name,c,p,args.device,"M1R",endpoint)
            draw(name,c,p,args.device,"M1Rf",endpoint,fresh)
    else:
        for name in args.names:
            score(name,d,p,args.stage,args.device,None,"M1R",load_gallery)
