"""P1R. Paired P1 exam and a second, independent set of held conversations."""
import argparse
import hashlib
import sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import Codec,WORK,load_json,save_json
from links import start_links,LinkState
from train import clock,setup
from speak import Stream
from places import Script
from places_test import play,panels,check,score,N,TEST_INTRO,TEST_EVENT,TEST_QUERY
from pulse import RETURN

INTRO = ("Today the {a} sits on {b}.","On {b} sits the {a}.")
EVENT = (("Please make the {b} and the {a} change places.","The {a} and the {b} change places again."),
         ("Please make the animals on {b} and {a} change places.","The ones on {b} and {a} change places again."))
QUERY = (("Tell me where the {a} is now.","Which colour is the {a} sitting on?"),
         ("Tell me who is on {a} now.","What animal is sitting on {a}?"))


def fresh(seed,turns,held,novel,changed=False):
    script = Script(None,INTRO,EVENT,QUERY) if novel else Script()
    rng = np.random.default_rng([690718,seed,turns,int(held)])
    return script.script(rng,N,turns,held,changed)


def checks(c):
    check()
    practice = Script()
    old = Script(None,TEST_INTRO,TEST_EVENT,TEST_QUERY)
    new = Script(None,INTRO,EVENT,QUERY)
    for k in ("tells","acts","asks"):
        known = set(getattr(practice,k).flat)|set(getattr(old,k).flat)
        novel = set(getattr(new,k).flat)
        assert not known.intersection(novel)
        for line in novel:
            c.ids(line)
    for seed in (1,2,3):
        a,b = (fresh(seed,6,True,False,z) for z in (False,True))
        assert np.array_equal(a["q"],b["q"]) and np.array_equal(a["info"],b["info"])
        assert np.array_equal(a["events"][:,:-1],b["events"][:,:-1])
        assert (a["answers"][:,-1]!=b["answers"][:,-1]).all()
        assert (a["start"]==5).all()
    print("Fresh P1R forms, starting worlds, pairs and lengths verified")


class Cut(Stream):
    def __init__(self,net,c,mode):
        super().__init__(net,c)
        self.mode = mode
        if mode=="loop" and net.arm=="C":
            w,b,s,z = self.fixed[1]
            w = w.clone()
            w[:,-net.think.width:] = 0.
            self.fixed[1] = (w,b,s,z)

    def step(self,prompts,state=None):
        if self.mode=="loop" and self.net.arm=="G" and state is not None:
            state = state._replace(voltage=torch.zeros_like(state.voltage))
        self.net.probe = "silent" if self.mode=="matrix" else self.mode
        try:
            turn = super().step(prompts,state)
        finally:
            self.net.probe = None
        if self.mode=="matrix":
            context = turn.context.clone()
            context[:,-RETURN:] = 0.
            st = turn.state
            state = LinkState(st.voltage,torch.zeros_like(st.matrix),torch.zeros_like(st.bond))
            return turn._replace(state=state,context=context,spelling=torch.zeros_like(turn.spelling))
        return turn


def restore(name,c,device,prefix="P1R"):
    assert prefix=="P1R"
    return start_links(name,c,device,True)


@torch.inference_mode()
def games(name,c,device):
    seed = int(name[1])
    net,meta = restore(name,c,device)
    model = Stream(net,c)
    for prefix,panel in (("P1R",panels),("P1Rf",fresh)):
        row = dict(started=clock(),name=name,meta=meta,stage="game")
        examples = {}
        digest = hashlib.blake2b(digest_size=12)
        for key,steps,held,novel in [("familiar",6,False,False),("held",6,True,False),("sparse",6,True,False),
                                     ("wording",6,True,True),("long",24,True,False),("deep",96,True,False)]:
            data = panel(seed,steps,held,novel)
            pair = panel(seed,steps,held,novel,True) if key=="held" else None
            examples[key] = []
            for item in ([data,pair] if pair else [data]):
                for arr in item.values():
                    digest.update(arr.tobytes())
            row[key] = play(model,data,key=="sparse",pair,examples[key])
            if key=="held":
                for kind in ("loop","matrix","steady","silent"):
                    row[kind] = play(Cut(net,c,kind),data)
            print(clock(),prefix,name,key,flush=True)
        row["panel_checksum"] = digest.hexdigest()
        row["ended"] = clock()
        save_json(WORK/f"{prefix}_{name}_game_examples.json",examples)
        save_json(WORK/f"{prefix}_{name}_game_result.json",row)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="+")
    ap.add_argument("--device",default="cuda")
    ap.add_argument("--stage",choices=["game","language"],default="game")
    args = ap.parse_args()
    setup(args.device)
    d,p = [load_json(WORK/f"{f}.json") for f in ("practice","panels")]
    c = Codec(d)
    if args.names==["check"]:
        checks(c)
    else:
        for name in args.names:
            if args.stage=="language":
                score(name,d,p,"language",args.device,"P1R",restore)
            else:
                games(name,c,args.device)
