"""B1. Additional tests on the very same package used for the preview.

The package is the sole source of network parameters. Check the paired
practice record and spelling interface before every run. Never import
the new blind language forms from a model or training file.
"""
from pathlib import Path
import argparse
import sys
import torch
from torch.overrides import TorchFunctionMode

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import HERE,WORK,load_json,save_json
from project import Spoken
from train import setup,clock
from candidate_model import NAMES,MouseStream,unpack
from visit_run import PACKAGE
from silent_night import digest
from topic_test import SALT,pairs,score
from varied_test import exchange,cases
from social_test import evaluate as social
from v10_world import referee
from eye_test import evaluate as eye
from sequence import uninterrupted

# Fixed fresh worlds, plus the existing I1 screens. No change to any
# parent result. Probe seeds are distinct from the full 200-stream tests.
OFFICIAL = ((7,88171),(943163,447731))
FRESH = (1006451,622931)


def from_package(source):
    before = {name:load_json(HERE/"results/B1p"/f"B1_{name}_package_result.json")
              for name in NAMES}
    assert all(row["source"]==source and row["checked"]["exact"] and row["checked"]["perturbed"]
               for row in before.values())

    def load(name,c,device,prefix):
        obj = torch.load(PACKAGE/f"{name}.pt",map_location="cpu",weights_only=True)
        net,v,label,fp = unpack(obj)
        meta = load_json(HERE/"results"/source/f"{source}_{name}_language_result.json")["meta"]
        assert label==name==meta["name"] and before[name]["identity"]==fp[:32]
        assert before[name]["model_hash"]==meta["model_hash"]==digest(net.state_dict())
        assert c.inp==v.inp and list(c.lex)==v.lex and c.out==v.out
        assert net.edit.continuous and not net.mute and not net.blind and not net.slow.any()
        return net.to(device).eval(),meta
    return load


class Blend(TorchFunctionMode):
    """Read-only observation at the voice contribution and final choice.

    In the final model a layout signal can also affect the voice.
    Preserve it even on the comparison with the association removed.
    """
    def __init__(self):
        super().__init__()
        self.output,self.mix,self.choice = None,None,None

    def watch(self,module,inputs,out):
        assert self.output is None
        self.output = out

    def __torch_function__(self,func,types,args=(),kwargs=None):
        value = func(*args,**(kwargs or {}))
        if self.output is not None and func is torch.lerp and self.mix is None:
            self.prior,self.voice,self.amount = args
            self.mix = value
        elif func is torch.where and self.mix is not None and len(args)==3 and args[2] is self.mix:
            assert self.choice is None
            self.takes,self.layout,_ = args
            self.choice = value
        return value


def branch(agent,st,prompts,new):
    assert new
    observer = Blend()
    layer = agent.net.relations
    hook = layer.output.register_forward_hook(observer.watch)
    try:
        with observer:
            t = agent.step(prompts,st)
    finally:
        hook.remove()
    o = observer
    assert o.choice is t.context and o.choice is not None
    voice,_,amp = o.output.split(layer.parts,1)
    assert torch.equal(voice.tanh(),o.voice) and torch.equal((2.*amp).sigmoid(),o.amount)
    assert torch.equal(torch.lerp(o.prior,o.voice,o.amount),o.mix)
    prior = torch.where(o.takes,o.layout,o.prior)
    return t,t._replace(context=prior),o.amount[:,0].tolist()


def topic(name,d,p,loader,source):
    c = Spoken(d)
    net,meta = loader(name,c,"cpu",source)
    agent = MouseStream(net,c)
    world = pairs(d,p)
    row = dict(started=clock(),name=name,source=source,meta=meta,salt=SALT)
    example = {}
    for panel in ("old","paired"):
        row[panel],example[panel] = score(agent,world[panel],panel=="paired",True,branch)
    row["ended"] = clock()
    save_json(WORK/f"B1_{name}_topic_result.json",row)
    save_json(WORK/f"B1_{name}_topic_examples.json",example)
    print(clock(),name,"topics recorded",flush=True)


@torch.inference_mode()
def run(names,source,stage,device):
    d,p = (load_json(WORK/f"{n}.json") for n in ("practice","panels"))
    loader = from_package(source)
    vd = referee() if stage in ("eye","carry") else None
    for name in names:
        if stage=="topic":
            assert device=="cpu"
            topic(name,d,p,loader,source)
        elif stage=="social":
            social(name,d,p,device,source,"B1w",loader,MouseStream,cases)
            exchange(name,d,p,device,source,"B1w",loader,MouseStream)
        elif stage=="eye":
            for prefix,seeds in zip(("B1","B1e"),OFFICIAL):
                eye(vd,name,Spoken(d),device,prefix,loader,MouseStream,*seeds)
        elif stage=="carry":
            uninterrupted(vd,name,d,p,device,"B1u",loader,MouseStream,*FRESH)
        else:
            raise ValueError(stage)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage",choices=("topic","social","eye","carry"))
    ap.add_argument("names",nargs="*",default=NAMES)
    ap.add_argument("--source",choices=("J2","J2R"),default="J2")
    ap.add_argument("--device",default=None)
    args = ap.parse_args()
    device = args.device or ("cpu" if args.stage=="topic" else "cuda")
    setup(device)
    run(args.names,args.source,args.stage,device)
