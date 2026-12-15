"""Compare all private final files to each other and to the public records."""
import argparse
from pathlib import Path
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import HERE,WORK,load_json
from assemble import digest
from project import Spoken
from train import setup
from mix_fit import FROZEN

NAMES = tuple(a+b for a in "CG" for b in "123")


def pair(name,source,tag,steps,frozen,family,published=False):
    def open_model(which):
        item = torch.load(WORK/f"{which}_{name}.pt",map_location="cpu",weights_only=True)
        assert set(item)=={"meta","model"}
        assert item["meta"]==load_json(WORK/f"{which}_{name}_train.json")
        assert item["meta"]["name"]==name
        return item["meta"],item["model"]
    earlier,previous = open_model(source)
    meta,current = open_model(tag)
    assert meta["parent"]==earlier["practice"] and meta["previous"]==source
    assert meta["model_parent"]==digest(previous) and meta["model_hash"]==digest(current)
    if "model_hash" in earlier:
        assert meta["model_parent"]==earlier["model_hash"]
    else:
        evidence = HERE/"results"/source/f"{source}_{name}_integrity_result.json"
        assert load_json(evidence)["model_hash"]==meta["model_parent"]
    assert meta["updates"]==steps and meta["milestones"][-1]["step"]==steps
    assert meta["started"]<=meta["ended"] and earlier["ended"]<=meta["started"]
    assert all(v.isfinite().all() for v in current.values())
    from alias_model import Relational,Blended
    from spatial_model import Spatial
    from compose_model import Joined
    from contact_model import Mouse
    from tap_model import Writing
    model = dict(writing=Writing,alias=Blended if tag=="Q1R" else Relational,layout=Spatial,joined=Joined,mouse=Mouse)[family]
    c = Spoken(load_json(WORK/"practice.json"))
    net = model(name[0],c,int(name[1]))
    net.load_state_dict(current,strict=True)
    assert sum(p.numel() for p in net.parameters())==meta["total"]
    old = earlier["state"]
    if family=="mouse" and "pressure.contact.bias" not in previous:
        old += net.pressure.r+9
    if family=="writing" and "taps.level.bias" not in previous:
        from lessons import W,L
        from tap_model import SHARED
        from pulse import BANKS,KEYS
        old += BANKS*6*KEYS**2+W*(L+net.taps.w)+SHARED
    assert sum(x.numel() for x in net.start(1))==meta["state"]==old
    names = {k:p.numel() for k,p in net.named_parameters()}
    if frozen=="parent":
        free = {k for k in names if k.startswith("layout.")}
        assert all(k in previous or k.startswith("layout.") for k in current)
    elif frozen in ("pressure","taps"):
        free = {k for k in names if k.startswith(frozen+".")}
        assert set(current)==set(previous)|free
    elif frozen in ("social","route","combine"):
        fixed = FROZEN+(("layout.",) if frozen!="social" else ())
        free = {k for k in names if k!="slow" and not k.startswith(fixed)}
        additions = set()
        if frozen=="combine" and family=="joined" and "sel.weight" not in previous:
            additions = {"sel.weight","sel.bias"}
        if tag=="Y1R" and frozen=="route":
            from modulation import EXTRA
            additions = {"think.product."+k+".weight" for k in ("message","voltage","project")}
            assert not additions.intersection(previous)
            assert sum(names[k] for k in additions)==meta["additional"]==EXTRA[name[0]]
        assert set(previous)|additions==set(current)
    else:
        raise ValueError(frozen)
    assert sum(names[k] for k in free)==meta["trainable"]
    assert all(torch.equal(current[k],v) for k,v in previous.items() if k not in free)
    if published:
        folder = tag[:-1] if tag in ("Z1u","Z1Ru") else tag
        common = ("social","alias","sequence","retention","language","memory","pictures","follow")
        for k in (("tap",) if family=="writing" else common):
            assert load_json(HERE/"results"/folder/f"{tag}_{name}_{k}_result.json")["meta"]==meta
    print(name,"finite. Matching endpoint, parent and practice. Frozen tensors checked.",flush=True)
    return meta


def run(names,source,tag,steps,frozen,family,published=False):
    assert all(s in NAMES for s in names)
    data = {name:pair(name,source,tag,steps,frozen,family,published) for name in names}
    for i in "123":
        if all(a+i in data for a in "CG"):
            x,y = [data[a+i] for a in "CG"]
            assert x["practice"]==y["practice"]
            assert all(abs(x[k]/y[k]-1.)<.01 for k in ("total","trainable"))


if __name__=="__main__":
    setup("cpu")
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="*",default=NAMES)
    ap.add_argument("--source",required=True)
    ap.add_argument("--tag",required=True)
    ap.add_argument("--steps",required=True,type=int)
    ap.add_argument("--frozen",choices=("parent","social","route","combine","pressure","taps"),required=True)
    ap.add_argument("--family",choices=("alias","layout","joined","mouse","writing"),required=True)
    ap.add_argument("--published",action="store_true")
    a = ap.parse_args()
    run(**vars(a))
