"""V2MREAD on the full visual route. No new training or stored values."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import assembly
import checkpoint as ck
from isolate_read import apply
from shade import Shade
from focus import savefit


class Sampled(Shade):
    def __init__(self,seed):
        super().__init__(seed)
        apply(self)


def build(name,checkpoint):
    net,d=assembly.load(checkpoint,"cpu")
    assert type(net) is Shade
    changed=Sampled(net.core.seed)
    changed.load_state_dict(net.state_dict(),strict=True)
    changed.core.refresh()
    folder=ck.private(name)
    folder.mkdir(exist_ok=False)
    savefit(changed,d,folder,checkpoint,"rehearse_sampled",
            dict(learned=0,active="bank drive conducts only at the symbol strobe"))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    build(**vars(p.parse_args()))
