"""A single competitive contact on the retinal proximity current."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

from actuator import FEATURES
import assembly
import checkpoint as ck
from joined import Joined,continuous
import linger
from settle import freeze
from shared_peak import PairedEye,matched


class CoincidentEye(PairedEye):
    def sample(self,obs,prev):
        p,v=super().sample(obs,prev)
        raw=p.optical.clone()
        x=32+FEATURES
        unique=1.-p.optical[:,x+15].clamp(0.,1.)
        raw[:,x+6]=p.optical[:,x+6]*unique
        raw[:,x+10]=p.optical[:,x+10]*unique
        return continuous(p._replace(optical=raw),v,prev)


class Coincident(Joined):
    def __init__(self,seed):
        super().__init__(seed)
        self.retina=CoincidentEye()


def examine(net,folder,device):
    # Preserve the complete individual trials including every unapproved
    # proposal. The same screen starts and cues occur once with a rival
    # and once without. They must remain together in any comparison.
    for origin in (7510039,8620037):
        matched(net,device,folder,origin)
        (folder/"panel_twins.json").rename(folder/f"panel_twins_{origin}.json")
    for label,start in (("full",7120033),("extra",7240033),("fresh",7360033),("new",8750039)):
        linger.panel(net,device,folder/("panel_"+label+".json"),full=True,origin=start)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("verb",choices=("freeze","check"))
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--name",required=True)
    cli.add_argument("--device",default="cuda")
    a=cli.parse_args()
    if a.verb=="freeze":
        freeze(a.checkpoint,a.name,cls=Coincident,stage="pulse_coincidence",
               parent=Joined,title="multiply readiness input by unique light support")
    else:
        folder=ck.private(a.name)
        folder.mkdir(exist_ok=False)
        net,d=assembly.load(a.checkpoint,a.device)
        ck.record(folder/"settings.json",dict(seed=net.core.seed,device=a.device,
                  checkpoint=a.checkpoint,sources=ck.source(),os_input=False,usd=0))
        examine(net,folder,a.device)
