"""Y1R. Exercises only controls, held-case generation and weight loading."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from modulate_report import decide,panel,DEPTH,FRESH,np,N
def synthetic(both):
    return dict(n=384,sentence=384,held=384,pairs=192,both=both,quiet=384,contact=0)
z = {k:synthetic(384) for k in ("D","W","L","X","donor","voltage")}
for k in ("clear","own"):z[k]=synthetic(0)
for k in ("D-off","L-off"):z[k]=synthetic(230)
g = decide(z,z,[0]*13)
assert all(g[2].values())
z["D-off"]["both"]=231
assert not decide(z,z,[0]*13)[2]["M"]
z["D-off"]["both"]=0
before = dict(z,L=synthetic(321))
assert not decide(before,z,[0]*13)[2]["M"]
print("threshold boundaries checked")
for s in (1,2,3):
 for k in DEPTH:
    f = panel(k,s,FRESH)
    main = panel(k,s)
    assert f[3]!=main[3]
    assert np.all(f[1][:N]!=f[1][N:])
    print(k,s,f[3])
print("all fresh panels checked")

from lessons import load_json,WORK
from project import Spoken
from compose_model import Joined
from contact_model import Mouse
from candidate_model import Circuit
from tap_model import Writing
from spatial_model import load
from modulation import expand
from train import setup
import torch
setup("cpu")
c=Spoken(load_json(WORK/"practice.json"))
for arm in "CG":
    v,_=load(arm+"1",c,"cpu","O1R")
    expand(v,1)
    for cls,key in ((Joined,"sel."),(Mouse,"pressure."),(Circuit,None),(Writing,"taps.")):
        w=cls(arm,c,1)
        base={k for k,p in w.named_parameters() if p.requires_grad}
        info=w.load_state_dict(v.state_dict(),strict=False)
        assert not info.unexpected_keys and all(k.startswith(("sel.","pressure.","taps.")) for k in info.missing_keys)
        assert base=={k for k,p in w.named_parameters() if p.requires_grad}
        if key in ("pressure.","taps."):assert all(k.startswith(key) for k in base)
        assert sum(p.numel() for p in v.think.parameters())==sum(p.numel() for p in w.think.parameters())
        assert all(torch.equal(a,w.think.state_dict()[k]) for k,a in v.think.state_dict().items())
        if cls is not Circuit:v=w
        print(arm,cls.__name__,"loads and frozen tensors preserved")
