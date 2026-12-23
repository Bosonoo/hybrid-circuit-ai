"""OUTTURN. Integrate an existing contact adjustment into the frozen live writer.

One local simulator checkpoint, with the same prior, alphabet and hand.
The four placement and withdrawal parameters and 275 learned corrections
are constant weights, with no extra persistent state.
"""
from pathlib import Path
import sys
import json
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bookroom_cell as parent
from bookroom_cell import b,shell,compose
from unpress_cell import Fingers,tick,Continuous,initial,marker


def encode(policy,pair,alphabet,i,a):
    assert a=="live"and isinstance(policy.hand,Fingers)
    data=parent.encode(policy,pair,alphabet,i,a)
    data["adjust_pair"]=policy.hand.pair
    assert policy.hand.pair.size==4
    assert sum(z.size for z in policy.hand.volts.values())==275
    for name,value in policy.hand.volts.items():data["pressure_"+name]=value
    assert all(np.isfinite(z).all()for z in data.values() if z.dtype.kind=="f")
    return data


def describe(net,pair):
    return dict(parent.describe(net,pair),placement=net.hand.pair.size,
                contact=sum(a.size for a in net.hand.volts.values()))

def load(file,seal):
    if b.sha(file)!=seal:raise ValueError("wrong bundle")
    with np.load(file,allow_pickle=False)as z:
        assert len(z.files)==len(set(z.files))
        data=dict(z)
    hdr=json.loads(data["metadata"].tobytes())
    a,i=hdr["arm"],hdr["seed"]
    assert a=="live" and i in (1,2,3)and hdr["revision"]==1
    author=shell(i,a,torch.from_numpy(data["author_interaction.cols"]))
    interrupt=b.onset(i,"rc")
    for role,net in (("author",author),("intake",interrupt)):
        state={k[len(role)+1:]:torch.from_numpy(v)for k,v in data.items() if k.startswith(role+"_")}
        net.load_state_dict(state,strict=True)
    pen=b.Hand.__new__(b.Hand)
    pen.p={k[6:]:v for k,v in data.items()if k.startswith("motor_")}
    pen.w=data["eye"]
    pen.kind="rc"
    pen.clock=False
    alphabet=data["alphabet"].tobytes()
    pair=b.Pair(data["calibration"],data["examples"])
    volts={k[9:]:v for k,v in data.items()if k.startswith('pressure_')}
    pen=Fingers(pen,data['adjust_pair'],volts)
    live=compose(author,interrupt,pen,pen.w,alphabet,torch.from_numpy(data["legal"]))
    assert b.signatures(data)==b.signatures(encode(live,pair,alphabet,i,a))
    return live,pair,i,a
