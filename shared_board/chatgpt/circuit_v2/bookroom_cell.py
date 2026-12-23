"""BOOKROOM. Self-contained numerical bundle for a marked simulated desktop.

The existing hand sees rendered keys and checks echoes. The writer keeps
its full recurrent path, including its signed piece-by-evidence interaction.
No examiner, task index, language interface or OS is available in a tick.
"""
from pathlib import Path
import sys
import json
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lampdesk_cell import b,Direct,compose,describe as prior,LARGE,Author
import rattan_cell as relation
import whetstone_cell as phrasing
from whetstone_exam import Monitored

ARMS=("live","linked")


def branch(net):
    if type(net)is Monitored and net.arm=="live":return "live"
    if type(net)is relation.Writer and net.contact.region.arm=="links":return "linked"
    raise ValueError("unexpected architecture")


def encode(policy,pair,alphabet,i,arm):
    author=policy.clock.net
    assert branch(author)==arm in ARMS and i in (1,2,3)
    assert type(policy.readout)is Direct and author.writer.arm=="forecast"
    assert policy.hand.kind=="rc" and policy.hand.clock is False
    assert np.array_equal(policy.hand.w,policy.sensor.old)
    header=dict(revision=1,arm=arm,seed=i)
    values={"metadata":np.frombuffer(json.dumps(header,sort_keys=True).encode(),np.uint8),
            "eye":policy.sensor.old,"legal":policy.mask.numpy(),"calibration":pair.template,"examples":pair.count,
            "alphabet":np.frombuffer(alphabet,np.uint8)}
    for role,net in (("author",author),("intake",policy.sensor.control)):
        for name,t in net.state_dict().items():
            values[role+"_"+name]=t.detach().cpu().numpy()
    for k,a in policy.hand.p.items():values["motor_"+k]=a
    assert all(isinstance(x,np.ndarray)and x.dtype.kind in "biuf" for x in values.values())
    return values


def describe(policy,pair):
    z=prior(policy,pair)
    net=policy.clock.net
    link=net.interaction
    a=branch(net)
    n=link.cols.numel()
    z.update(response=n,interaction=link.params,relation=14371 if a=="linked" else 0,
             fixed=net.contact.table.numel()if a=="linked"else 0)
    assert z["activity"]==(30015 if a=="linked" else 28581)
    assert z["writer"]==52912587+z["relation"]+z["interaction"]
    assert z["interaction"]==192*(2*n+130)
    return z


def shell(i,a,cols):
    core=b.Refrain("large",False,1)
    base=Author(b.Author(b.Longview(core,"fade",False),"open",False),"forecast",False)
    layer=phrasing.Contact(cols)
    if a=="live":return Monitored(base,a,layer)
    assert a=="linked"
    field=relation.field.make(i,"window")
    del field.job,field.use
    table=torch.zeros(4096,1+2*relation.WIDTH)
    return relation.Writer(base,relation.Contact(field,table),layer)


def load(file,seal):
    if b.sha(file)!=seal:raise ValueError("wrong bundle")
    with np.load(file,allow_pickle=False)as z:
        assert len(z.files)==len(set(z.files))
        data=dict(z)
    hdr=json.loads(data["metadata"].tobytes())
    a,i=hdr["arm"],hdr["seed"]
    assert a in ARMS and i in (1,2,3)and hdr["revision"]==1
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
    live=compose(author,interrupt,pen,pen.w,alphabet,torch.from_numpy(data["legal"]))
    assert b.signatures(data)==b.signatures(encode(live,pair,alphabet,i,a))
    return live,pair,i,a
