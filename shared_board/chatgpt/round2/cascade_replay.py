"""One fixed illustration of CAB. No selection of favourable cases."""
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pulse_pair import cases
from cascade_test import WORK, endpoint, make, STEPS, load_json, save_json


@torch.no_grad()
def show(tag="CA1",factory=make,steps=STEPS,examples=cases,device="cpu"):
    torch.set_num_threads(1)
    net,meta = endpoint("C1",device,tag,factory,steps)
    p = net.physical()
    r = load_json(WORK/f"CAB_{tag}_C1_result.json")
    assert r["meta"]==meta
    trial = examples(1,"1")
    # Use exactly the same batch, with the first three continuations.
    x = torch.from_numpy(trial.x[:,:96]).to(device)
    s = net.zero(x[0])
    frames = []
    for e in net.drive(x):
        paths = []
        net.step(s,e,p,record=paths)
        s = net.step(s,e,p)
        data = []
        for i in range(3):
            values = paths[0][i].flatten()
            top = values.abs().topk(32).indices
            dst = (top//net.width).tolist()
            src = (top%net.width).tolist()
            links = [[a,b,round(v,7)] for a,b,v in zip(src,dst,values[top].tolist(),strict=True) if v!=0.]
            d = dict(nodes=[round(z,5) for z in s[0][i].tolist()],links=links,
                     voltage=round(s[0][i].square().mean().sqrt().item(),5),
                     stored=round(s[1][i].square().mean().sqrt().item(),5),
                     scores=[round(z,5) for z in net.read(s,p)[i].softmax(0).tolist()])
            data.append(d)
        frames.append(data)
    names = ["AU","AV","BU"]
    schedule = ["No input"]*len(frames)
    for j in (0,2,5):
        label = x[j,0,24:].argmax().item()
        schedule[j] = names[trial.y[:3].tolist().index(label)]+" · "+("red","green","blue")[label]
    assert trial.start==8 and trial.end==10
    schedule[8] = "First half"
    schedule[10] = "Second half"
    schedule[-1] = "Answer"
    source = r["panels"]["1"]
    expected = list(map(int,source["answer"]["full"][:3]))
    assert expected==net.read(s,p).argmax(-1)[:3].tolist()
    assert all(f[0]==f[1] for f in frames[:10])
    assert all(f[0]==f[2] for f in frames[:8])
    out = dict(tag=tag,frame=frames,events=schedule,keys=names,
               gold=trial.y[:3].tolist(),pred=expected)
    save_json(WORK/f"{tag}_C1_pulses.json",out,compact=True)
    print(tag,"CAB first three replays match")


if __name__=="__main__":
    show()
