"""B1s. Close and resume in a distinct process while an action is in progress."""
from pathlib import Path
import argparse
import hashlib
import io
import json
import subprocess
import sys

import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from candidate_model import Desk,NAMES,FORMAT
from train import setup,clock
from lessons import HERE,WORK,load_json,save_json
from resume_world import FOLDER,COUNT,SALT,QUESTION,problem
from assemble import digest

FIRST = 4
MORE = 150-FIRST
LATER = 20
EVENTS = MORE+1+LATER


def stamp(state):
    f = hashlib.sha256()
    for key,x in state._asdict().items():
        f.update(f"{key} {x.dtype} {list(x.shape)}".encode())
        f.update(x.contiguous().numpy().tobytes())
    return f.hexdigest()


def inventory(agent,manifest):
    sample = torch.load(io.BytesIO(agent.snapshot()),map_location="cpu",weights_only=True)
    assert set(sample)=={"identity","format","state"} and sample["identity"]==agent.id
    assert sample["format"]==FORMAT
    actual = agent.state._asdict()
    assert {k:v.numel() for k,v in actual.items()}==manifest
    assert actual.keys()==sample["state"].keys()
    for k,v in sample["state"].items():
        assert v.dtype==actual[k].dtype and torch.equal(v,actual[k])
        assert v.numel()*v.element_size()==v.untyped_storage().nbytes()


def action(agent,hand,frame):
    at,down = agent.tick(hand,frame)
    assert torch.isfinite(at).all() and at.dtype==torch.float32
    return at,[*at[0].tolist(),bool(down[0])]


def future(agent,hand,frame):
    rows,hashes = [],[stamp(agent.state)]
    output = hashlib.sha256()
    def run(count,picture):
        nonlocal hand
        for _ in range(count):
            hand,z = action(agent,hand,picture)
            rows.append(z)
            output.update(hand.numpy().tobytes())
            output.update(bytes([z[2]]))
            hashes.append(stamp(agent.state))
    run(MORE,frame)
    said = agent.hear(QUESTION,None)
    output.update(json.dumps(said).encode())
    hashes.append(stamp(agent.state))
    run(LATER,None)
    assert len(rows)==EVENTS-1 and len(hashes)==EVENTS+1
    return dict(states=hashes,outputs=output.hexdigest(),answer=list(said),path=rows)


def handover(agent,manifest,frame,start,statement,request):
    agent.new()
    s = agent.hear(statement,None)
    p = agent.hear(request,frame)
    hand,path = start,[]
    for _ in range(FIRST):
        hand,z = action(agent,hand,frame)
        path.append(z)
    inventory(agent,manifest)
    buf = agent.snapshot()
    return (dict(voice=[list(s),list(p)],path=path,continued=future(agent,hand,frame)),
            dict(state=buf,position=hand.clone()))


def reference(agent,fields,seed,folder):
    rows,starts,pixels,fp = problem(seed)
    original = []
    for i,row in enumerate(rows):
        visible = pixels[i:i+1].clone()
        pair = []
        for j,statement in enumerate(row["statements"]):
            rec,boundary = handover(agent,fields,visible,starts[i:i+1],statement,row["request"])
            original.append(rec)
            # Only the model snapshot, visible display and current position.
            # No target position, first messages or previous world.
            pair.append(boundary)
        torch.save(dict(pixels=visible,pair=pair),folder/f"world{i}.pt")
    return dict(original=original,inputs=fp)


def resume(agent,fields,visible,pair,i,mode):
    if mode=="empty":
        agent.new()
    else:
        agent.restore(pair[i if mode=="same" else 1-i]["state"])
    inventory(agent,fields)
    return future(agent,pair[i]["position"].clone(),visible)


def independent(agent,fields,folder):
    worlds = {k:[] for k in ("same","exchange","empty")}
    for i in range(COUNT):
        item = torch.load(folder/f"world{i}.pt",map_location="cpu",weights_only=True)
        assert set(item)=={"pixels","pair"} and len(item["pair"])==2
        assert all(set(q)=={"state","position"} for q in item["pair"])
        for mode in worlds:
            for j in (0,1):
                worlds[mode].append(resume(agent,fields,item["pixels"],item["pair"],j,mode))
    return worlds


@torch.inference_mode()
def run(name,stage):
    assert name in NAMES
    setup("cpu")
    torch.set_num_threads(1)
    before = load_json(HERE/"results"/"B1p"/f"B1_{name}_package_result.json")
    agent = Desk.open(WORK/"preview"/"B1"/f"{name}.pt")
    assert agent.id[:32]==before["identity"] and name==agent.name
    assert digest(agent.network.net.state_dict())==before["model_hash"]
    assert before["checked"]["exact"] and before["checked"]["perturbed"]
    folder = FOLDER/name
    folder.mkdir(parents=True,exist_ok=True)
    entry = dict(name=name,identity=before["identity"],started=clock(),salt=SALT,
                 stage=stage,fields=before["state"])
    if stage=="save":
        entry.update(reference(agent,before["state"],int(name[1]),folder))
    else:
        assert stage=="load"
        entry.update(independent(agent,before["state"],folder))
    assert digest(agent.network.net.state_dict())==before["model_hash"]
    entry["ended"] = clock()
    save_json(WORK/f"B1s_{name}_{stage}_result.json",entry,compact=True)
    print(clock(),name,stage,"complete",flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("names",nargs="*",default=NAMES)
    parser.add_argument("--stage",choices=("both","save","load"),default="both")
    args = parser.parse_args()
    if args.stage=="both":
        for phase in ("save","load"):
            subprocess.run([sys.executable,"-I","-B","-u",str(Path(__file__).resolve()),
                            *args.names,"--stage",phase],check=True)
    else:
        for label in args.names:
            run(label,args.stage)
