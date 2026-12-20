"""Read actual, verified HINGE alternative histories from a local experiment."""
from pathlib import Path
import argparse
import json
from hashlib import sha256
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from hinge_cases import lock,SETS,rows,score,original,mark,ROLES

ARMS={"onceballadlarge":"52M with one read","bareballadlarge":"52M circuit",
      "barebriefbase":"5M circuit","bareequalres":"5M GRU"}
PHASES={"original":"Previous training","plain":"Paired examples","rival":"Pairs and extra penalty"}


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def checked(path,task,conditions):
    setup=path/"settings.json"
    receipt=read(path/(task+".json"))
    raw=path/(task+".private")
    assert receipt["mode"]==task and receipt["config"]==digest(setup)
    assert receipt["sha256"]==digest(raw)
    saved=read(raw)
    values=[]
    for row,tape,prior in zip(conditions,saved,receipt["rows"],strict=True):
        grades=score(row,task,tape)
        assert grades==prior
        def out(msg):
            return [msg["text"],msg["reason"]]
        replies={k:list(map(out,tape[k])) for k in ("apply","leave")}
        values.append(dict(first=out(tape["open"]),**replies,marks=grades))
    return dict(sha=receipt["sha256"],runs=values)


def build(root,name,arms,seeds):
    assert re.fullmatch("[a-z0-9_]+",name)
    assert len(set(arms))==len(arms) and len(set(seeds))==len(seeds)
    seal=lock()
    reserve=mark()
    requests=original()
    stimuli={k:list(rows(k)) for k in SETS}
    data=dict(sets=stimuli,phases=PHASES,arms={k:ARMS[k] for k in arms},seeds=seeds,questions=ROLES,models={})
    count=0
    for seed in seeds:
        for arm in arms:
            for phase in PHASES:
                path=root/("v2hinge"+phase+arm+str(seed))
                cfg=read(path/"settings.json")
                assert cfg["choices"]==requests and cfg["supplement"]==reserve and cfg["test"]==seal
                assert cfg["version"]+cfg["model"]==arm+str(seed) and cfg["phase"]==phase and cfg["seed"]==seed
                assert {"hinge_cases","hinge_load","hinge_run","spindle_cases"}<=cfg["program"].keys()
                for module,proof in cfg["program"].items():
                    assert re.fullmatch("[a-z0-9_]+",module)
                    assert digest(Path(__file__).with_name(module+".py"))==proof
                key=arm+str(seed)+phase
                data["models"][key]={task:checked(path,task,s) for task,s in stimuli.items()}
                count+=sum(map(len,stimuli.values()))
    payload=json.dumps(data,ensure_ascii=True,separators=(",",":"),allow_nan=False)
    payload=payload.replace("<",r"\u003c").replace(">",r"\u003e").replace("&",r"\u0026")
    template=Path(__file__).with_name("hinge_turns.html").read_text(encoding="utf8")
    assert template.count("__PAYLOAD__")==1
    output=template.replace("__PAYLOAD__",payload).encode()
    folder=root/"private_readings"
    folder.mkdir(exist_ok=True)
    dst=folder/(name+".html")
    if dst.exists():
        assert dst.read_bytes()==output
    else:
        with dst.open("xb") as f:
            f.write(output)
    print(name,count,len(output),sha256(output).hexdigest())


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("name")
    cli.add_argument("--arms",nargs="+",choices=tuple(ARMS),default=list(ARMS))
    cli.add_argument("--seeds",nargs="+",type=int,choices=(1,2,3),default=[1,2,3])
    build(**vars(cli.parse_args()))
