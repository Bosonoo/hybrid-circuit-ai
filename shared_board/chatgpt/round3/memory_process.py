"""R3ZS. Two process boundaries. Only the binary state crosses a boundary."""
import argparse
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time

import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from memory_session import Session,TAGS,HOME,digest,trace
from spelling_train import reserved,novel,ROLES
from long_visit import picture,SIZES,save

SALT=443863
COUNT=32
PUBLIC=HERE/"results"/"R3ZS"


def stories():
    used=reserved()
    r=random.Random(SALT)
    out=[]
    for i in range(COUNT):
        roles=r.sample(ROLES,5)
        names=[novel(r,used,r.randint(8,12)) for _ in range(6)]
        old=r.choice(("on","off"))
        new="off" if old=="on" else "on"
        j,k=divmod(i%16,4)
        desc,path=picture(j,k)
        small="a "+list(SIZES)[(j+2)%4]+" "+desc.split(" ",2)[-1]
        def line(which,word):
            return f"your {roles[which]}'s name is {names[word]}."
        def tell(which,word):
            q=line(which,word)
            edit=which!=word
            return (("Actually, my " if edit else "My ")+q[5:],"Okay, "+q,"edit" if edit else "tell")
        def ask(which,word,label,follow=False):
            text="Please say that name." if follow else f"What is my {roles[which]}'s name?"
            return (text,"Y"+line(which,word)[1:],label)
        # The teacher defines fresh references. Only the user's strings
        # travel into respond. The judge never supplies the reply prefix.
        intro=[tell(0,0),tell(1,1),(f"The light is {old}.",f"Okay, the light is {old}.","start_light"),
               (f"My picture is {small}.",f"Okay, your picture is {small}.","plan"),
               tell(2,2),tell(3,3)]
        second=[ask(3,3,"follow_one",True)]
        second.extend(ask(z,z,"recall") for z in r.sample(range(4),4))
        affected=r.sample(range(4),2)
        second.extend([tell(affected[0],4),("I flip the switch.","Okay.","flip"),
                       (f"Make it {list(SIZES)[j]}.",f"Okay, your picture is {desc}.","resize"),
                       tell(affected[1],5)])
        third=[ask(affected[1],5,"follow_two",True)]
        for key in r.sample(range(4),4):
            altered=key in affected
            third.append(ask(key,affected.index(key)+4 if altered else key,
                             "changed" if altered else "old"))
        third.extend([(f"What is my {roles[4]}'s name?","I don't know.","missing"),
                      ("Is the light on?",("Yes" if new=="on" else "No")+f", the light is {new}.","light"),
                      ("Draw my picture.",f"Your picture is {desc}: {path}","draw")])
        assert all(line(a,b).startswith("your ") for a,b in enumerate(range(4)))
        out.append([intro,second,third])
    return out


def panel(phase):
    material=stories()
    events=(1,2,3) if phase==0 else (2,) if phase==4 else (phase,)
    for day in events:
        seq=[s[day-1] for s in material]
        if phase==4:
            seq=[s[:5] for s in seq]
        for t,block in enumerate(zip(*seq,strict=True)):
            yield day,t,block


def stamp(value):
    return digest(json.dumps(value,separators=(",",":")).encode()).hex()


def stage(tag,phase,folder,dev):
    torch.set_num_threads(1)
    model=Session(tag,COUNT,dev=dev)
    if phase in (2,3):
        model.restore((folder/f"{phase-1}.cstate").read_bytes())
    before=digest(model.dump()).hex()
    logs=[]
    start=int(time.time())
    for day,i,block in panel(phase):
        prompts=[v[0] for v in block]
        answers,limits,heard=model.respond(prompts)
        record=dict(day=day,i=i,input=stamp(prompts),target=stamp(block),lines=answers,
                    limits=limits,heard=heard,after=digest(model.dump()).hex())
        logs.append(record)
    if phase in (1,2):
        (folder/f"{phase}.cstate").write_bytes(model.dump())
    summary=dict(phase=phase,tag=tag,model=model.identity.hex(),body=model.size//COUNT,
                 bytes=len(model.dump()),before=before,stream=logs,started=start,ended=int(time.time()))
    (folder/f"read_{phase}.json").write_text(json.dumps(summary),encoding="utf8")
    print(tag,"process",phase,len(logs),"steps",summary["ended"]-start,flush=True)


def score(evidence):
    steady,first,second,third,fresh=evidence
    assert [v["phase"] for v in evidence]==list(range(5))
    for k in ("tag","model","body","bytes"):
        assert len({v[k] for v in evidence})==1
    assert first["before"]==fresh["before"]==steady["before"]
    checks=[]
    for early,late in ((first,second),(second,third)):
        checks.append(early["stream"][-1]["after"]==late["before"])
    split=first["stream"]+second["stream"]+third["stream"]
    checks.extend(a==b for a,b in zip(steady["stream"],split,strict=True))
    tally={}
    successes=[True]*COUNT
    verify=True
    for part in evidence:
        phase=part["phase"]
        for (day,idx,batch),record in zip(panel(phase),part["stream"],strict=True):
            assert (day,idx)==(record["day"],record["i"])
            assert stamp([v[0] for v in batch])==record["input"] and stamp(batch)==record["target"]
            assert len(record["lines"])==len(record["limits"])==len(record["heard"])==COUNT
            verify &= not any(record["limits"])
            for i,((question,gold,skill),reply,cap) in enumerate(zip(
                    batch,record["lines"],record["limits"],strict=True)):
                if phase==0:
                    continue
                if phase==4:
                    skill="empty_"+skill
                right=(not cap and reply==gold)
                if skill=="draw":
                    assert trace(gold)
                    if right:
                        assert trace(reply)==trace(gold)
                tally.setdefault(skill,[]).append(int(right))
                if skill in ("follow_one","recall","old","changed","missing","light","draw","follow_two"):
                    successes[i] &= right
    tally["joint"]=[int(v) for v in successes]
    rates={k:100*sum(v)/len(v) for k,v in tally.items()}
    assert len(tally["recall"])==4*COUNT and len(tally["changed"])==len(tally["old"])==2*COUNT
    targets=dict(follow_one=50,follow_two=50,recall=80,old=70,changed=80,light=80,draw=80,missing=90)
    status={k:rates[k]>=bar for k,bar in targets.items()}
    status.update(parity=all(checks),advantage=rates["recall"]>=rates["empty_recall"]+50,no_limit=verify)
    return dict(tag=steady["tag"],seed=int(steady["tag"][1]),salt=SALT,percent=rates,checks=status,
                passed=all(status.values()),comparisons=checks,bits=tally,evidence=evidence)


def run(tag,dev):
    from spelling_test import verify
    verify(int(tag[1]))
    root=HOME/"R3ZS"
    root.mkdir(parents=True,exist_ok=True)
    assert not root.resolve().is_relative_to(HERE.parents[2])
    with tempfile.TemporaryDirectory(dir=root) as job:
        folder=Path(job)
        for phase in (1,2,3,0,4):
            subprocess.run([sys.executable,"-I","-B","-u",str(Path(__file__).resolve()),
                            "--tag",tag,"--phase",str(phase),"--folder",job,"--device",dev],check=True)
        evidence=[json.loads((folder/f"read_{n}.json").read_text()) for n in range(5)]
    q=score(evidence)
    save(PUBLIC/(tag+".json"),q)
    print(tag,q["percent"],q["passed"],flush=True)


def report():
    from topic_report import write
    rows=[]
    for tag in TAGS:
        data=json.loads((PUBLIC/(tag+".json")).read_text())
        q=score(data["evidence"])
        assert tag==data["tag"] and q==data
        row=dict(model=tag[0],seed=q["seed"],**q["percent"],comparisons=sum(q["comparisons"]),
                 failed="|".join(k for k,v in q["checks"].items() if not v),passed=int(q["passed"]))
        rows.append(row)
        print(row)
    write(PUBLIC/"per_panel.csv",rows)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--device",default="cuda")
    cli.add_argument("--tag",choices=TAGS)
    cli.add_argument("--jobs",nargs="+",choices=TAGS)
    cli.add_argument("--phase",type=int,choices=range(5))
    cli.add_argument("--folder",type=Path)
    cli.add_argument("--report",action="store_true")
    opts=cli.parse_args()
    if opts.phase is not None:
        assert opts.tag and opts.folder and opts.folder.resolve().is_relative_to((HOME/"R3ZS").resolve())
        stage(opts.tag,opts.phase,opts.folder,opts.device)
    if opts.jobs:
        for tag in opts.jobs:
            run(tag,opts.device)
    if opts.report:
        report()
