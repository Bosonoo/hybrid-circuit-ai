"""Repeat R3SLOW in fresh processes, reading the pinned old tree only.

Run from this directory. The previous private fits are required. Provide
the other checkout root via --source. Only fresh private outputs are used.
No data from this process becomes an input of V2.
"""
import argparse
import csv
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import release

COMMIT="3b00e633232ba84256217456da3c3c8320e5a10b"
TREE="59228dce6fbae9846b517051c2dd08bb7de050f3"
WHERE="shared_board/chatgpt/round3"
TAGS=("C1","G1","C2","G2","C3","G3")


def save(name,doc):
    with name.open("x",encoding="utf-8",newline="\n") as h:
        json.dump(doc,h,indent=2,allow_nan=False)
        h.write("\n")


def pinned(source):
    def git(*cmd):
        return subprocess.check_output(["git","-C",str(source),*cmd],text=True).strip()
    assert git("rev-parse","HEAD:"+WHERE)==TREE
    assert not git("status","--porcelain","--untracked-files=all","--",WHERE)
    path=source/WHERE
    tracked=set(git("ls-files","--",WHERE).splitlines())
    assert all(WHERE+"/"+f.name in tracked for f in path.glob("*.py"))
    return path


def imports(old):
    sys.path.insert(0,str(old))
    os.environ["CIRCUIT_NETS"]=str(release.ARCHIVE)
    import slow_days as days
    import slow_report as report
    import slow_contact as contact
    torch.set_num_threads(1)
    assert days.HERE==old and report.HERE==old
    return days,report,contact


def score(old,root,tag):
    _,report,contact=imports(old)
    data=dict(tag=tag,days=[json.loads((root/f"d{d}/R3SLOW/live/day{d}.json").read_bytes())
                           for d in (1,2,3)])
    get=report.read
    calls=[]
    def actual(folder,name):
        if name==tag+"_test.json":
            calls.append(name)
            return data
        assert name in (tag+"_base.json",tag+"_fit.json")
        return get(folder,name)
    report.read=actual
    results,intervals=report.scores(tag)
    assert calls==[tag+"_test.json"]
    with (contact.OUT/contact.CODE/"per_panel.csv").open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    comparisons=[]
    for r in results:
        ref,=[x for x in rows if x["model"]+x["seed"]==tag and int(x["salt"])==r["salt"]]
        assert set(ref)==set(r)
        differences={k:float(r[k])-float(ref[k]) for k in ref if k not in ("model","failed")}
        mismatch={k:v for k,v in differences.items() if abs(v)>1.e-5}
        matched=not mismatch and ref["failed"]==r["failed"]
        comparisons.append(dict(salt=r["salt"],matched=matched,discrepancies=mismatch,
            maximum=max(map(abs,differences.values())),previous=int(ref["passed"])))
    save(root/"slow_zero.json",dict(tag=tag,baseline=COMMIT,stats=results,comparison=comparisons,
         intervals=intervals,day_time=[d["ended"]-d["started"] for d in data["days"]],
         os_input=False,usd=0))
    for r,c in zip(results,comparisons,strict=True):
        print(tag,r["salt"],[r[k] for k in ("main2_recall","main3_old","main3_changed","main3_added",
             "main2_joint","main3_joint","passed")],c["matched"],c["maximum"],flush=True)


def run(a):
    path=a.source.resolve(strict=True)
    assert not release.HOME.is_relative_to(path)
    assert re.fullmatch("[a-zA-Z0-9_-]{2,70}",a.name)
    root=release.HOME/a.name
    assert not root.is_symlink() and root.resolve().parent==release.HOME
    os.environ["CIRCUIT_NETS"]=str(release.ARCHIVE)
    if a.phase:
        here=root/f"d{a.phase}"
        where=here/"R3SLOW"/"live"
        assert where.is_dir() and where.resolve().is_relative_to(root)
        expected=set() if a.phase==1 else {v+str(a.phase-1)+".npy" for v in ("main","raw")}
        assert {x.name for x in where.iterdir()}==expected
        old=path/WHERE
        assert subprocess.check_output(["git","-C",str(path),"rev-parse","HEAD:"+WHERE],text=True).strip()==TREE
        release.verify()
        days,_,cm=imports(old)
        days.HOME=here
        cm.verify(int(a.tag[-1]))
        days.phase(a.tag,"cpu",where,a.phase)
        return
    root.mkdir(exist_ok=False)
    old=pinned(path)
    release.verify()
    save(root/"settings.json",dict(at=datetime.now(timezone.utc).isoformat(),tag=a.tag,
        seed=int(a.tag[-1]),commit=COMMIT,tree=TREE,device="cpu",threads=1,
        source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),os_input=False,usd=0))
    for d in (1,2,3):
        target=root/f"d{d}"/"R3SLOW"/"live"
        target.mkdir(parents=True,exist_ok=False)
        if d>1:
            for arm in ("main","raw"):
                name=arm+str(d-1)+".npy"
                source=root/f"d{d-1}"/"R3SLOW"/"live"/name
                with source.open("rb") as a1,(target/name).open("xb") as a2:
                    shutil.copyfileobj(a1,a2)
        subprocess.run([sys.executable,"-I","-B","-u",str(Path(__file__).resolve()),
            "--source",str(path),"--tag",a.tag,"--name",a.name,"--phase",str(d)],check=True)
    score(old,root,a.tag)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--name",required=True)
    p.add_argument("--tag",choices=TAGS,required=True)
    p.add_argument("--phase",type=int,choices=(1,2,3))
    run(p.parse_args())
