"""Assemble the allowlisted, private HINGE training inputs after local checks.

This tool creates no connection. Use an empty location outside Git. The
frozen parent snapshots and the practice streams are not for distribution.
"""
import argparse
from hashlib import sha256,file_digest
import json
from pathlib import Path
import sys
import tarfile

sys.path.insert(0,str(Path(__file__).resolve().parent))
from hinge_train import FAMILIES,sources,STEPS,TICKS,BATCH


def digest(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def get(path):
    return json.loads(path.read_bytes())


def allowed(root):
    home=Path(__file__).resolve().parent
    members={}
    code=sources()

    def add(name,src,expect):
        if src.is_symlink() or not src.is_file() or name in members or src.resolve()!=src:
            raise ValueError("Unexpected member")
        if digest(src)!=expect:
            raise ValueError("Source differs from its receipt")
        members[name]=(src,expect)

    ref=get(root/"v2spindleprebareballadlarge1"/"settings.json")
    assert {k:v for k,v in ref["code"].items() if k!="spindle_train"}=={k:v for k,v in code.items() if k!="hinge_train"}
    code["spindle_train"]=ref["code"]["spindle_train"]
    for stem,checksum in code.items():
        add(stem+".py",home/(stem+".py"),checksum)
    add("reference.f32",root/"v2refrainfitbareballadlarge1"/"parameters.f32",ref["origin"])
    for seed in range(1,4):
        for family in FAMILIES:
            m=get(root/("v2hingecontrol"+str(seed))/(family+".json"))
            assert m["script"]==digest(home/"hinge_fixture.py") and m["code"]==sources()
            assert {t["mode"] for t in m["rows"]}==({"bare","once"} if family=="balladlarge" else {"bare"})
            for row in m["rows"]:
                assert row["seed"]==seed and row["family"]==family and row["training_updates"]==0
                assert row["exact"] and row["before_clip"]>0
                stem=row["mode"]+family+str(seed)
                d=root/("v2spindlefit"+stem)
                event=json.loads((d/"progress.jsonl").read_bytes().splitlines()[-1])
                parent=get(d/"settings.json")
                assert parent["code"]==ref["code"] and parent["count"]==row["net"]
                assert (d/"arrived").is_file() and event["kind"]=="finished" and event["through"]==10240
                assert event["sha256"]==row["initial_weights"]
                add(stem+".f32",d/"parameters.f32",event["sha256"])
        prev=root/("v2spindledata"+str(seed))
        old=get(prev/"settings.json")
        if seed==1:
            add(prev.name+"/settings.json",prev/"settings.json",ref["package"])
            add(prev.name+"/stream.u16",prev/"stream.u16",ref["data"])
        d=root/("v2hingedata"+str(seed))
        m=get(d/"settings.json")
        assert old["sha256"]==m["previous"] and old["test"]==m["first"]
        assert (m["seed"],m["steps"],m["ticks"],m["batch"],m["kept"],m["overlap"])==(seed,STEPS,TICKS,BATCH,14,0)
        add(d.name+"/settings.json",d/"settings.json",digest(d/"settings.json"))
        for key,ext in (("sha256","stream.u16"),("rival","rival.u16")):
            add(d.name+"/"+ext,d/ext,m[key])
    assert len(members)==39
    return members


def check(path,items):
    with tarfile.open(path,"r") as f:
        scanned=f.getmembers()
        if sorted(q.name for q in scanned)!=sorted(items):
            raise ValueError("Archive inventory")
        for q in scanned:
            assert q.isfile() and (q.mode,q.uid,q.gid,q.uname,q.gname,q.mtime)==(0o600,0,0,"","",0)
            with f.extractfile(q) as b:
                if file_digest(b,"sha256").hexdigest()!=items[q.name][1]:
                    raise ValueError("Readback differs")
    assert path.stat().st_size+sum(v[0].stat().st_size*2 for k,v in items.items()
           if k.endswith(".f32") and k!="reference.f32")+49725440<5_000_000_000
    return dict(files={k:v[1] for k,v in items.items()},header=digest(path),count=len(items),
                code=items["hinge_train.py"][1],size=path.stat().st_size)


def prepare(root):
    root=root.resolve(strict=True)
    assert not any((p/".git").exists() for p in (root,*root.parents))
    items=allowed(root)
    out=root/"v2hingeinput"
    data=out/"course.tar"
    record=out/"summary.json"
    if not out.exists():
        out.mkdir()
        with tarfile.open(data,"x",format=tarfile.USTAR_FORMAT) as f:
            for key,(src,_) in sorted(items.items()):
                info=tarfile.TarInfo(key)
                info.mode=0o600
                info.size=src.stat().st_size
                with src.open("rb") as b:
                    f.addfile(info,b)
        verified=check(data,items)
        with record.open("x",encoding="ascii") as f:
            json.dump(verified,f,sort_keys=True,allow_nan=False)
    else:
        assert not out.is_symlink() and data.resolve()==data and record.resolve()==record
        verified=check(data,items)
        assert verified==get(record)
    print(json.dumps({k:v for k,v in verified.items() if k!="files"},sort_keys=True))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    prepare(cli.parse_args().root)
