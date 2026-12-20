"""Create the numeric ORCHARD training package on a private volume.

Only the allowlisted training modules, sealed lesson arrays, non-textual
lesson descriptors and flat parent weights enter the tar. Its contents are
private. No optimizer snapshots, replies, test examples or alphabet file.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import tarfile

sys.path.insert(0,str(Path(__file__).resolve().parent))
from orchard_train import FILES,FAMILIES,ALPHABET,STEPS,TICKS,BATCH,digest,signature,sources,store

EXPECTED={"bareballadlarge":51851552,"onceballadlarge":52037152,"barebriefbase":4983808,"bareequalres":4965376}


from spindle_bundle import selection as original
from orchard_cases import mark


def selection(root):
    # Keep one SPINDLE reference split to verify the training environment.
    for name,path,key in original(root):
        if not name.startswith(("v2spindledata2/","v2spindledata3/")):
            yield name,path,key
    yield "orchard_train.py",Path(__file__).with_name("orchard_train.py"),sources()["orchard_train"]
    for i in (1,2,3):
        base="v2orcharddata"+str(i)
        home=root/base
        sf=home/"settings.json"
        cfg=json.loads(sf.read_bytes())
        previous=json.loads((root/("v2spindledata"+str(i))/"settings.json").read_bytes())
        assert cfg["previous"]==previous["sha256"] and cfg["displaced"]==previous["parts"][3]["sha256"]
        assert cfg["seed"]==i and cfg["alphabet"]==ALPHABET and cfg["reserve"]==mark()
        assert cfg["questions"]>0 and cfg["names"]==40 and cfg["overlap"]==0
        assert cfg["row"]==3 and cfg["lines"][3]=="orchard"
        assert all(a==b for j,(a,b) in enumerate(zip(cfg["parts"],previous["parts"],strict=True)) if j!=3)
        assert (cfg["steps"],cfg["batch"],cfg["ticks"])==(STEPS,BATCH,TICKS)
        assert (home/"stream.u16").stat().st_size==cfg["bytes"]==2*BATCH*(STEPS*TICKS+1)
        assert (home/"rival.u16").stat().st_size==2*(STEPS*TICKS+1)
        assert len(sf.read_bytes())<30000 and not re.search(rb'[/\\@]',sf.read_bytes())
        yield base+"/settings.json",sf,digest(sf)
        for key,name in (("sha256","stream.u16"),("rival","rival.u16")):
            yield base+"/"+name,home/name,cfg[key]


def build(root):
    assert root.is_absolute() and root.resolve()==root and root.is_dir()
    target=root/"v2orchardinput"
    output=target/"course.tar"
    listing={}
    size=0
    payload=list(selection(root))
    for k,path,sha in payload:
        assert k not in listing and path.is_file() and not path.is_symlink()
        assert re.fullmatch(r"[0-9a-f]{64}",sha)
        assert digest(path)==sha
        listing[k]=sha
        size+=path.stat().st_size
    assert len(listing)==len(FILES)+24 and 1660000000<size<1760000000
    target.mkdir()
    with tarfile.open(output,"x",format=tarfile.USTAR_FORMAT) as sink:
        for k,path,_ in payload:
            header=tarfile.TarInfo(k)
            header.size=path.stat().st_size
            header.mode=0o600
            with path.open("rb") as f:
                sink.addfile(header,f)
    with tarfile.open(output,"r:") as archive:
        assert archive.getnames()==list(listing)
        for m in archive:
            assert m.isreg() and m.uid==m.gid==m.mtime==0
            assert not m.uname and not m.gname and m.mode==0o600
            with archive.extractfile(m) as src:
                assert hashlib.file_digest(src,"sha256").hexdigest()==listing[m.name]
    manifest=dict(size=output.stat().st_size,header=digest(output),count=len(listing),
                  code=signature(sources()),files=listing)
    store(target/"summary.json",manifest)
    print(manifest["code"],manifest["header"],manifest["count"],manifest["size"])


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    build(cli.parse_args().root)
