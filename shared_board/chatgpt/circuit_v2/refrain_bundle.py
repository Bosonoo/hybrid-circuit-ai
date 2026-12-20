"""Create the numeric REFRAIN training package on a private volume.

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
from refrain_train import FILES,FAMILIES,ALPHABET,STEPS,TICKS,BATCH,digest,signature,sources,store

EXPECTED={"balladlarge":51851552,"briefbase":4983808,"equalres":4965376}


def selection(root):
    sources_here=sources()
    for k in FILES:
        yield k+".py",Path(__file__).with_name(k+".py"),sources_here[k]
    for i in (1,2,3):
        base="v2refraindata"+str(i)
        home=root/base
        sf=home/"settings.json"
        cfg=json.loads(sf.read_bytes())
        assert cfg["seed"]==i and cfg["alphabet"]==ALPHABET
        assert (cfg["steps"],cfg["ticks"],cfg["batch"])==(STEPS,TICKS,BATCH)
        assert cfg["holds"]==239 and cfg["excluded_names"]==12 and cfg["overlap"]==0
        assert (home/"stream.u16").stat().st_size==cfg["bytes"]==2*BATCH*(STEPS*TICKS+1)
        assert len(sf.read_bytes())<30000 and not re.search(rb'[/\\@]',sf.read_bytes())
        yield base+"/settings.json",sf,digest(sf)
        yield base+"/stream.u16",home/"stream.u16",cfg["sha256"]
        for family in FAMILIES:
            tag=family+str(i)
            parent,=root.glob("v2workspace*/"+tag+".f32")
            match=json.loads(parent.with_suffix(".json").read_bytes())
            check=match["plan"]["config"]
            assert check["count"]==EXPECTED[family] and check["alphabet"]==ALPHABET
            assert check["seed"]==i and check["kind"]==FAMILIES[family][1]
            assert match["progress"][-1]["kind"]=="finished"
            assert parent.stat().st_size==4*EXPECTED[family]
            yield tag+".f32",parent,match["progress"][-1]["sha256"]


def build(root):
    assert root.is_absolute() and root.resolve()==root and root.is_dir()
    target=root/"v2refraininput"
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
    assert len(listing)==len(FILES)+15 and 860000000<size<880000000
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
