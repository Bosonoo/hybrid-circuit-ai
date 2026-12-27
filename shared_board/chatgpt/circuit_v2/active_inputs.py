"""Read-only inputs for repeated writer tests on a machine with a slow secondary disk.

python -I -B active_inputs.py INPUTS TRIALS
Use INPUTS/v2inlet27 as the TRIALS argument for BROCADE, CROSSWEAVE,
CHANGEOVER and BOBBIN only. No write targets in those studies are moved.
The original training and checkpoint checks still run for each use.
"""
from pathlib import Path
import hashlib,sys,json,shutil


def names():
    for i in (1,2,3):
        for folder,n in ((f"v2damask{i}/residual",1024),(f"v2broadloom/prior/v2loom{i}/joint",2048)):
            for name in ("fit.json","pre.json","step100.json","step100.pt",f"step{n}.json",f"step{n}.pt"):
                yield folder+"/"+name


def read(path):
    assert path.resolve()==path and path.is_file() and 0<path.stat().st_size<(4<<20)
    before=path.stat()
    b=path.read_bytes()
    assert len(b)==before.st_size and before.st_mtime_ns==path.stat().st_mtime_ns
    return b


def check(home,out):
    for folder in (home,out):
        assert folder==folder.resolve() and folder.is_dir() and not any((s/".git").exists() for s in (folder,*folder.parents))
    assert shutil.disk_usage(home).free>18*2**30
    dest=home/"v2inlet27"
    assert dest.resolve()==dest and not(out.is_relative_to(dest)or dest.is_relative_to(out))
    table={}
    for name in names():
        from_path=out/name
        raw=read(from_path)
        to=dest/name
        assert to==to.resolve()and to.is_relative_to(dest)
        if not to.exists():
            to.parent.mkdir(parents=True,exist_ok=True)
            with to.open("xb")as f:f.write(raw)
        assert read(to)==raw
        table[name]=[len(raw),hashlib.sha256(raw).hexdigest()]
    assert len(table)==36
    mark=json.dumps(table,sort_keys=True,indent=1).encode()
    receipt=dest/"verified.json"
    if not receipt.exists():
        with receipt.open("xb")as f:f.write(mark)
    assert read(receipt)==mark
    print("Matched active inputs",len(table),sum(x[0]for x in table.values()),hashlib.sha256(mark).hexdigest())


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    check(*map(Path,sys.argv[1:3]))
