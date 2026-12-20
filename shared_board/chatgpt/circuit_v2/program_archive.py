"""Archive exact language source versions, including intermediate fits.

The default check and restore need only the public tree. Build is for the
experimental checkout with the original privately retained packets.
No training array, checkpoint or model output is copied. No code is run.
"""
import argparse
import ast
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import re
import sys
import tarfile

HERE=Path(__file__).resolve().parent
METRICS=HERE/"metrics"
FILES=HERE/"recipes"
NAME=re.compile(r"[a-z][a-z0-9_]{0,51}")
MODULE=re.compile(r"(?:book_[a-z_]+|desk_words)\.py")


def mark(b):
    return sha256(b).hexdigest()


def destination(module,checksum):
    if not MODULE.fullmatch(module) or not re.fullmatch("[0-9a-f]{64}",checksum):
        raise ValueError("outside public module list")
    return FILES/(module[:-3]+"_"+checksum[:16]+".txt")


def table(label,rows):
    view=StringIO(newline="")
    w=csv.DictWriter(view,fieldnames=list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    (METRICS/label).write_bytes(view.getvalue().encode("utf-8"))


def rows(label):
    with (METRICS/label).open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def validate(raw,name,expected):
    if mark(raw)!=expected or len(raw)>100000 or b"\r" in raw:
        raise ValueError("source integrity")
    ast.parse(raw.decode("utf-8"),filename=name)


def build():
    sys.path.insert(0,str(HERE))
    from book_pack import PROGRAMS,REFUSE,ROOT
    from book_bundle import EXAM
    from report import DATA
    parts=[]
    variants={}
    hashes={}
    packets=sorted(ROOT.glob("*/code.tar"))+[ROOT/"editionfirst/inputs.tar"]
    for p in packets:
        label=p.parent.name
        assert NAME.fullmatch(label)
        m=json.loads(p.with_name("manifest.json").read_bytes())
        selected={k:v for k,v in m["files"].items() if k.endswith(".py")}
        assert selected and set(selected)<=set(PROGRAMS+EXAM)
        assert p.name=="inputs.tar" or selected==m["files"]
        with p.open("rb") as f:
            import hashlib
            assert hashlib.file_digest(f,"sha256").hexdigest()==m["header"]
        seen=set()
        with tarfile.open(p,"r:") as packet:
            for entry in packet:
                name=entry.name
                if name not in selected:
                    assert label=="editionfirst" and name.startswith("data/")
                    continue
                assert entry.isfile() and entry.size<=100000 and name not in seen
                seen.add(name)
                raw=packet.extractfile(entry).read()
                checksum=selected[name]
                validate(raw,name,checksum)
                if re.search(REFUSE,raw.decode("utf8")):
                    raise ValueError("review required")
                dest=destination(name,checksum)
                assert variants.setdefault(dest,raw)==raw
                parts.append(dict(packet=label,archive=m["header"],module=name,sha256=checksum,
                                  source=dest.name))
        assert seen==set(selected)
        hashes[label]=selected
    fits=[]
    for p in sorted(DATA.glob("v2workspace*/*.json")):
        if not re.fullmatch("[a-z][a-z0-9]+",p.stem):
            continue
        doc=json.loads(p.read_bytes())
        if not isinstance(doc,dict) or not isinstance(doc.get("plan"),dict):
            continue
        c=doc["plan"].get("config",{})
        if not isinstance(c,dict) or not isinstance(c.get("code"),dict):
            continue
        codes=c["code"]
        assert codes and all(k in PROGRAMS+EXAM for k in codes)
        options=[tag for tag,listing in hashes.items() if codes.items()<=listing.items()]
        assert options, p.stem
        assert re.fullmatch("[0-9a-f]{64}",doc["plan"]["hash"])
        fits.append(dict(run=p.stem,seed=c["seed"],plan=doc["plan"]["hash"],
                         included=" ".join(sorted(codes)),compatible=" ".join(options)))
    assert len({row["run"] for row in fits})==len(fits)
    FILES.mkdir(exist_ok=True)
    assert not FILES.is_symlink()
    for dest,raw in variants.items():
        if dest.exists():
            if dest.is_symlink() or dest.read_bytes()!=raw:
                raise ValueError("existing source differs")
        else:
            with dest.open("xb") as f:
                f.write(raw)
    table("program_packets.csv",parts)
    table("program_fits.csv",fits)
    print(len(variants),"source versions",sum(map(len,variants.values())),"bytes")


def local_history():
    # The local trainer had no remote packet. Pin it independently so it
    # can be reproduced without weakening the full directory comparison.
    version="e7e3eb4b7088e290d6ae9c914bb1fa3a0fc940aebb7e2ae4892dd81b731fb655"
    dest=FILES/("tableaur_train_"+version[:16]+".txt")
    if dest.is_symlink() or not dest.is_file():
        raise ValueError("missing historical trainer")
    validate(dest.read_bytes().replace(b"\r\n",b"\n"),"tableaur_train.py",version)
    return {dest}


def verified():
    packets={}
    inventory=local_history()
    for item in rows("program_packets.csv"):
        label=item["packet"]
        assert NAME.fullmatch(label)
        m=item["module"]
        expected=item["sha256"]
        dest=destination(m,expected)
        assert dest.name==item["source"] and not dest.is_symlink()
        inventory.add(dest)
        code=dest.read_bytes().replace(b"\r\n",b"\n")
        validate(code,m,expected)
        group=packets.setdefault(label,{})
        assert m not in group
        group[m]=code
    if inventory!=set(FILES.glob("*.txt")):
        raise ValueError("unlisted file")
    records=rows("program_fits.csv")
    for r in records:
        modules=r["included"].split()
        codes={tuple(mark(packets[k][m]) for m in modules) for k in r["compatible"].split()}
        assert len(codes)==1
    print("verified",len(packets),"packets",len(inventory),"versions",len(records),"fit records")
    return packets


def restore(packet,folder):
    dest=Path(folder).resolve()
    if HERE in dest.parents or dest==HERE or dest.exists():
        raise ValueError("choose an unused directory outside this project")
    dest.mkdir(exist_ok=False)
    for name,raw in packet.items():
        if not MODULE.fullmatch(name):
            raise ValueError("invalid module")
        with (dest/name).open("xb") as f:
            f.write(raw)
        assert (dest/name).read_bytes()==raw
    print("restored",len(packet),"Python modules into new directory")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--build",action="store_true")
    cli.add_argument("--restore")
    cli.add_argument("--out",type=Path)
    args=cli.parse_args()
    if args.build:
        build()
    packs=verified()
    if args.restore or args.out:
        if not args.out or args.restore not in packs:
            cli.error("give a packet and a new output directory")
        restore(packs[args.restore],args.out)
