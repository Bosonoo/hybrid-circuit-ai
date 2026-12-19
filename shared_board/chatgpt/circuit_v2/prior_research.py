"""Cross-check earlier private results against their original public summaries.

This does not modify either V1 checkout. Use the private working data directory
containing round2 and round3. The other argument is an independent V1 checkout.
"""
import argparse
import csv
import hashlib
from io import StringIO
import json
import os
from pathlib import Path
import re
import subprocess
import sys

OLD="3b00e633232ba84256217456da3c3c8320e5a10b"
BASE=Path(__file__).resolve().parent


def read(p):
    return json.loads(p.read_bytes())


def signature(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def results(src,pub):
    counted=set()
    rows=[]
    root=pub/"round3"/"results"
    for part in ("R3HR","R3I","R3IR"):
        branch=src/"round3"/part
        for file in sorted(branch.rglob("*_sequence_result.json")):
            role=re.fullmatch(part+r"([AF]?)([0-9]+)_([CG][123])_sequence_result.json",file.name)
            variant,salt,name=role.groups()
            a=read(file)
            summaries=root/part/(name+".json")
            b=read(summaries)
            if part=="R3HR":
                assert not variant
                match,=[item for item in b["visits"] if item["salt"]==int(salt)]
            else:
                match=b["controls"][variant]["U"]
                assert match["salt"]==int(salt)
            assert set(a)-set(match)=={"blobs","started","ended","meta","panels"}
            assert set(match)-set(a)=={"salt","passed"}
            common=set(a).intersection(match)
            assert all(a[k]==match[k] for k in common)
            examples=file.with_name(file.name.replace("_result","_examples"))
            samples=read(examples)
            assert len(samples)==2 and all(type(x["complete"]) in (bool,int) for x in samples)
            counted.update((file,examples))
            rows.append(dict(study=part,model=name,setting=variant,salt=salt,n=a["n"],
                             complete=a["complete"],quiet=a["quiet"],quiet_n=a["quiet_n"],
                             passed=match["passed"],equal_fields=len(common),
                             sampled=len(samples),sample_successes=sum(int(x["complete"]) for x in samples),
                             source=signature(file),sample=signature(examples),
                             aggregate=signature(summaries)))
    assert len(rows)==42
    raw=src/"round3"/"probe_out.csv"
    probe=read(root/"R3K.json")["probe"]
    with raw.open(encoding="utf8",newline="") as f:
        reader=csv.reader(f)
        assert list(next(reader))==probe["columns"]
        trials=[v[:4]+list(map(float,v[4:])) for v in reader]
    assert len(trials)==80 and sorted(trials)==sorted(probe["fresh"])
    counted.add(raw)
    all_files={f for f in (src/"round3").rglob("*") if f.suffix in {".csv",".json",".jsonl"}}
    assert counted==all_files
    print("Round three",len(counted),"non-weight records",len(rows),"equal results",len(trials),"clock rows")
    sheet=StringIO(newline="")
    out=csv.DictWriter(sheet,fieldnames=list(rows[0]),lineterminator="\n")
    out.writeheader()
    out.writerows(rows)
    return sheet.getvalue().encode("utf8")


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--old",type=Path,required=True)
    cli.add_argument("--data",type=Path,required=True)
    cli.add_argument("--round2",action="store_true")
    cli.add_argument("--record",action="store_true")
    args=cli.parse_args()
    if not __debug__:
        raise RuntimeError("assertions required")
    board=args.old.resolve()/"shared_board"/"chatgpt"
    def confirm():
        head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=board).decode().strip()
        assert head==OLD
        assert not subprocess.check_output(["git","status","--porcelain","--","."],cwd=board)
    confirm()
    if args.round2:
        env=dict(os.environ,CIRCUIT_WORK=str(args.data.resolve()/"round2"))
        subprocess.run([sys.executable,"-I","-B","archive_check.py","--compare"],
                       cwd=board/"round2",env=env,check=True)
    table=results(args.data.resolve(),board)
    target=BASE/"metrics"/"earlier_sequence_audit.csv"
    if args.record:
        target.write_bytes(table)
    else:
        assert target.read_bytes()==table
    confirm()


if __name__=="__main__":
    main()
