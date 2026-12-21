"""Resolve the three live paths that moved between enumeration and reading at snapshot 51."""
from pathlib import Path
import sys
import csv
import json
import hashlib
sys.path.insert(0,str(Path(__file__).resolve().parent))
from evidence_audit import key,DATA
import report

TARGETS={"settings.json":"b10e151131242b7d","proof.json":"9d8e243d0a182080","steps.jsonl":"61090d7b4e634a49"}
RUN="ordinarybarebriefbase3"


def capture():
    rows=[]
    temp=Path("v2portagehome"+RUN)
    for name,identity in TARGETS.items():
        matches=[]
        for phase in ("pre","fit"):
            for slot in sorted((DATA/temp).glob(phase+"*")):
                source=slot.relative_to(DATA)/"work"/name
                if key(source)[-1]!=identity:
                    continue
                target=Path("v2portage"+phase+RUN)
                path=DATA/target/name
                final=(DATA/target/"approved.json").read_bytes()
                assert final==(slot/"verified.json").read_bytes()
                proof=json.loads(final)
                raw=path.read_bytes()
                sha=hashlib.sha256(raw).hexdigest()
                assert not (DATA/source).exists() and path.is_file()
                if name=="steps.jsonl":
                    assert sha==proof["steps"]
                else:
                    data=json.dumps(json.loads(raw),sort_keys=True,allow_nan=False).encode()
                    assert hashlib.sha256(data).hexdigest()==proof[path.stem]
                matches.append(dict(previous=identity,now=key(target/name)[-1],phase=phase,
                  study=target.name,record=path.stem,length=len(raw),digest=sha,
                  receipt=hashlib.sha256(final).hexdigest()))
        assert len(matches)==1
        rows.extend(matches)
    return rows


if __name__=="__main__":
    rows=capture()
    f="relocated_51.csv"
    if "--build" in sys.argv:
        original={v["id"] for p in (report.HERE/"metrics").glob("evidence_inventory*.csv")
                  for v in csv.DictReader(p.open(encoding="utf8")) if v["state"]=="unavailable"}
        assert set(TARGETS.values())==original
        report.output(f,rows)
    with (report.HERE/"metrics"/f).open(encoding="utf8") as inp:
        assert list(csv.DictReader(inp))==[{k:str(v) for k,v in r.items()} for r in rows]
    print("Matched",len(rows),"previous paths to verified outputs",sorted({r["study"] for r in rows}))
