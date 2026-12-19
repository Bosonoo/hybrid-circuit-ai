"""Check the held command words and unfamiliar names against each public training split."""
from hashlib import sha256
from pathlib import Path
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

from manuscript_cases import cases,REQUESTS
from vocabulary_audit import HOME,ROOT,GROUPS,digest,ALPHABET,occurrences
from overlap_text import normalized
import report


def inspect(source,n):
    label=f"{source}_{n:03d}"
    folder=HOME/label
    meta=json.loads((folder/"manifest.json").read_bytes())
    assert meta["alphabet"]==ALPHABET and digest(ROOT/(label+".u16"))==meta["input"]
    raw=(folder/"words").read_bytes()
    assert sha256(raw).hexdigest()==meta["files"]["words"]
    words=b" "+raw
    cache={}
    for row in cases():
        record=dict(source=source,part=n,index=row["index"],input_sha=meta["input"])
        for name in ("name",*REQUESTS,"read"):
            needle=b" ".join(normalized(row[name].encode("ascii"))).decode("ascii")
            assert needle
            if needle not in cache:
                cache[needle]=occurrences(words,needle)
            record[name]=cache[needle]
        yield record


def main():
    groups=sys.argv[1:] or ["chat","fiction","salon","ballads","pages","dispatch"]
    rows=[]
    for g in groups:
        assert g in GROUPS
        part=[r for n in range(GROUPS[g]) for r in inspect(g,n)]
        print(g,[sum(r[key] for r in part) for key in ("name",*REQUESTS,"read")],flush=True)
        rows.extend(part)
    report.output("manuscript_inventory.csv",rows)


if __name__=="__main__":
    main()
