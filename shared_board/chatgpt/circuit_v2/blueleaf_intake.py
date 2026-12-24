"""BLUELEAF. Distil local source and split audits to a fixed aggregate receipt.

No source or encoded examples, content keys, prompts, generated text or paths
are exported. Only a receipt free of per-history fields crosses to the index.
"""
from pathlib import Path
import sys
import json
import hashlib
import math
sys.path.insert(0,str(Path(__file__).resolve().parent))
import blueleaf_schedule as d
from blueleaf_schedule import src, pages


def capture(root,split):
    raw=src.verified(root,split)
    m=pages.manifest(root,split)
    dest=pages.rootdir(root,split)
    selected=d.proofs(root,split)
    assert sum(m["count"].values())==raw["counts"]["accepted"]
    assert selected["counts"]["eligible"]==m["rows"]
    assert sum(g["visits"]for g in m["parts"])==m["rows"]
    stats=[]
    for seed in range(1,4):
        pack,sign=d.course(root,split,seed)
        summary=sign["summary"]
        assert summary["visits"]==selected["counts"]["train"]
        assert summary["active"]==selected["counts"]["active"]
        assert summary["labels"]==selected["counts"]["labels"]
        assert 0<=pack.windows*10*256-summary["active"]<10*(256+int(pack.rows[:,2].max()))
        stats.append(dict(seed=seed,windows=summary["windows"],cross=summary["cross"],
                          layout=sign["layout"],audit=summary["digest"]))
    lengths={int(k):int(v)for k,v in m["windows"].items()}
    assert sum(lengths.values())==m["rows"]
    eligible=[k for k,n in lengths.items()for _ in range(n)]
    eligible.sort()
    quantiles={f"q{x}":eligible[math.ceil(x*.01*len(eligible))-1]for x in (50,90,95,99,100)}
    code={f:src.digest(Path(__file__).with_name(f+".py"))for f in
          ("blueleaf_intake","blueleaf_pages","blueleaf_schedule","blueleaf_stream","blueleaf_cases")}
    return dict(name=split,release=src.REV,programs=code,raw=raw["raw_sha256"],
                size=raw["size"],scanned=raw["rows"],chunks=len(raw["pieces"]),
                elapsed=raw["seconds"],screening=raw["counts"],encoded=m["count"],
                partitions=m["parts"],windows=quantiles,counts=selected["counts"],seating=stats,
                alphabet=pages.ALPHABET,withheld=d.PROTECTED,material=d.seal(m),selection=d.seal(selected))


def main(root,home,files):
    dest=src.private(home)/"v2blueleaf"
    dest.mkdir(exist_ok=True)
    for split in files:
        assert split in d.FILES
        receipt=capture(root,split)
        out=dest/f"{split}.json"
        if not out.exists():src.saved(out,receipt)
        assert src.release(out)==receipt
        print(split,src.digest(out),receipt["scanned"],receipt["counts"],receipt["windows"])


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize and len(sys.argv)>3
    main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3:])
