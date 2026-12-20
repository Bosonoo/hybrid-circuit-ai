"""Count JOTRLEX from the recorded model choices and source data."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from jotlex_cases import (FIELDS,exams,trace,signature,result,collapse,LIMIT,
                          STEPS,BATCH,TICKS,ORDER)


def emit():
    from tokenizers import Tokenizer
    root=report.DATA
    alphabet=root/"v2books/edition1/alphabet.json"
    if not alphabet.exists():
        return
    token=Tokenizer.from_file(str(alphabet))
    def enc(s):
        return [i+8 for i in token.encode(s).ids]
    def fingerprint(p):
        return sha256(p.read_bytes()).hexdigest()
    deck=list(exams())
    tag=signature(deck)
    checks=[]
    cells=[]
    main=[]
    lexical=[]
    byseed={}
    for seed in (1,2,3):
        sub=Path("v2jotrdata"+str(seed))
        if not (root/sub/"settings.json").exists():
            continue
        m=report.read(sub/"settings.json")
        assert m["seed"]==seed and m["alphabet"]==fingerprint(alphabet)
        packed=root/sub/"stream.u16"
        assert fingerprint(packed)==m["sha256"]
        tr=trace(np.fromfile(packed,dtype="<u2").reshape(STEPS,BATCH,TICKS+1),enc)
        for j,key in enumerate(sorted(tr)):
            lexical.append(dict(seed=seed,ordinal=j,noun_sha256=sha256(key.encode()).hexdigest(),
                                position_in=len(enc(" "+key)),position_out=len(enc(key)),**tr[key]))
        detail=[]
        for f in ("rivetbase","drainbase","briefbase","equalres"):
            run=f+str(seed)
            where=Path("v2jotrlex"+run)
            if not (root/where/"result.json").exists():
                continue
            src=report.read(Path("v2jotrtune"+run)/"result.json")
            assert src["updates"]==1600 and src["config"]["data"]==m["sha256"]
            d=report.read(where/"result.json")
            cfg=d["settings"]
            assert (cfg["run"],cfg["seed"],cfg["stream"])==(run,seed,m["sha256"])
            assert (cfg["alphabet"],cfg["parameter"],cfg["limit"])==(m["alphabet"],src["sha256"],LIMIT)
            for name,proof in cfg["script"].items():
                assert fingerprint(Path(__file__).with_name(name+".py"))==proof
            assert cfg["cases"]==tag and d["trace"]==signature(tr)
            private=(root/where/"replies.private").read_bytes()
            assert sha256(private).hexdigest()==d["sha256"]
            saved=json.loads(private)
            observations={}
            for r,a in zip(deck,saved,strict=True):
                assert a["stop"] in ("none","empty","invalid","limit","sent")
                assert 0<=a["open"]<4096 and -1<=a["back"]<4096
                percept=(r["q"],r["page"])
                y=(a["open"],a["back"],a["stop"],a["reply"])
                assert observations.setdefault(percept,y)==y
            assert len(observations)==cfg["subjects"]
            reportrows=[result(r,tr,enc,a) for r,a in zip(deck,saved,strict=True)]
            assert reportrows==d["rows"]
            summary,panels=collapse(reportrows)
            assert summary==d["main"] and panels==d["cells"]
            meta=dict(run=run,seed=seed)
            checks.append(dict(**{k:v for k,v in cfg.items() if k!="script"},**cfg["script"],
                               trace=d["trace"],replies=d["sha256"]))
            first=report.read(Path("v2jotlex"+run)/"result.json")
            assert first["settings"]["cases"]==cfg["cases"]
            a=first["main"]
            gains={g+"_delta":summary[g+"_object"]-a[g+"_object"] for g in ORDER}
            passed=(gains["withheld_delta"]>=16 and gains["invented_delta"]>=16 and
                    gains["familiar_delta"]>=-4)
            main.append(dict(**meta,**summary,**gains,passed=passed))
            cells.extend(dict(**meta,**p) for p in panels)
            detail.extend(dict(**meta,**r) for r in reportrows if not r["hidden"])
        if detail:
            byseed[seed]=detail
    for suffix,rows in [("settings",checks),("counts",lexical),("decisions",main),("panels",cells)]:
        if rows:
            report.output("jotrlex_"+suffix+".csv",rows)
    for seed,rows in byseed.items():
        report.output("jotrlex_visible"+str(seed)+".csv",rows)
    print("JOTRLEX",len(checks),"fits,",len(cells),"breakdowns")


if __name__=="__main__":
    emit()
