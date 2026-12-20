"""Recompute both KEEPER decisions, including the failed arms, with the raw answers local."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import json
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from ribbon_port import SheetAlphabet
from keeper_run import score,sources
from keeper_cases import (ARMS,SEED,deck,stamp,RIDGE,CAP,POLICIES)
from refrain_cases import simple


def emit():
    from tokenizers import Tokenizer
    root=report.DATA
    book=root/"v2books/edition1/alphabet.json"
    if not book.exists():
        return
    codec=Tokenizer.from_file(str(book))
    alphabet=SheetAlphabet(book)
    test=deck(True)
    sets=defaultdict(list)
    for phase in ("prior","after"):
        for i in (1,2,3):
            for arm in ARMS:
                key=arm+str(i)
                sub=Path("v2keeper"+phase+key)
                folder=root/sub
                if not (folder/"result.json").exists():
                    continue
                d=report.read(sub/"result.json")
                cfg=d["settings"]
                meta=dict(phase=phase,arm=arm,seed=i)
                assert all(cfg[k]==v for k,v in meta.items())
                assert cfg["study"]==stamp() and cfg["code"]==sources() and d["restored"]
                assert (cfg["ridge"],cfg["max_pieces"],cfg["control_seed"])==(RIDGE,CAP,SEED)
                assert cfg["total_state"]==2*cfg["base_state"]+1
                assert (cfg["training"],cfg["test"])==(384,96)
                arm_source=Path(("v2refrainfit" if phase=="prior" else "v2spindlefit")+key)
                last=report.read(arm_source/"progress.jsonl",True)[-1]
                assert last["kind"]=="finished" and cfg["proof"]["sha256"]==last["sha256"]
                assert cfg["proof"]["alphabet"]==sha256(book.read_bytes()).hexdigest()
                def verified(name,tag):
                    raw=(folder/name).read_bytes()
                    assert sha256(raw).hexdigest()==d[tag]
                    return raw
                m=np.frombuffer(verified("terminals.f32","parameters"),dtype="<f4")
                z=np.frombuffer(verified("reward.f64","reward"),dtype="<f8")
                assert np.isfinite(m).all() and np.isfinite(z).all()
                assert len(m)==2*cfg["gate_weights"] and len(z)==1536
                assert abs(float(z.mean())-d["learning"]["reward_mean"])<1.e-9
                assert d["learning"]["contacts"]==cfg["gate_weights"]
                records=json.loads(verified("paths.private","responses"))
                metrics,gates=score(test,records)
                assert metrics==d["score"] and gates==d["decision"]
                sets["settings"].append(dict(**meta,**{k:v for k,v in cfg.items() if k not in
                          ("code","proof","phase","seed","arm")},**cfg["code"],**d["learning"],
                          training_seconds=d["training_seconds"],testing_seconds=d["testing_seconds"],
                          fitted=d["parameters"],rewards=d["reward"],replies=d["responses"],
                          model=last["sha256"],restored=d["restored"]))
                sets["decisions"].extend(dict(**meta,**r) for r in gates)
                for name in POLICIES:
                    sets["panels"].append(dict(**meta,policy=name,**metrics[name]))
                    for r,v in zip(test,records[name],strict=True):
                        out=v["output"]
                        ids=out["ids"]
                        assert all(8<=x<4096 and bool(alphabet.mask[x]) for x in ids)
                        assert codec.decode([x-8 for x in ids])==out["text"]
                        assert out["reason"]=="end" or len(ids)==CAP
                        ended=int(out["reason"]=="end")
                        right=int(ended and simple(out["text"])==simple(r["expected"]))
                        sets[phase+str(i)].append(dict(**meta,policy=name,id=r["id"],field=r["field"],
                               frame=r["frame"],change=r["change"],long=r["long"],
                               first=v["first"],second=v["second"],end=ended,exact=right,
                               blocked=out["blocked"],words=len(out["text"].split()),pieces=len(ids),
                               output=sha256(out["text"].encode()).hexdigest()))
    for key,rows in sets.items():
        if rows:
            report.output("keeper_"+key+".csv",rows)
    print("KEEPER",len(sets["settings"]),"fits,",len(sets["decisions"]),"policy tests")


if __name__=="__main__":
    emit()
