"""UNDERPRINT. Post-run checks against the selected repeated error and both sealed parents."""
import json
import math
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from underprint_cases import (PARENT,TAG,STUDY,ARM,SEED,PHASE,J,BRANCHES,SPLIT,symbol,
                       prepare,summary,INTERVALS,BACKGROUNDS,CONDITIONS,MARKS,LIMIT)
from underprint_run import design,CAP
from longview_scores import proof,ALPHABET,SheetAlphabet,have,verify_names


def stages(trace):
    frames=["delay"+str(n) for n in INTERVALS]+[k+"_"+q for k in ("change","sham") for q in ("asked","done")]
    assert len(trace)==len(frames)*len(BRANCHES)
    table={(r["stage"],r["branch"]):r for r in trace}
    for pos,frame in enumerate(frames):
        for key,(bg,name) in zip(BRANCHES,CONDITIONS,strict=True):
            z=table[frame,key]
            differences=[v for k,v in z.items() if k.startswith("block")]
            assert differences and all(math.isfinite(v) and v>=0 for v in differences)
            assert max(differences)==z["maximum"]
            if name==MARKS[0]:
                assert z["maximum"]==0
            elif pos==0:
                assert z["maximum"]>0
        if pos<4:
            for mark in MARKS:
                cur=[table[frame,k]["maximum"] for k,c in zip(BRANCHES,CONDITIONS,strict=True) if c[1]==mark]
                assert len(cur)==len(BACKGROUNDS)
    key="delay"+str(INTERVALS[-1])
    return dict(remaining=sum(table[key,k]["maximum"]>0 for k in BRANCHES),
                residual=max(table[key,k]["maximum"] for k in BRANCHES))


def contents(codec,port):
    sub=Path(TAG)
    parent=Path(PARENT)
    previous=Path(STUDY)
    meta=report.read(parent/"settings.json")
    verify_names(parent,"untouched",codec,port)
    doc=report.read(parent/"untouched.json")
    answers=json.loads((report.DATA/parent/"untouched.private").read_bytes())
    prior=json.loads((report.DATA/previous/"replies.private").read_bytes())
    assert symbol(prior)==report.read(previous/"result.json")["answers"]
    arms=prepare(codec,answers[J],prior)
    cfg=report.read(sub/"settings.json")
    assert cfg==design(proof(parent/"settings.json"),doc,answers,arms,prior)
    parameters=dict(**{k:v for k,v in cfg.items() if k!="policy"},**cfg["policy"])
    if not have(sub/"result.json"):
        return parameters,None
    record=report.read(sub/"result.json")
    out=json.loads((report.DATA/sub/"replies.private").read_bytes())
    assert symbol(out)==record["answers"]
    assert record["config"]==proof(sub/"settings.json")
    assert record["model"]==meta["origin"]["sha256"]
    assert record["step"]==SPLIT and record["same"]==LIMIT and record["n"]==len(BRANCHES)
    assert record["seconds"]>0 and record["restart"]==1
    for k in ("prefix","start","state"):
        assert len(record[k])==64
    assert len(record["ends"])==2
    for packet in out.values():
        for reply in packet.values():
            ids=reply["ids"]
            assert len(ids)<=CAP and all(8<=p<len(port.mask) and port.mask[p] for p in ids)
            assert reply["reason"]==("limit" if len(ids)==CAP else "end")
            assert reply["text"]==codec.decode([j-8 for j in ids])
    table,score=summary(prior,out)
    assert (record["counts"],record["score"])==(table,score)
    total=dict(arm=ARM,seed=SEED,phase=PHASE,case=J,receipt=proof(sub/"result.json"),
          answers=record["answers"],seconds=record["seconds"],verified=record["same"],
          prefix=record["prefix"],state=record["state"],restart=record["restart"],
          **score,**stages(record["trace"]))
    return parameters,(table,total,record["trace"])


def emit():
    if not have(Path(TAG)/"settings.json"):
        return
    from tokenizers import Tokenizer
    alpha=Path("v2books/edition1/alphabet.json")
    assert proof(alpha)==ALPHABET
    codec=Tokenizer.from_file(str(report.DATA/alpha))
    port=SheetAlphabet(report.DATA/alpha)
    parameters,result=contents(codec,port)
    report.output("underprint_setup.csv",[parameters])
    if result:
        table,total,trace=result
        report.output("underprint_replies.csv",table)
        report.output("underprint_state.csv",trace)
        report.output("underprint_check.csv",[total])
    print("UNDERPRINT",int(result is not None))


if __name__=="__main__":
    emit()
