"""CARBON public replay and matched lexical checks. Do not export generated strings."""
from pathlib import Path
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from carbon_run import design
from carbon_cases import (TAG,PARENT,SEED,PHASE,ARM,J,BRANCHES,SPLIT,symbol,prepare,effects,
                          overlap,REPLIES,LIMIT,N)
from longview_scores import proof,ALPHABET,SheetAlphabet,verify_names,have,ARMS,ALL,CAP


def checked(codec,port):
    sub=Path(TAG)
    cfg=report.read(sub/"settings.json")
    parent=Path(PARENT)
    meta=report.read(parent/"settings.json")
    doc=report.read(parent/"untouched.json")
    answers=json.loads((report.DATA/parent/"untouched.private").read_bytes())
    suffixes,sites=prepare(codec,answers[J])
    assert cfg==design(proof(parent/"settings.json"),doc,answers,suffixes,sites)
    evidence=report.read(sub/"result.json")
    out=json.loads((report.DATA/sub/"replies.private").read_bytes())
    assert symbol(out)==evidence["answers"]
    assert evidence["config"]==proof(sub/"settings.json")
    assert evidence["model"]==meta["origin"]["sha256"]
    assert evidence["step"]==SPLIT and evidence["same"]==LIMIT and evidence["n"]==N
    assert evidence["seconds"]>0 and evidence["restart"]==1
    for k in ("prefix","start","state"):
        assert len(evidence[k])==64
    assert len(evidence["ends"])==2
    for packet in out.values():
        for reply in packet.values():
            ids=reply["ids"]
            assert len(ids)<=CAP and all(8<=p<len(port.mask) and port.mask[p] for p in ids)
            assert reply["reason"]==("limit" if len(ids)==CAP else "end")
            assert reply["text"]==codec.decode([j-8 for j in ids])
    table=effects(answers[J],out)
    assert evidence["counts"]==table
    rows={x["branch"]:x for x in table}
    def copies(k,v):
        r=rows[k]
        return int(r["change"]==r["discussion"]==v)
    flag=int(copies("a","a") and copies("b","b") and
             not any(rows[k]["other_damage"] for k in ("a","b")))
    total=dict(arm=ARM,seed=SEED,phase=PHASE,case=J,n=1,signal=flag,
               restored=copies("restore","r"),early=copies("early","a"),late=copies("late","a"),
               n_edits=N,aligned=evidence["same"],restart=evidence["restart"],seconds=evidence["seconds"],
               base=doc["sha256"],source=cfg["parent"],state=evidence["state"],answers=evidence["answers"])
    return table,[total]


def emit():
    from tokenizers import Tokenizer
    alpha=Path("v2books/edition1/alphabet.json")
    if not have(alpha):
        return
    assert proof(alpha)==ALPHABET
    codec=Tokenizer.from_file(str(report.DATA/alpha))
    port=SheetAlphabet(report.DATA/alpha)
    details,groups=[],[]
    for i in (1,2,3):
        for arm in ARMS:
            for phase in ALL:
                sub=Path(f"v2longview{phase}{arm}{i}")
                if not have(sub/"untouched.json"):
                    continue
                settings=report.read(sub/"settings.json")
                assert settings["phase"]==phase and settings["seed"]==i
                assert settings["version"]+settings["model"]==arm+str(i)
                verify_names(sub,"untouched",codec,port)
                raw=json.loads((report.DATA/sub/"untouched.private").read_bytes())
                meta=dict(arm=arm,seed=i,phase=phase)
                rows=overlap(raw)
                details.extend(dict(**meta,**r) for r in rows)
                for p in ("change","sham"):
                    block=[r for r in rows if r["path"]==p]
                    assert len(block)==12
                    sums={k:sum(r[k] for r in block) for k in ("correct","single_wrong","occurs",
                            "own_only","twin_only","twin","introduced","first_answers","agree")}
                    groups.append(dict(**meta,path=p,n=len(block),**sums))
    if details:
        report.output("carbon_history.csv",details)
        report.output("carbon_overlap.csv",groups)
    result=have(Path(TAG)/"result.json")
    if result:
        table,summary=checked(codec,port)
        report.output("carbon_replay.csv",table)
        report.output("carbon_check.csv",summary)
    print("CARBON",len(groups)//2,"writers",int(result),"intervention")


if __name__=="__main__":
    emit()
