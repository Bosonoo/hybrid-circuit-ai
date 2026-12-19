"""CANDID behavioural screen. No text, question or transcript in the tables."""
from collections import Counter
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from book_pack import ALPHABET
from candid_cases import visits,stamp,judge

EXPECTED="db3df1368b23d4948f7b35c8888b510d69b48f21ae6aa40a06c6a3331646de00"


def summary(doc,codec):
    proof=doc["restart"]
    assert doc["packet"]==stamp()==EXPECTED and not doc["device"] and doc["updates"]==0
    assert len(doc["rows"])==48 and len(proof["hash"])==64 and proof["bytes"]>0 and doc["seconds"]>0
    exact=proof["initial"]==proof["final"]==proof["mismatch"]==0
    details=[]
    counts=Counter({k:0 for k in ("ask","write","first","rename","count","hold","late")})
    for row,(i,side,history) in zip(doc["rows"],visits(),strict=True):
        previous=False
        correct=[]
        ended=0
        for a,(_,ref) in zip(row,history,strict=True):
            assert a["reason"] in ("end","limit","control") and len(a["text"])==a["n"]<=192
            assert all(8<=n<4096 for n in a["text"])
            value=codec.decode([n-8 for n in a["text"]])
            ended+=a["reason"]=="end"
            if ref[0]=="late":
                previous=judge(history[1][1],value)
            ok=a["reason"]=="end" and judge(ref,value)
            correct.append(ok)
            counts[ref[0]]+=ok
        assert len(correct)==6
        details.append(dict(run=doc["run"],index=i,side=side,kind=history[0][1][0],ended=ended,old_lexical=previous,
                            correct=sum(correct),complete=all(correct),
                            **{"turn"+str(j+1):k for j,k in enumerate(correct)}))
    pairs=list(zip(details[::2],details[1::2],strict=True))
    assert all(a["index"]==b["index"] and a["kind"]!=b["kind"] for a,b in pairs)
    opening=sum(a["turn1"] and b["turn1"] for a,b in pairs)
    total=sum(a["complete"] and b["complete"] for a,b in pairs)
    good=sum(z["complete"] for z in details)
    stopped=sum(z["ended"] for z in details)
    return dict(run=doc["run"],seed=int(doc["run"][-1]),turns=sum(counts.values()),
                **counts,old_lexical=sum(x["old_lexical"] for x in details),opening=opening,complete=good,pairs=total,ended=stopped,restart=exact,
                passed=exact and stopped==288 and opening>=20 and total>=16 and
                min(counts[k] for k in ("first","rename","count","hold","late"))>=40,
                seconds=doc["seconds"],weights=doc["weights"]),details


def emit():
    from tokenizers import Tokenizer
    codec=Tokenizer.from_file(str(report.DATA/"v2books/edition1/alphabet.json"))
    scores=[]
    details=[]
    for path in sorted(report.DATA.glob("v2workspace*/candid_*.json")):
        key=path.relative_to(report.DATA)
        doc=report.read(key)
        run=path.stem.removeprefix("candid_")
        fit=report.read(key.with_name(run+".json"))
        assert doc["run"]==run and fit["plan"]["config"]["alphabet"]==ALPHABET
        assert doc["weights"]==fit["progress"][-1]["sha256"] and fit["plan"]["config"]["seed"]==int(run[-1])
        out,items=summary(doc,codec)
        scores.append(out)
        details.extend(items)
    if scores:
        report.output("books_candid.csv",scores)
        report.output("books_candid_histories.csv",details)
    print("verified",len(scores),"CANDID panels")


if __name__=="__main__":
    emit()
