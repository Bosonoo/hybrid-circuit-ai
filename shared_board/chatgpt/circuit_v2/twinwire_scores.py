"""Recount TWINWIRE strictly from actual free replies and reference packets."""
import re
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from twinwire import pairs,packet,ARMS,REGEX
import witness_scores
from book_exam import normal
from book_pack import ALPHABET
import report

PACKET="e838d90aaf186fe31778991abb94d36c9b71a71f53cf6df285611bb0fcea8db5"


def check(value,key):
    assert value["reason"] in ("end","control","limit") and 0<=value["n"]<=96
    return value["reason"]=="end" and normal(value["text"])==normal(key)


def summary(run,records,baseline):
    assert len(records)==128
    for family in ("repeat","role"):
        by={k:dict(own=0,donor=0,both=0,changed=0,both_donor=0,source_pairs=0,same_pair=0,stopped=0)
            for k in ARMS}
        whole=mismatch=distance=0
        for sample,test in zip(records,pairs(),strict=True):
            f,j,inputs=test
            assert (sample["family"],sample["example"])==(f,j)
            if f!=family:
                continue
            distance+=2
            words=[g for _,g in inputs]
            values=sample["answers"]
            assert set(values)==set(ARMS) and all(len(q)==2 for q in values.values())
            own=values["intact"]
            whole+=sum(a!=b for a,b in zip(values["whole"],reversed(own),strict=True))
            good=all(check(v,k) for v,k in zip(own,words,strict=True))
            if f=="role":
                mismatch+=sum(check(v,k)!=baseline[q] for v,(q,k) in zip(own,inputs,strict=True))
            for arm,seq in values.items():
                a=by[arm]
                right=sum(check(v,k) for v,k in zip(seq,words,strict=True))
                donor=sum(check(v,k) for v,k in zip(seq,reversed(words),strict=True))
                assert donor+right<=2
                a["own"]+=right
                a["donor"]+=donor
                a["both"]+=right==2
                a["stopped"]+=sum(v["reason"]=="end" for v in seq)
                a["changed"]+=sum(v!=w for v,w in zip(seq,own,strict=True))
                a["source_pairs"]+=good
                a["both_donor"]+=good and donor==2
                a["same_pair"]+=normal(seq[0]["text"])==normal(seq[1]["text"])
        assert distance==128
        for arm,x in by.items():
            yield dict(run=run,group=family,arm=arm,n=128,**x,whole_error=whole,
                       archived_difference=mismatch if family=="role" else "",
                       control=not whole and mismatch<=.01*distance)


def grade(left,right):
    def delta(rows):
        assert len(rows)==4 and {r["arm"] for r in rows}==set(ARMS)
        p={r["arm"]:r for r in rows}
        return (p["intact"]["own"]-p["clear"]["own"],p["bank"]["donor"]-p["intact"]["donor"])
    lost,gain=delta(left)
    erased,replaced=delta(right)
    controls=all(r["control"] for r in left+right)
    numeric=controls and lost>=.15*128 and gain>=.2*128 and max(abs(erased),abs(replaced))<=.02*128
    return dict(lost=lost,gain=gain,off_lost=erased,off_gain=replaced,controls=controls,numeric=numeric)


def emit():
    paths=sorted(report.DATA.glob("v2workspace*/twin_*.json"))
    if not paths:
        return
    assert packet()==PACKET
    from tokenizers import Tokenizer
    alphabet=report.DATA/"v2books/edition1/alphabet.json"
    codec=Tokenizer.from_file(str(alphabet))
    rows=[]
    for p in paths:
        name=p.stem.removeprefix("twin_")
        if not re.fullmatch(REGEX,name):
            continue
        k=p.relative_to(report.DATA)
        doc=report.read(k)
        parent=report.read(k.with_name(name+".json"))
        orig=report.read(k.with_name("witness_"+name+".json"))
        assert doc["run"]==name and doc["packet"]==PACKET
        assert orig["packet"]==witness_scores.PACKET and parent["plan"]["config"]["alphabet"]==ALPHABET
        assert doc["weights"]==orig["weights"]==parent["progress"][-1]["sha256"]
        assert 0<doc["seconds"]<=300 and not doc["os_input"] and not doc["update"]
        old={}
        for (role,_,q,y,_),out in zip(witness_scores.cases(),orig["rows"],strict=True):
            if role in witness_scores.ROLE:
                reason,ids=out[0]
                old[q]=reason=="end" and normal(codec.decode([i-8 for i in ids]))==normal(y)
        assert len(old)==128
        for row in summary(name,doc["rows"],old):
            rows.append(dict(row,seconds=doc["seconds"],weights=doc["weights"]))
    if not rows:
        return
    report.output("books_twinwire.csv",rows)
    verdicts=[]
    for width in ("base","wide"):
        for family in ("repeat","role"):
            for a,b in (("rivet","drain"),("bind","pool")):
                group=[]
                for i in (1,2,3):
                    l,r=[[q for q in rows if q["run"]==part+width+str(i) and q["group"]==family] for part in (a,b)]
                    if l and r:
                        group.append(dict(width=width,task=family,on=a,off=b,seed=i,**grade(l,r)))
                outcome=("pending" if len(group)<3 else "screen met" if all(s["numeric"] for s in group) else "failed")
                verdicts.extend(dict(row,decision=outcome) for row in group)
    if verdicts:
        report.output("books_twinwire_pairs.csv",verdicts)
    print("compared",len(rows),"state interventions")


if __name__=="__main__":
    emit()
