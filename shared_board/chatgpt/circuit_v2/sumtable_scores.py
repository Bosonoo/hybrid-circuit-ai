"""Digest only. Never publish decoded answers, context or private paths."""
from pathlib import Path
from collections import defaultdict
import sys,re
sys.path.insert(0,str(Path(__file__).resolve().parent))
from sumtable_run import scripts,paths,deck,w,decode,Tokenizer,examiner
from sumtable_totals import examine
from incharacter_cases import short
from test_sable_public import load
import report

H=report.DATA


def study(t,i,a,tok,refs):
    place=Path(f"v2sumtable{i}")/a
    if not (H/place/"replay.json").exists():return
    def fetch(p,signature):
        assert w.digest(H/p)==signature
        return report.read(p)
    x,y=[report.read(place/(k+".json"))for k in ("exam","replay")]
    q=x["proof"]
    assert q==y["proof"]and q["scripts"]==scripts()and q["seed"]==i and q["arm"]==a
    p,teach,_,dest=paths(Path("."),i)
    source=dest/("author_"+a)
    seal=report.read(source/"loaded.json")
    assert seal["checked"]==q["proof"] and seal["identity"]==q["author"]
    prev=fetch(source/"exam.json",q["proof"])["proof"]
    assert report.read(source/"replay.json")["proof"]==prev and prev["net"]==q["author"]
    assert fetch(teach/"deck.json",q["course"])["payload"]["dialogue.i16"]==q["wires"]
    assert w.digest(H/teach/"dialogue.i16")==q["wires"]
    legal=fetch(p/"queries.json",q["parent"])["legal"]
    meta=dict(seed=i,arm=a)
    t["studies"].append(dict(**meta,methods=w.stamp(q["scripts"]),ticks=q["ticks"],
         exam=w.digest(H/place/"exam.json"),replay=w.digest(H/place/"replay.json"),
         seconds=x["seconds"],again=y["seconds"],
         **{k:q[k]for k in ("proof","author","course","wires","inputs","parent")}))
    ids=[[0,1,*[v+8 for v in tok.encode(qry).ids],3,2]for *_,qry in deck.cards()]
    assert len(q["tapes"])==18 and len(q["panels"])==216 and w.stamp(ids)==q["inputs"]
    for j in range(18):
        raw=q["tapes"][str(j)]
        for z,row in enumerate(decode(raw,tok,legal,12)):
            ix=j*12+z
            card=q["panels"][ix]
            assert card["input"]==w.stamp(ids[ix][2:-2])and card["n"]==len(ids[ix])-4
            value=short(row["text"])
            target=card["x"]+card["y"]
            ended=int(row["reason"]=="end")
            terms=set(re.findall("[a-z]+|[0-9]+",value))
            number=deck.NUMBERS.index(value)if value in deck.NUMBERS else -1
            t["answers"].append(dict(**meta,**card,reply=w.stamp(value),ended=ended,
                number=number,size=len(row["ids"]),word=ended*int(value==deck.NUMBERS[target]),
                digit=ended*int(value==str(target)),blank=int(not value),
                mention=int(bool(terms&{deck.NUMBERS[target],str(target)})),blocked=row["blocked"]))
    examine(t,i,a,refs)


def emit():
    t=defaultdict(list)
    tok=Tokenizer.from_file(str(H/"v2books/edition1/alphabet.json"))
    refs=load("later")
    for i in (1,2,3):
        for a in examiner.STATES:study(t,i,a,tok,refs)
    for name,data in t.items():
        for j in range(0,len(data),500):
            report.output(f"sumtable_{name}_{j//500+1:02d}.csv",data[j:j+500])
    print("SUMTABLE",len(t["studies"]),len(t["answers"]))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    emit()
