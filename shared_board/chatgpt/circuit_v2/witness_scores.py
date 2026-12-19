"""Unconstrained answers on entirely held role, count and ordering questions."""
from pathlib import Path
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_witness import cases,prepare
from book_pack import ALPHABET
from book_exam import normal
import report

PACKET="05e0b2d7d1f5498e49eef4d5214f490d2a297c0fe851c38f47352875720ce90e"
REFUSE=re.compile(r"\b(?:cannot|can't|don't know|do not know|not sure|unable|won't|sorry|unsure)\b",re.I)
QSTART=re.compile(r"^(?:who|what|where|when|why|how|do|did|does|can|will|would|could|which|should|is|are|was|has|have)\b",re.I)
ROLE=("person0","thing0","person1","thing1")
GROUP=ROLE+("owned","ask")
REASON=("sum1","sum3","rank3","rank6")


def one(packet,specimen,run,decode):
    from witness_audit import verify
    prompts=list(cases())
    verify(prompts)
    c=specimen["plan"]["config"]
    assert packet["packet"]==PACKET and packet["weights"]==specimen["progress"][-1]["sha256"]
    assert c["alphabet"]==ALPHABET and c["seed"] in (1,2,3)
    s=dict(run=run,seed=c["seed"],n=320,stopped=0,refusal=0,correct=0,
           first=0,second=0,neither=0,contains_name=0,formal_question=0,
           fours=0,sixes=0,unchanged=0,question_ignored=0)
    scored={}
    text={}
    for (tag,j,prompt,gold,other),reply in zip(prompts,packet["rows"],strict=True):
        assert len(reply)==1
        stop,tokens=reply[0]
        assert stop in ("end","limit","control") and len(tokens)<=96
        assert all(type(k)==int and 8<=k<4096 for k in tokens)
        raw=decode([k-8 for k in tokens]).strip().replace("\u2019","'")
        answer=normal(raw)
        text[tag,j]=answer
        s["refusal"]+=int(bool(REFUSE.search(raw)))
        s["stopped"]+=int(stop=="end")
        correct=answer==normal(gold)
        if tag in ROLE:
            wrong=answer==normal(other)
            asked_first=tag.startswith("person")
            s["first"]+=int(correct if asked_first else wrong)
            s["second"]+=int(wrong if asked_first else correct)
            s["neither"]+=int(not (correct or wrong))
        elif tag=="ask":
            words=re.findall("[a-z]+",raw.casefold())
            named=gold.lower() in words and other.lower() not in words
            form=(3<=len(words)<=20 and len(re.findall("[.!?]",raw))==1 and
                  raw.endswith("?") and bool(QSTART.search(raw)))
            correct=form and named
            s["contains_name"]+=int(named)
            s["formal_question"]+=int(form)
        elif tag.startswith("sum"):
            correct=correct or answer==normal(other)
        scored[tag,j]=stop=="end" and correct
    for tag in GROUP+REASON:
        s[tag]=sum(scored[tag,j] for j in range(32))
        s["correct"]+=s[tag]
    assert s["first"]+s["second"]+s["neither"]==128
    for j in range(32):
        s["fours"]+=all(scored[k,j] for k in ROLE)
        s["sixes"]+=all(scored[k,j] for k in GROUP)
        s["unchanged"]+=sum(text["person"+k,j]==text["thing"+k,j] for k in ("0","1"))
        s["question_ignored"]+=text["ask",j]==text["thing0",j]
    s["role_gate"]=s["sixes"]>=.8*32
    s["reason_gate"]=min(s[k] for k in REASON)>=.8*32 and max(
        s["sum1"]-s["sum3"],s["rank3"]-s["rank6"])<=.10*32
    s.update(packet=PACKET,weights=packet["weights"])
    return s


def emit():
    from tokenizers import Tokenizer
    ref="v2books/witness.json"
    if not (report.DATA/ref).exists():
        return
    alphabet=report.DATA/"v2books"/"edition1"/"alphabet.json"
    assert report.read(ref)==prepare(alphabet)
    assert report.FILES[ref]==PACKET
    vocab=Tokenizer.from_file(str(alphabet))
    rows=[]
    for p in sorted(report.DATA.glob("v2workspace*/witness_*.json")):
        tag=p.stem[8:]
        assert re.fullmatch(r"(?:chapter|anchor|learn|answer|form|switch|practise|pledge|echocharge|prose|pin|mute|affix|misfold|bookmark|rivet|drain|bind|pool|weave|weavebind|facing|repeatpad|weaverivet|weavedrain|cast|castoff|ballad|stanza|cadenza|solo|duet|chorus|marathon|speech|consort|pagebase|scrapbook|mingle|stock|crossbar|parallel|cord|cutline|dispatch|dispatchlink|anvil|wick|rival|glow|haze|glint|skiff|hull|moor|silt|reed|slate|quartz|rebind|bindery|fleck|spine)(?:base|wide|large)[123]",tag)
        sample=report.read(p.relative_to(report.DATA))
        model=report.read(p.with_name(tag+".json").relative_to(report.DATA))
        rows.append(one(sample,model,tag,vocab.decode))
    if rows:
        report.output("books_witness.csv",rows)
    print("verified",len(rows),"models and 320 prompts")


if __name__=="__main__":
    emit()
