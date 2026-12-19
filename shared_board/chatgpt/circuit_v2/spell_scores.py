"""Disentangle spelling a single name from identifying a role in a pair."""
from collections import Counter
import itertools
import re
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from book_exam import normal
from book_pack import ALPHABET
from book_spell import cases,prepare
from book_request import cases as original
from request_scores import PACKET as OLD

PACKET="b67adadecd1d6f544941fb9289d54c354c5beb7e66058099cf971cedacc616a2"
SETS=("familiar","new","first","second","reversed")


def unpack(records,decode):
    assert len(records)==1
    reason,x=records[0]
    assert reason in ("limit","control","end") and len(x)<=96
    assert all(type(i) is int and 8<=i<4096 for i in x)
    return reason,decode([i-8 for i in x]).strip()


def prefix(a,b):
    return sum(1 for _ in itertools.takewhile(lambda p:p[0]==p[1],zip(a.lower(),b.lower())))


def change(text,name):
    if not text:
        return "empty",-1
    raw=re.findall(r"[A-Za-z]+",text)
    if name.lower() in [k.lower() for k in raw]:
        return "exact",-1
    matches=[k for k in raw if k.istitle() and k[0]==name[0]]
    if not matches:
        return "absent",0
    word=max(matches,key=lambda k:(prefix(k,name),-abs(len(k)-len(name))))
    k=prefix(word,name)
    if k==len(word):
        return "short",k
    if k==len(name):
        return "extra",k
    return "different",k


def previous(tag,packet,model,decode):
    assert packet["weights"]==model["progress"][-1]["sha256"] and packet["packet"]==OLD
    out=[]
    for (kind,j,_,(name,*_)),record in zip(original(),packet["rows"],strict=True):
        if kind not in ("ask","story"):
            continue
        why,text=unpack(record,decode)
        error,n=change(text,name)
        out.append(dict(run=tag,group=kind,index=j,ended=why=="end",spelling=error,prefix=n))
    assert len(out)==64
    return out


def measure(tag,packet,model,codec):
    assert packet["weights"]==model["progress"][-1]["sha256"] and packet["packet"]==PACKET
    correct={}
    answers={}
    counts=Counter()
    for (kind,j,q,ref,foil),record in zip(cases(),packet["rows"],strict=True):
        stop,text=unpack(record,codec.decode)
        ans=normal(text)
        answers[kind,j]=ans
        correct[kind,j]=stop=="end" and ans==normal(ref)
        counts["foil"]+=int(bool(foil) and ans==normal(foil))
        counts["not_ended"]+=int(stop!="end")
        counts["leading"]+=int(bool(record[0][1]) and codec.decode([record[0][1][0]-8]).startswith(" "))
        counts[kind]+=int(correct[kind,j])
        if not foil:
            counts[kind+"_pieces"]+=len(codec.encode(" "+ref).ids)
    assert len(correct)==320
    g=dict(run=tag,seed=model["plan"]["config"]["seed"],n=64)
    for f in (*SETS,"not_ended","leading","foil","new_pieces","familiar_pieces"):
        g[f]=counts[f]
    g["both"]=sum(correct["first",i] and correct["second",i] for i in range(64))
    g["three"]=sum(all(correct[k,i] for k in SETS[2:]) for i in range(64))
    g["same"]=sum(answers["first",i]==answers["second",i] for i in range(64))
    g["absolute"]=min(g["new"],g["familiar"])>=.90*64 and g["both"]>=.80*64
    return g


def emit():
    from tokenizers import Tokenizer
    ref="v2books/spell.json"
    if not (report.DATA/ref).is_file():
        return
    alpha=report.DATA/"v2books"/"edition1"/"alphabet.json"
    assert report.read(ref)==prepare(alpha) and report.FILES[ref]==PACKET
    codec=Tokenizer.from_file(str(alpha))
    prior=[]
    fresh={}
    for p in sorted(report.DATA.glob("v2workspace*/request_*.json")):
        tag=p.stem[len("request_"):]
        if not re.fullmatch("(?:pin|mute|learn|affix|misfold|chapter|rivet|drain|bind|pool|weave|weavebind|weaverivet|weavedrain|cast|castoff|ballad|stanza|cadenza|solo|duet|chorus|marathon|speech|consort|pagebase|scrapbook|mingle|stock|crossbar|parallel|cord|cutline|dispatch|dispatchlink|anvil|wick|rival|glow|haze|glint|skiff|hull|moor|silt|reed|slate|quartz|rebind|bindery|fleck|spine)(?:base|wide|large)[123]",tag):
            continue
        model=report.read(p.with_name(tag+".json").relative_to(report.DATA))
        assert model["plan"]["config"]["alphabet"]==ALPHABET
        prior.extend(previous(tag,report.read(p.relative_to(report.DATA)),model,codec.decode))
        extra=p.with_name("spell_"+tag+".json")
        if extra.exists():
            fresh[tag]=measure(tag,report.read(extra.relative_to(report.DATA)),model,codec)
    for tag,g in fresh.items():
        ids=re.sub("^(?:pin|mute|learn|affix|misfold|chapter|rivet|drain|bind|pool|weave|weavebind|weaverivet|weavedrain|cast|castoff|ballad|stanza|cadenza|solo|duet|chorus|marathon|speech|consort|pagebase|scrapbook|mingle|stock|crossbar|parallel)","",tag)
        g.update(gain_over_mute=None,gain_over_learn=None,preferred=None)
        if tag.startswith("pin") and all(k+ids in fresh for k in ("mute","learn")):
            for k in ("mute","learn"):
                g["gain_over_"+k]=g["both"]-fresh[k+ids]["both"]
            g["preferred"]=g["absolute"] and min(g["gain_over_mute"],g["gain_over_learn"])>=6
    if prior:
        report.output("books_name_errors.csv",prior)
    if fresh:
        report.output("books_spelling.csv",list(fresh.values()))
    print("checked",len(prior),"generated names",len(fresh),"new panels")


if __name__=="__main__":
    emit()
