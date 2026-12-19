"""V2DUTY. Count replies from each matched branch without publishing any text."""
from pathlib import Path
import hashlib
import math
import sys
import re
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from book_exam import normal
from book_duty import letters
from book_pack import ALPHABET


def first(s):
    groups=normal(s).split()
    return groups[0] if groups else ""


def check_one(test,run,meta,prior,alphabet,words,codec,requested):
    assert test["sha256"]==meta["progress"][-1]["sha256"]==prior["sha256"]
    assert test["questions"]==requested and meta["plan"]["config"]["alphabet"]==alphabet
    seen=set()
    scores=[]
    constants={}
    for d in test["results"]:
        a,b,f=d["ack"],d["aside"],d["familiar"]
        assert type(a)==type(b)==bool and type(f)==int and f in (0,1)
        assert (f,a,b) not in seen
        seen.add((f,a,b))
        assert constants.setdefault(f,d["likelihood"])==d["likelihood"]
        row=dict(run=run,seed=meta["plan"]["config"]["seed"],practice=f,give_ack=int(a),give_aside=int(b))
        for j,(key,metric) in enumerate(zip(("ack","aside","plan"),d["likelihood"],strict=True)):
            # An identical target has no preference to measure. Record all
            # strict comparisons, including impossible comparisons on ties.
            changes=sum(v[f][2*j+1][1]!=words[i^1][f][2*j+1][1] for i,v in enumerate(words))
            assert metric["different"]==changes and changes in (0,64)
            assert 0<=metric["preferred"]<=64 and 0<=metric["first"]<=64
            row[key+"_strict_raw"]=metric["preferred"]
            row[key+"_invalid_tie"]=metric["preferred"] if changes==0 else 0
            row[key+"_comparable"]=bool(changes)
            if not changes:
                metric=dict(metric,preferred=0)
            assert 0<=metric["preferred"]<=changes
            assert math.isfinite(metric["mean_nll"]) and metric["mean_nll"]>=0
            for k in ("first","preferred","different","mean_nll"):
                row[key+"_gold_"+k]=metric[k]
        out=[]
        for i,(visit,x) in enumerate(zip(words,d["rows"],strict=True)):
            hits=[]
            first_hits=[]
            stop=[]
            text=[]
            for (reason,ids),forced,(_,expected) in zip(x,(a,b,False),visit[f][1::2],strict=True):
                assert reason in ("given","end","control","limit") and (reason=="given")==forced
                assert len(ids)<=48 and all(type(k)==int and 8<=k<4096 for k in ids)
                s=codec.decode([k-8 for k in ids])
                if forced:
                    assert s==expected
                stop.append(reason in ("end","given"))
                hits.append(normal(s)==normal(expected))
                first_hits.append(first(s)==first(expected))
                text.append(s)
            agree=None
            if not f and a==b:
                base=prior["details"][-1 if a else -2][i]
                assert base["expected"]==visit[f][-1][-1]
                agree=int(base["text"]==text[-1] and base["stopped"]==all(stop))
            out.append(dict(first_ack=first_hits[0],first_aside=first_hits[1],first_plan=first_hits[2],
                         ack=hits[0] and stop[0],aside=hits[1] and stop[1],plan=hits[2] and stop[2],
                         matches=hits[2],all_stop=all(stop),complete=all(stop) and hits[2],
                         all_replies=all(stop) and all(hits),end_ack=stop[0],end_aside=stop[1],
                         end_plan=stop[2],agrees=agree))
        row.update(n=len(out),pairs=sum(x["complete"] and y["complete"] for x,y in zip(out[::2],out[1::2])))
        for k in out[0]:
            row[k]=sum(x[k] for x in out) if out[0][k] is not None else None
        scores.append(row)
    assert len(seen)==8
    return scores


def emit():
    from tokenizers import Tokenizer
    words=letters()
    alphabet=report.DATA/"v2books"/"edition1"/"alphabet.json"
    assert hashlib.sha256(alphabet.read_bytes()).hexdigest()==ALPHABET
    codec=Tokenizer.from_file(str(alphabet))
    ref="v2books/duty.json"
    cases=report.read(ref)
    assert cases==dict(sides=[[[[k+8 for k in codec.encode(t).ids] for _,t in v[i]] for v in words]
                              for i in range(2)],alphabet=ALPHABET)
    rows=[]
    for p in sorted(report.DATA.glob("v2workspace*/duty_*.json")):
        run=p.stem[5:]
        if not re.fullmatch(r"(?:railpilot|equal(?:rail|wide|gru|res)[123]|(?:study|brief|vocal|wire|zero|draft|prose|form|cold|learn|answer|pin|mute|switch|practise|pad|pledge|echocharge|chapter|anchor|affix|misfold|bookmark|rivet|drain|bind|pool|weave|weavebind|facing|repeatpad|weaverivet|weavedrain|cast|castoff|ballad|stanza|cadenza|solo|duet|chorus|marathon|speech|consort|pagebase|scrapbook|mingle|stock|crossbar|parallel|cord|cutline|dispatch|dispatchlink|anvil|wick|rival|glow|haze|glint|skiff|hull|moor|silt|reed|slate|quartz|rebind|bindery|fleck|spine)(?:base|wide|res|large)[123])",run):
            continue
        src=p.parent.relative_to(report.DATA)
        if not (p.parent/(run+"_exam.json")).exists():
            continue
        rows.extend(check_one(report.read(src/p.name),run,report.read(src/(run+".json")),
                               report.read(src/(run+"_exam.json")),ALPHABET,words,codec,report.FILES[ref]))
    if rows:
        report.output("books_duty.csv",rows)
        print("branches",len(rows),"baseline discrepancies",sum(64-v["agrees"] for v in rows if v["agrees"] is not None))


if __name__=="__main__":
    emit()
