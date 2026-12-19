"""Audit matching phrases in long and short replies without publishing the text.

All rows are on the direct restricted-alphabet condition. Lowercase words follow
the same definition as ribbon_cases.grade. Only within-turn matches qualify.
"""
from collections import defaultdict
from hashlib import sha256
import argparse
import json
from pathlib import Path
import re
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import ribbon_cases as rc

WORD=re.compile(r"[a-z]+(?:'[a-z]+)?")
K=8
EXPECTED=("416cc1262db0045f8131504b23fc7866199f3d05cb6466712d4b304ad38be56c",
          "e2ec48e076200d2e782e83859c1edd23badd4e3efc62888db544005c2733d18a")


def words(sentence):
    return WORD.findall(sentence.lower())


def read_answer(root,seed,topic,branch):
    folder=root/("v2ribbondirectballadlarge"+str(seed))
    f=folder/("desk"+str(topic)+branch)
    if not f.with_suffix(".json").is_file():
        return None
    doc=json.loads(f.with_suffix(".json").read_bytes())
    raw=f.with_suffix(".private").read_bytes()
    assert sha256(raw).hexdigest()==doc["sha256"]
    assert doc["mask"] and doc["config"]["model"]=="balladlarge"+str(seed)
    assert doc["config"]["packet"]==rc.stamp() and doc["topic"]==topic and doc["branch"]==branch
    answers=json.loads(raw)
    assert len(answers)==len(doc["rows"])==len(rc.questions(topic,branch))
    for j,(text,d) in enumerate(zip(answers,doc["rows"],strict=True)):
        for k,v in rc.grade(topic,branch,j,text["text"],d["end"]).items():
            assert d[k]==v
    return doc,[a["text"] for a in answers]


def answers(raw,codec):
    """Recognize an answer by its loss bit. Break at every control or prompt."""
    a=np.frombuffer(raw,dtype="<u2")
    ids=a&32767
    valid=(a>=32768)&(ids>=8)
    edges=np.flatnonzero(np.diff(np.r_[False,valid,False])).reshape(-1,2)
    for start,stop in edges:
        assert a[start-1]==2 and (a[stop]&32767)==3
        yield words(codec.decode((ids[start:stop]-8).tolist()))


def corpus(root):
    from tokenizers import Tokenizer
    base=root/"v2books"/"edition1"
    a=base/"alphabet.json"
    assert sha256(a.read_bytes()).hexdigest()=="c195c05fc4e8e3008ec03a84c667368a20be9ebbe4385627f11608446ee903d8"
    codec=Tokenizer.from_file(str(a))
    for i,fingerprint in enumerate(EXPECTED):
        raw=(base/f"ballads_{i:03d}.u16").read_bytes()
        assert sha256(raw).hexdigest()==fingerprint
        yield from answers(raw,codec)


def spans(queries,streams):
    """Length of the longest exact match STARTING at each query word, if >=8."""
    hits={k:[0]*len(s) for k,s in queries.items()}
    book=defaultdict(list)
    for k,s in queries.items():
        for i in range(len(s)-K+1):
            book[tuple(s[i:i+K])].append((k,i))
    turns=0
    total=0
    for turn in streams:
        turns+=1
        total+=len(turn)
        for j in range(len(turn)-K+1):
            choices=book.get(tuple(turn[j:j+K]))
            if not choices:
                continue
            for k,i in choices:
                a=queries[k]
                n=min(len(turn)-j,len(a)-i)
                if n<=hits[k][i]:
                    continue
                m=K
                while m<n and a[i+m]==turn[j+m]:
                    m+=1
                hits[k][i]=max(hits[k][i],m)
    return hits,turns,total


def coverage(lengths,minimum=K):
    reach=0
    marks=[]
    for i,n in enumerate(lengths):
        if n>=minimum:
            reach=max(reach,i+n)
        marks.append(int(i<reach))
    return marks


def last(tokens,term):
    return max((i+1 for i,x in enumerate(tokens) if x==term.lower()),default=0)


def build(root):
    samples={}
    for seed in (1,2,3):
        for task in ("long","short"):
            for topic in (0,1):
                key=(seed,task,topic)
                data=read_answer(root,seed,topic,task)
                if data:
                    samples[key]=data
    if not samples:
        return []
    texts={k:words(v[1][0]) for k,v in samples.items()}
    spans_by_reply,turns,total=spans(texts,corpus(root))
    result=[]
    for key,(doc,messages) in samples.items():
        seed,task,topic=key
        name,prop=rc.SETS[topic][:2]
        tokens=texts[key]
        assert len(tokens)==doc["rows"][0]["words"]
        count=spans_by_reply[key]
        ink=coverage(count)
        other=texts.get((seed,task,1-topic))
        paired=None
        if other is not None:
            paired=spans({0:tokens},[other])[0][0]
        result.append(dict(seed=seed,task=task,topic=topic,sha256=doc["sha256"],answers=turns,
                           practice_words=total,words=len(tokens),matching8=sum(ink),
                           matching12=sum(coverage(count,12)),longest=max(count,default=0),
                           first100=sum(ink[:100]),later=sum(ink[100:]),
                           across8=sum(coverage(paired)) if paired is not None else None,
                           across_longest=max(paired,default=0) if paired is not None else None,
                           name_last=last(tokens,name),item_last=last(tokens,prop),end=doc["rows"][0]["end"],
                           right=doc["rows"][0]["answered"],follow=doc["rows"][1]["answered"],
                           matches=count))
    return result


def read_snapshot(root):
    folder=root/"v2letterprint"
    if not folder.exists():
        return []
    keep={}
    for f in sorted(folder.glob("study*.json")):
        raw=f.read_bytes()
        assert f.stem=="study"+sha256(raw).hexdigest()
        for row in json.loads(raw):
            key=(row["seed"],row["task"],row["topic"])
            result=read_answer(root,key[0],key[2],key[1])
            assert result and row["sha256"]==result[0]["sha256"]
            assert len(row["matches"])==row["words"]
            assert sum(coverage(row["matches"]))==row["matching8"]
            if key in keep:
                assert all(v==keep[key][k] or (k.startswith("across") and None in (v,keep[key][k]))
                           for k,v in row.items())
                if keep[key]["across8"] is not None:
                    continue
            keep[key]=row
    return [keep[key] for key in sorted(keep)]


def emit():
    import report
    rows=read_snapshot(report.DATA)
    for path in sorted((report.DATA/"v2letterprint").glob("study*.json")):
        report.read(path.relative_to(report.DATA))
    if rows:
        report.output("letterprint.csv",[{k:v for k,v in x.items() if k!="matches"} for x in rows])
    print("LETTERPRINT",len(rows),"replies")


def save(root):
    records=build(root)
    if not records:
        return
    raw=json.dumps(records,separators=(",",":"),sort_keys=True).encode()
    folder=root/"v2letterprint"
    folder.mkdir(exist_ok=True)
    p=folder/("study"+sha256(raw).hexdigest()+".json")
    if p.exists():
        assert raw==p.read_bytes()
    else:
        temp=p.with_suffix(".partial")
        with temp.open("xb") as f:
            f.write(raw)
        temp.rename(p)
    for row in records:
        print(*(row[k] for k in ("seed","task","topic","words","matching8","matching12","longest",
                                "first100","later","across8","across_longest","name_last","item_last")))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path,nargs="?")
    opt=cli.parse_args()
    if opt.root:
        save(opt.root)
    else:
        emit()
