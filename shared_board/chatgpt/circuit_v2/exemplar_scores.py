"""EXEMPLAR. Inspect what the existing writer lessons actually demonstrate.

No model loading. The opening and labels are recovered from practice only.
Assumed follow-up answers are used to compute an upper bound for these texts.
"""
import os
os.environ.setdefault("RAYON_NUM_THREADS","1")
from collections import defaultdict,Counter
from pathlib import Path
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from tokenizers import Tokenizer
import scriptorium_data as course
import scriptorium_lessons as issue
import scriptorium_cases as old
import credit_cases as new
from midstream_cases import first,clean
import report

TOPIC=("name","item","job","other","name","possible","change","other")
TEMPLATES=[re.compile(re.escape(s).replace(re.escape("{n}"),r"(?P<name>[A-Z][a-z]+)")
      .replace(re.escape("{o}"),r"(?P<item>[a-z]+)").replace(re.escape("{j}"),r"(?P<job>[a-z]+)"))
      for s in issue.FIRST]


def recognize(prompt,line):
    rows=[m.groupdict() for rx in TEMPLATES if (m:=rx.fullmatch(line))]
    assert len(rows)==1
    r=rows[0]
    words=clean(prompt)
    assert r["job"] in issue.POSITIONS and r["job"] in words
    assert r["item"] in words and r["job"]!=r["item"] and r["name"] in issue.NAMES
    return r


def decode(x,index,codec):
    raw=list(course.unpack(x&course.CODE,codec))
    double=index%2
    topic=TOPIC[(index//2)%len(TOPIC)]
    n=2+double+int(topic in ("other","change","possible"))
    assert [who for who,text in raw]==[1,2]*n
    q=raw[0][1]
    t=raw[1][1]
    line=first(t)
    fields=recognize(q,line)
    story=raw[2*double+1][1]
    body=story if double else story[len(line):].strip()
    assert body and (not double or t==line)
    answer=raw[-1][1]
    key=dict(item="item",job="job").get(topic,"name")
    if topic=="change":
        assert answer!=fields["name"] and answer in issue.NAMES
    else:
        assert answer==fields[key]
    return dict(**fields,story=story,line=line,prompt=q,body=body,topic=topic,
                double=double,final=answer,turns=raw)


def text_score(data,other):
    assert data["job"]==other["job"] and data["item"]==other["item"]
    assert data["name"]!=other["name"]
    assert [s for a,s in data["turns"] if a==1]==[s for a,s in other["turns"] if a==1]
    topic=data["topic"]
    item,job,name,twin=data["item"],data["job"],data["name"],other["name"]
    words=clean(data["body"])
    assert len(words)>=1
    name_lower=name.lower()
    # Use the published screen's exact acceptance rules. Later answers in
    # these rows are assumed perfect, unlike testing a real writer.
    def choice(s):
        return dict(reason="end",text=s,ids=[],blocked=0)
    d=dict(request=data["prompt"],job=job,item=item)
    book=dict(story=choice(data["story"]),name=choice(name),object=choice(item),job=choice(job))
    if data["double"]:
        book["opening"]=choice(data["line"])
    who=old.origin("sentence",d,choice(data["line"]))
    alternative=old.origin("sentence",d,choice(other["line"]))
    assert who in ("",name) and alternative in ("",twin)
    notice=old.details("return" if data["double"] else "single",d,book,who,alternative)
    flags={k:notice[k] for k in ("screen","complete","valid","late","late_item","over","twin","varied","first100","long_done")}
    stream={k:int(v in words) for k,v in dict(role=job,person=name_lower,thing=item).items()}
    late={k+"_past":int(v in words[900:]) for k,v in dict(role=job,person=name_lower,thing=item).items()}
    grams=list(zip(words,words[1:],words[2:],words[3:]))
    return dict(**stream,**late,**flags,words=len(words),answer_words=notice["words"],
       body_all=int(all(stream.values())),past_all=int(all(late.values())),
       past_both=late["person_past"]*late["thing_past"],
       role_mentions=words.count(job),person_mentions=words.count(name_lower),
       thing_mentions=words.count(item),first_name=int(name_lower in words[:100]),
       twin_body=int(twin.lower() in words),excess=int(words.count(name_lower)*20>len(words)),
       varied_body=int(10*len(set(grams))>=9*max(len(grams),1)),enough=int(len(words)>=1200),
       occupation_question=int(topic=="job"),object_question=int(topic=="item"),
       original_question=int(topic not in ("job","item","change")),changed_question=int(topic=="change"))


def episodes(row):
    resets=np.flatnonzero(row==0)
    assert resets[0]==0
    for a,b in zip(resets,np.r_[resets[1:],len(row)]):
        if b-a>1:
            assert row[a+1]==1 and row[b-1]&course.CODE==3
            yield int(a),int(b)


def examine(h,i,codec,take,table):
    p=course.folder(h,i)
    cfg=take(p/"settings.json")
    assert cfg["code"]==course.code() and cfg["alphabet"]==course.ALPHABET
    assert course.lock()==cfg["lock"]==course.SEAL
    assert cfg["seed"]==i
    data=np.fromfile(p/"stream.u16",dtype="<u2").reshape(course.BATCH,-1)
    contrasts=np.fromfile(p/"against.u16",dtype="<u2").reshape(data.shape)
    assert course.digest(data)==cfg["stream"] and course.digest(contrasts)==cfg["contrasts"]
    assert [course.digest(row) for row in data]==cfg["row_hashes"]
    assert list(course.ROWS)==cfg["rows"]==list(range(6))
    count=Counter()
    result=defaultdict(list)
    for j in (0,2,4):
        seq=data[j:j+2]
        boundaries=list(episodes(seq[0]))
        assert boundaries==list(episodes(seq[1]))
        size="long" if j<4 else "short"
        for index,(a,b) in enumerate(boundaries):
            subset=seq[:,a:b]
            decoded=[decode(row,index,codec) for row in subset]
            key=decoded[0]["topic"]
            count[size]+=1
            count[size+"_"+key]+=1
            count[size+"_carry"]+=index%2
            mark=course.digest(subset)
            positions=contrasts[j:j+2,a:b]
            assert np.array_equal(positions[0]!=0,positions[1]!=0)
            assert np.all((positions==0)|(positions==(subset[::-1]&course.CODE)))
            count[size+"_contrasts"]+=int(np.count_nonzero(positions))
            for d,r in enumerate(decoded):
                values=text_score(r,decoded[1-d])
                row=dict(seed=i,size=size,stream=j+d,offset=a,length=b-a,turns=1+index%2,
                         topic=key,**values,receipt=mark)
                table["items"].append(row)
                for k in (0,1+index%2):
                    result[size,k].append(values)
    assert all(cfg["counts"].get(k,0)==n for k,n in count.items())
    assert cfg["episodes"]==sum(len(v) for (_,k),v in result.items() if k==0)
    for (length,turns),rows in sorted(result.items()):
        total={k:sum(x[k] for x in rows) for k in rows[0]}
        assert sum(total[k] for k in ("occupation_question","object_question","original_question","changed_question"))==len(rows)
        table["totals"].append(dict(seed=i,size=length,turns=turns,n=len(rows),**total))
    pending=[s["request"] for s in new.cases("remix")]+list(new.NEXT)+list(new.ASK.values())
    banned={course.normalized(s) for s in pending}
    tokens={x for pair in new.NEW for x in pair}
    duplicate=pair=0
    messages=0
    for source in data:
        for speaker,text in course.unpack(source&course.CODE,codec):
            if speaker!=1:
                continue
            duplicate+=int(course.normalized(text) in banned)
            words=set(clean(text))
            pair+=int(any(j in words and o in words for j,o in new.NEW))
            messages+=1
    assert messages==cfg["counts"]["owner"]
    v=result["long",0]
    table["sources"].append(dict(seed=i,proof=course.sha(p/"settings.json"),
         held=new.lock(),questions=len(banned),duplicates=duplicate,pair_mentions=pair,exam_terms=len(tokens),
         eligible_job_words=len(set(issue.POSITIONS)&tokens),eligible_short_items=len(set(issue.THINGS)&tokens),
         checks=messages,full=cfg["stream"],contrast=cfg["contrasts"],
         rare_job=int(10*sum(x["role"] for x in v)<len(v)),
         frequent_pair=int(2*sum(x["past_both"] for x in v)>=len(v)),
         rare_all=int(20*sum(x["past_all"] for x in v)<len(v))))


def evidence(h,take):
    path=h/"v2books/edition1/alphabet.json"
    assert course.sha(path)==course.ALPHABET
    codec=Tokenizer.from_file(str(path))
    t=defaultdict(list)
    for i in (1,2,3):
        examine(h,i,codec,take,t)
    return t


def emit():
    tables=evidence(report.DATA,lambda p:report.read(p.relative_to(report.DATA)))
    for name,rows in tables.items():
        for j in range(0,len(rows),1060):
            report.output("exemplar_"+name+"_%02d.csv"%(1+j//1060),rows[j:j+1060])
    print("EXEMPLAR",len(tables["items"]),len(tables["sources"]))


if __name__=="__main__":
    emit()
