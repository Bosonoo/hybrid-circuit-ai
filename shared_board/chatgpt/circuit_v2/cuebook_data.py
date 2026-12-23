"""CUEBOOK. Training supervision and a second encoding of the same synthetic requests.

The extra arrays contain no weights, database, recent state, generated prose,
test labels, selected candidates, teacher answers for held cases or identifiers.
"""
from pathlib import Path
import sys
from itertools import islice
import re
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import incharacter_lesson as lesson
from incharacter_lesson import c,alphabet
import knotwork_cases as words
import seafold_pack as base
import cuebook_memory as m

SLOTS=12
SPAN=72
PREFIX=("stand","mix","timing","test")


def coordinates():
    for form in c.FORMS:
        for d,(s,t) in enumerate(c.DIRECTIONS):
            for q in range(4):
                for j in range(24):
                    row=c.trial(form,j,s,t)
                    yield row["setup"]+" "+row["ask"][q]
    for k in range(4):
        for line in lesson.controls():yield line[k][0]
    yield from c.ASK_NAME
    yield c.DISTRACT


def joins(data,encode):
    # Audit this independent presentation against each identical writer input.
    expected=[]
    for form in c.FORMS:
        for q in data[form]:
            for attr in c.BRANCHES:
                expected.extend([a+b for a,b in zip(q["context"],q[attr],strict=True)])
    for panel in data["retained"]:expected.extend(panel)
    assert [[0,1,*encode(x),3,2]for x in list(coordinates())[:-3]]==expected
    for f,who in zip(c.FORMS,c.ASK_NAME,strict=True):
        for msg in data[f]:
            assert msg["name"]==[1,*encode(who),3,2]
            assert msg["aside"]==[1,*encode(c.DISTRACT),3,2]


def classify(kind,answer,tok):
    # Only this training labeller sees task, response or inventory groups.
    full=(tok(answer) if answer else [])+[3]
    mark=[0]*len(full)
    if kind in (1,2,3):mark[0]=1
    if kind==0:
        inventory=[{b[q]for b in pool}for pool,q in ((c.JOBS,0),(c.DEVICES,0),(c.DEVICES,1))]
        for hit in re.finditer(r" [a-z]+\b",answer):
            text=hit.group()
            for u,vocab in enumerate(inventory,2):
                if text[1:]not in vocab:continue
                start=len(tok(answer[:hit.start()]))
                assert full[start:start+len(tok(text))]==tok(text) and mark[start]==0
                mark[start]=u
        assert all(u in mark for u in (2,3,4))
    return full,mark


def build(h,i,trial=None):
    assert lesson.frozen()==base.w.PLAN and c.lock()==base.w.PROBES
    examples,lexicon,letters=words.contacts(h,i)
    assert len(lexicon)==m.N and len(examples)==2160
    encode=alphabet(h)
    index={w:j for j,w in enumerate(lexicon)}
    data={}
    def contacts(group,lines):
        x,r=words.expose(lines,index)
        assert np.array_equal(x,x.astype(np.uint8))
        data[group+"_x"]=x.astype(np.uint8)
        data[group+"_r"]=r.astype("<f4")
    data["bare"]=letters.astype("<i2")
    inline=np.full((m.N,SLOTS),-1,dtype="<i2")
    for j,item in enumerate(lexicon):
        v=encode(" "+item)
        inline[j,:len(v)]=v
    assert len(set(map(tuple,inline)))==m.N
    data["inline"]=inline
    contacts("stand",[s for old,s,other,answer in examples])
    group=[]
    required=[]
    for question,msg,twin,goal in examples:
        key,tail,start=next((u,s,row[0])for row in c.REQUEST for u,s in enumerate(row[1:])
                         if question.endswith(s))
        group.append(question[:-len(tail)]+start)
        required.append((key,index[goal]))
    data["keys"]=np.array(required,dtype="<i2")
    contacts("mix",group)
    if trial is None:
        pair,y,_,_=lesson.generate(h,i)
        trial=(pair[0],y)
    x,y=trial
    lab=np.full((SPAN,16,224),-1,dtype=np.int8)
    q=[]
    for k,batch in enumerate(islice(lesson.examples(i),SPAN)):
        for j,(kind,d,other) in enumerate(batch):
            prompt,answer=d[0]
            q.append(prompt)
            v=[0,1,*encode(prompt),3,2]
            assert x[k,j,:len(v)].tolist()==v
            full,mark=classify(kind,answer,encode)
            loc=slice(len(v)-1,len(v)-1+len(full))
            assert y[k,j,loc].tolist()==full
            lab[k,j,loc]=mark
    data["labels"]=lab
    contacts("timing",q)
    test=list(coordinates())
    assert not set(test[:-3]).intersection(q+group)
    assert not set(test[:-3]).intersection(str(z[l]) for z in examples for l in range(3))
    contacts("test",test)
    joins(base.prompts(h,i),encode)
    return data


def export(h,i,path):
    data=build(h,i)
    manifest=m.direct(data)
    with path.open("xb")as f:np.savez_compressed(f,**data)
    assert manifest==m.direct(m.fetch(path))
    return manifest


if __name__=="__main__":
    h=Path(sys.argv[1]).resolve()
    for i in map(int,sys.argv[2:]):
        values=build(h,i)
        print(i,base.w.stamp(m.direct(values)),np.bincount(values["labels"][values["labels"]>=0]),flush=True)
