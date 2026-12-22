"""FACET. Reassign last words across matched questions without changing targets or exposure."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
import random
import re
import sys
import numpy as np
os.environ.setdefault("RAYON_NUM_THREADS","1")
from tokenizers import Tokenizer

sys.path.insert(0,str(Path(__file__).resolve().parent))
from facet_cases import SEED,STEPS,COURSES,CHALLENGE,FIELDS,lock,signature,statements
from autograph_course import (FIRST,OTHER,MAY,EDIT,LINE,NAMES,JOBS,ITEMS,ROWS,ALPHABET,pack,
    CODE,ANSWER,EDGE,FACT,GOLD,normalized,forbidden,TICKS,BATCH,digest,sha)
from portage_data import previous_course
from orchard_pack import unpack

SEAL="9375d25a38911038bae48e5cb87fff822782f80e53ba18143f83c0dae0c1b4df"
FILES=("facet_cases","facet_data","autograph_course","autograph_cases","selfname_cases",
       "portage_data","longview_audit","orchard_pack","spindle_pack")
DIRECTIONS=(
 ("Tell me the {f}.","Give the character's {f}." ,"What is the character's {f}?",
  "Now give me the {f}.","What was the {f} in our story?","Which {f} is it?"),
 ("I need the {f}. Leave out the {g}.","Tell me just the {f} and skip the {g}.",
  "Please pick the {f} rather than the {g}.","I want the {f}. I don't need the {g}.",
  "Use the {f}. Don't use the {g}.","Report the {f}. Ignore the {g}."),
 ("Leave out the {g}. I need the {f}.","Skip the {g} and tell me just the {f}.",
  "Instead of the {g}, please pick the {f}.","I don't need the {g}. I want the {f}.",
  "Don't use the {g}. Use the {f}.","Ignore the {g}. Report the {f}."))
# Neutral suffixes. Each row has the same length under the frozen tokenizer.
ENDINGS=((" One word."," Just that."," One answer."),
         (" Just the answer."," The word alone."," A single word."))
INTERVENES=(None,OTHER,MAY,EDIT)


def code():
    return {k:sha(Path(__file__).with_name(k+".py")) for k in FILES}


def folder(h,i):
    return h/("v2facetdata"+str(i))


def curriculum(i):
    # Two histories per update. Within each full factorial stratum all three
    # cyclic permutations of the terminal phrase are equally frequent.
    assert i in (1,2,3)
    design=list(product(range(4),range(4),(1,2),range(2),range(3),range(8)))
    assert len(design)==STEPS*2 and len(ROWS)==6
    random.Random(SEED+109*i).shuffle(design)
    return design


def example(i,index,design):
    action,form,dist,end,rotate,version=design
    rng=random.Random(SEED+i*2300009+index*71)
    n,alt=rng.sample(NAMES,2)
    j,o=rng.choice(JOBS),rng.choice(ITEMS)
    values=dict(j=j,o=o,n=n,alt=alt)
    render=lambda options:rng.choice(options).format(**values)
    prefix=[(render(LINE),render(FIRST))]
    if action:
        prefix.append((render(INTERVENES[action]),"OK"))
    facts=(alt if action==3 else n,j,o)
    triplet=[]
    for m,f in enumerate(FIELDS):
        g=FIELDS[(m+dist)%3]
        key=max(0,form-1)
        stem=DIRECTIONS[key][(version+index//48)%len(DIRECTIONS[key])].format(f=f,g=g)
        q=[stem+ENDINGS[end][(m+shift)%3] for shift in (0,rotate)]
        triplet.append((m,q,facts[m]))
    rng.shuffle(triplet)
    return prefix,triplet


def audit(raw,codec,hold):
    c=Counter()
    for row in raw:
        for speaker,msg in unpack(row&CODE,codec):
            if speaker!=1:
                continue
            words=set(re.findall("[a-z]+",msg.lower()))
            c["questions"]+=1
            c["overlap"]+=int(normalized(msg) in hold)
            for word in ("title","name","job","object"):
                c[word]+=int(word in words)
                if word!="title":
                    c["title_with_"+word]+=int({"title",word}<=words)
    return dict(c)


def compare(left,right):
    diff=left!=right
    assert np.array_equal(left&(~CODE&65535),right&(~CODE&65535))
    assert np.array_equal(left[(left&ANSWER)>0],right[(right&ANSWER)>0])
    assert np.all((left[diff]&CODE)>=8) and np.all((right[diff]&CODE)>=8)
    assert np.count_nonzero(diff)>0
    a=np.bincount(left.ravel(),minlength=65536)
    b=np.bincount(right.ravel(),minlength=65536)
    assert np.array_equal(a,b)
    return dict(changed=int(diff.sum()),teacher=digest(left[(left&ANSWER)>0]),
                flags=digest(left&(~CODE&65535)),histogram=digest(a.astype("<u8")))


def generate(h,i):
    assert lock()==SEAL and sha(h/"v2books/edition1/alphabet.json")==ALPHABET
    codec=Tokenizer.from_file(str(h/"v2books/edition1/alphabet.json"))
    raw,source=previous_course(h,i)
    data=[raw[:,:1+TICKS*STEPS].copy() for _ in COURSES]
    hold={normalized(s) for s in statements()}
    blocked=hold|forbidden()
    held_vocab={v.lower() for t in CHALLENGE for v in t}
    assert not held_vocab.intersection({w.lower() for w in JOBS+ITEMS+NAMES})
    audit_parent=audit(raw,codec,hold)
    assert audit_parent["overlap"]==0
    count=Counter()
    streams=sha256()
    cached={}
    def enc(s):
        if s not in cached:
            z=[k+8 for k in codec.encode(s).ids]
            assert codec.decode([k-8 for k in z])==s and all(8<=k<=CODE for k in z)
            cached[s]=z
        return cached[s]
    for group in ENDINGS:
        assert len({len(enc(sent)) for sent in group})==1
    for n,design in enumerate(curriculum(i)):
        prefix,triplet=example(i,n,design)
        start=(n//2)*TICKS+1
        rows=ROWS[n%2*3:n%2*3+3]
        streams.update(signature([n,prefix,triplet,design]).encode())
        for row,(m,q,y) in zip(rows,triplet,strict=True):
            count["role_"+FIELDS[m]]+=1
            count["change_"+str(design[0])]+=1
            count["contrast_"+str(design[1])]+=1
            assert len(enc(q[0]))==len(enc(q[1]))
            for a,(deck,msg) in enumerate(zip(data,q,strict=True)):
                lessons=prefix+[(msg,y)]
                assert all(normalized(s) not in blocked for s,_ in lessons)
                assert all("title" not in s.lower() for s,_ in lessons)
                assert all(not held_vocab.intersection(re.findall("[a-z]+",s.lower()))
                           for pair in lessons for s in pair)
                pieces=pack(lessons,enc)
                deck[row,start:start+TICKS]=0
                deck[row,start:start+len(pieces)]=pieces
                count["final_"+COURSES[a]+"_"+str(m)+"_"+str((m+a*design[4])%3)]+=1
                if a==0:
                    count["new_contacts"]+=len(pieces)
                    count["new_teacher"]+=sum(bool(c&ANSWER) for c in pieces)
    common=compare(*data)
    report={}
    for name,z in zip(COURSES,data,strict=True):
        assert z.shape==(16,STEPS*TICKS+1) and not z[:,0].any() and not ((z&CODE)==7).any()
        for j in range(BATCH):
            if j in ROWS:
                assert not z[j,::TICKS].any()
            else:
                assert np.array_equal(z[j],raw[j,:z.shape[1]])
        check=audit(z,codec,hold)
        assert check["overlap"]==0
        report[name]=dict(stream=digest(z),row_hashes=[digest(row) for row in z],
                  responses=int(((z&ANSWER)>0).sum()),contacts=int((z>0).sum()),audit=check)
    for m in range(3):
        assert count[f"final_tied_{m}_{m}"]==1536
        assert all(count[f"final_mixed_{m}_{n}"]==512 for n in range(3))
    return data,dict(seed=i,steps=STEPS,batch=BATCH,ticks=TICKS,alphabet=ALPHABET,code=code(),
          rows=list(ROWS),course=signature([ENDINGS,DIRECTIONS,SEED]),held=len(hold),lock=SEAL,
          histories=2*STEPS,episodes=6*STEPS,prior=source,earlier=audit_parent,lessons=streams.hexdigest(),
          counts=dict(count),overlap=0,matched=common,schedule=report)


def create(h,i,verify):
    data,cfg=generate(h,i)
    p=folder(h,i)
    if not verify:
        p.mkdir(exist_ok=False)
        for k,z in zip(COURSES,data,strict=True):
            with (p/(k+".u16")).open("xb") as dst:
                assert dst.write(z.tobytes())==z.nbytes
        with (p/"settings.json").open("x",encoding="utf8") as f:
            json.dump(cfg,f,allow_nan=False,sort_keys=True)
    assert cfg==json.loads((p/"settings.json").read_bytes())
    for k,info in cfg["schedule"].items():
        assert sha(p/(k+".u16"))==info["stream"]
    print(i,cfg["matched"]["changed"],cfg["earlier"],cfg["counts"]["new_contacts"],
          cfg["counts"]["new_teacher"],sha(p/"settings.json"),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("h",type=Path)
    parser.add_argument("seeds",nargs="+",type=int,choices=(1,2,3))
    parser.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    for i in args.seeds:
        create(args.h,i,args.verify)
