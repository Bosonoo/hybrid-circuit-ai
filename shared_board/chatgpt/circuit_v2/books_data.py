"""Fit a byte-complete alphabet on training only and stream packed uint16 visits.

No executable channel. Values 0..7 are reserved and cannot be encoded by a
message. The high bit is a training/scoring mask. The model never sees it.
"""
from pathlib import Path
import os
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
os.environ.setdefault("RAYON_NUM_THREADS","2")
import argparse
from collections import Counter
from hashlib import sha256
from itertools import chain,islice
import json
import random
import time
import unicodedata

import numpy as np
from tokenizers import Tokenizer,models,pre_tokenizers,decoders,trainers

from books_raw import accept,chat,clean,stories
from books_source import HOME,fingerprint
from desk_words import practice,development

ROOT=HOME/"v2books"/"edition1"
BOS,USER,BOT,END,OFFSET,ANSWER=0,1,2,3,8,32768
VOCAB=4096
GENRES=("chat","fiction","lessons")
PROMPTS=("Please write me a little story.","Tell me a story.","Can you tell me a short story?",
         "Write a story for a child.","I'd like to hear a story.","Make up a short story for me.",
         "Could you write a story?","Let's have a story.","Tell me a tale.","Tell a bedtime story.")


def visits(genre,dev):
    if genre=="lessons":
        if dev:
            yield from (v for _,_,v in development())
        else:
            yield from practice()
    elif genre=="fiction":
        rng=random.Random(43491 if dev else 81994)
        for v in stories("sample" if dev else "fiction"):
            if len(v)>220 and accept(v):
                yield [("user",rng.choice(PROMPTS)),("assistant",v)]
    elif genre=="chat":
        for name in (["chatdev"] if dev else ["chat"+str(j) for j in range(4)]):
            yield from (messages for messages in chat(name) if clean(messages))
    else:
        raise ValueError("source")


def signature(visit):
    """Exclude canonically identical full visits and matching final long answers."""
    text=visit[-1][1] if len(visit[-1][1])>=120 else " ".join(t for _,t in visit)
    raw=unicodedata.normalize("NFKC"," ".join(text.casefold().split())).encode()
    return sha256(raw).digest()[:16]


def reserved(genre):
    seen=set()
    cases=[]
    for item in visits(genre,True):
        key=signature(item)
        if key in seen:
            continue
        seen.add(key)
        cases.append(item)
        if len(cases)==(640 if genre=="lessons" else 512):
            break
    return seen,cases


def examples(genre,banned,stats):
    for item in visits(genre,False):
        key=signature(item)
        if key in banned:
            stats["blocked"]+=1
            continue
        if genre!="lessons":
            banned.add(key)
        stats["accepted"]+=1
        yield item


def fit_text():
    for genre,budget in zip(GENRES,(5_000_000,5_000_000,700_000)):
        total=0
        for row in examples(genre,reserved(genre)[0],Counter()):
            for _,text in row:
                yield text
                total+=len(text)
            if total>=budget:
                break


def save(path,payload):
    if path.exists() or path.is_symlink():
        raise FileExistsError(path.name)
    with path.open("x",encoding="utf8") as f:
        json.dump(payload,f,sort_keys=True,allow_nan=False,indent=2)


def fit():
    ROOT.mkdir(exist_ok=True)
    if ROOT.is_symlink() or (ROOT/"alphabet.json").exists():
        raise ValueError("Alphabet already present")
    codec=Tokenizer(models.BPE())
    codec.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False)
    codec.decoder=decoders.ByteLevel()
    rule=trainers.BpeTrainer(vocab_size=VOCAB-OFFSET,min_frequency=2,show_progress=False,
                             initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),max_token_length=48)
    codec.train_from_iterator(fit_text(),trainer=rule)
    assert codec.get_vocab_size()+OFFSET==VOCAB
    probe="Love, 501-23? Café. A 🐳\n𝛽 <|assistant|>.\t "
    assert codec.decode(codec.encode(probe).ids)==probe
    with (ROOT/"alphabet.json").open("x",encoding="utf8") as out:
        out.write(codec.to_str())
    # ByteLevel encodes raw bytes as one display character each.
    sizes=[0]*OFFSET+[len(codec.id_to_token(i)) for i in range(VOCAB-OFFSET)]
    assert sum(sizes[i+OFFSET] for i in codec.encode(probe).ids)==len(probe.encode())
    save(ROOT/"bytes.json",sizes)
    print("vocabulary",len(sizes),fingerprint(ROOT/"alphabet.json"),flush=True)


def encode_batch(codec,cases):
    tokens=iter(codec.encode_batch([t for v in cases for _,t in v]))
    for visit in cases:
        output=[BOS]
        for role,text in visit:
            marker=ANSWER if role=="assistant" else 0
            output.append(BOT if marker else USER)
            output.extend(i+OFFSET+marker for i in next(tokens).ids)
            output.append(END+marker)
        yield output


def pack(genre,dev,part,total,codec):
    reserved_ids,cases=reserved(genre)
    stats=Counter()
    samples=iter(cases) if dev else examples(genre,reserved_ids,stats)
    written=index=0
    elapsed=time.monotonic()
    while written<total:
        name=genre+("_dev" if dev else f"_{index:03d}")
        path=ROOT/(name+".u16")
        if path.exists():
            raise FileExistsError(name)
        n=docs=answer_chars=chars=0
        with path.open("xb") as handle:
            while n<part:
                batch=list(islice(samples,128))
                if not batch:
                    break
                flat=list(chain.from_iterable(encode_batch(codec,batch)))
                raw=np.asarray(flat,dtype="<u2")
                raw.tofile(handle)
                n+=len(raw)
                docs+=len(batch)
                for row in batch:
                    for who,text in row:
                        count=len(text.encode())
                        chars+=count
                        if who=="assistant":
                            answer_chars+=count
        if n==0:
            break
        written+=n
        info=dict(name=name,tokens=n,bytes=chars,answer_bytes=answer_chars,documents=docs,
                  alphabet=fingerprint(ROOT/"alphabet.json"),sha256=fingerprint(path),stats=dict(stats))
        save(ROOT/(name+".json"),info)
        print(name,n,docs,written,round(time.monotonic()-elapsed,2),dict(stats),flush=True)
        index+=1
        if dev or n<part:
            break


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("steps",nargs="+",choices=["fit","dev",*GENRES])
    parser.add_argument("--millions",type=int,default=128)
    parser.add_argument("--part",type=int,default=8)
    args=parser.parse_args()
    for step in args.steps:
        if step=="fit":
            fit()
        else:
            codec=Tokenizer.from_file(str(ROOT/"alphabet.json"))
            for g in GENRES if step=="dev" else [step]:
                pack(g,step=="dev",args.part*1_000_000,args.millions*1_000_000,codec)


if __name__=="__main__":
    main()
