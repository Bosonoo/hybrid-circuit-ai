"""Assemble private training-only single scenes from the existing pinned PG-19 shards.

Keep the same author partition, content filters and public-domain period as
the chapter study. No evaluation book, concatenated story or new download.
A scene ends at a paragraph break and need not resolve the entire plot.
"""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

from book_shelves import load,SHELVES,chapters
from book_chapters import candidates,CUT
from book_library import records,public
from book_salon import accept,WEAK
from candid_cases import PEOPLE

POOL=public.HOME/"v2books"/"lantern_training_scenes.jsonl"
RARE=re.compile(r"\b(?:"+"|".join(map(re.escape,PEOPLE))+r")\b",re.I)


def extra(text):
    # Do not recut an ordinary short chapter. Select a single final scene
    # from a longer section. No overlap with a sibling scene in this book.
    for segment in CUT.split(text.replace("\r\n","\n")):
        if len(segment)<15500:
            continue
        paragraphs=segment.strip().split("\n\n")
        words=0
        tail=[]
        for part in reversed(paragraphs):
            words+=len(part.split())
            tail.append(part)
            if words>=1450:
                break
        if words>1990 or len(tail)<6:
            continue
        yield from candidates("\n\n".join(reversed(tail)))


def scenes():
    if public.fingerprint(POOL)!=POOL.with_suffix(".sha").read_text(encoding="ascii"):
        raise ValueError("wrong private scene collection")
    with POOL.open(encoding="utf8") as stream:
        for line in stream:
            yield json.loads(line)


def build(target=8900):
    load()
    # Retain all original chapters in the seen set, even if they are held.
    seen={x["mark"] for split in (True,False) for x in chapters(SHELVES,split)}
    counts=Counter()
    permitted=accept()
    with POOL.open("x",encoding="utf8",newline="\n") as out:
        for shelf in SHELVES:
            for obj in records(shelf,["text","short_book_title","publication_date"]):
                title=obj["short_book_title"].casefold()
                if (not 1400<=obj["publication_date"]<1919 or " by " not in title or
                        " by various" in title):
                    continue
                author=sha256(title.rsplit(" by ",1)[-1].encode()).digest()
                if author[0]%8==0:
                    continue
                selected=0
                for text,names,nouns in extra(obj["text"]):
                    mark=sha256(" ".join(text.lower().split()).encode()).hexdigest()
                    if mark in seen or RARE.search(text) or WEAK.search(text) or not permitted([("assistant",text)]):
                        continue
                    seen.add(mark)
                    record=dict(mark=mark,text=text,names=names,nouns=nouns,author=author.hex())
                    out.write(json.dumps(record,ensure_ascii=False,separators=(",",":"))+"\n")
                    counts["scenes"]+=1
                    counts["words"]+=len(text.split())
                    selected+=1
                    if selected==8 or counts["scenes"]>=target:
                        break
                counts["books"]+=int(selected>0)
                if counts["scenes"]>=target:
                    break
            print(shelf,dict(counts),flush=True)
            if counts["scenes"]>=target:
                break
    mark=public.fingerprint(POOL)
    with POOL.with_suffix(".sha").open("x",encoding="ascii") as f:
        f.write(mark)
    print("training-only scenes",dict(counts),mark,flush=True)


if __name__=="__main__":
    build()
