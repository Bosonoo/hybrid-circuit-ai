"""Find self-contained chapter boundaries in public training shards.

The output is a private training *source*, never used at inference.
A complete chapter of a novel is not necessarily a complete story.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_library import records,sources,public
from book_mix import suitable,WORDS

BAN=re.compile(r"(?i:\b(?:copyright|transcriber|footnote|illustration|chapter|vol\.|gutenberg|"
               r"appendix|translator|edition|contents|publisher|subscription|published|"
               r"licen[cs]e|digitized|advertisement|distributed|printed by|preface|"
               r"execution|torture\w*|slavery|\w*slave|prejudice|opium|duel|"
               r"pistol|gun|whip\w*|assault\w*|lynch\w*|crime|violence|villain|"
               r"racial|racis\w*|race|savages?|negro\w*|nigg\w*|injun\w*|"
               r"Moss|Eve)\b|[<>\[\]_|]|(?:\d\W*){4})|[A-Z]{5,}")
CUT=re.compile(r"\n[ \t]*\n[ \t]*\n+|(?im:^[ \t]*(?:chapter|part|book) +(?:[ivxlcdm]+|\d+)[.: \t-]*[^\n]{0,80}$)")
WORDS_MORE=WORDS|set(("key gold silver fox dog street hut stranger school farm king queen prince king "
        "river voice smoke hill road woods owl letter horse kitchen table window room watch sky "
        "bridge garden village rock bear forest paper road castle ship island sea shore wind rain "
        "snow morning night train doctor park door book bell basket boat field mountain coat hat "
        "box flowers tree little house ship cottage home friend money beach lake rope horse").split())
STOP=set(("The A At And What Where As Why When Will One But An If It In Do To He Then Here How Tell "
          "Is Who Could Yes No Yet Was She By For This Be Shall You Of On Because There My Our His "
          "Your We From With After Once Now So These Did All There That They Only Oh Well Still Not "
          "Would Sir Miss Mrs Mr Little Good Every First Poor Old Lady Day While I Just Some Let God "
          "King Queen Next Dear Great Such Last Her Master Though Before Out Soon Down Upon Nor Are "
          "That Having Perhaps Then Us Why Much Very He There Me Those You Nothing Thus Like Had "
          "Their Have Just Every See Never Ah Other Good While Right About May Its Shall Did Into Can").split())


def candidates(text):
    text=text.replace("\r\n","\n")
    for body in CUT.split(text):
        if not 5150<=len(body)<=15300:
            continue
        lines=body.strip().split("\n\n")
        while lines and len(lines[0].strip())<=90 and not lines[0].endswith((".","!","?","'","\"")):
            lines.pop(0)
        if len(lines)<6:
            continue
        text="\n\n".join(" ".join(p.split()) for p in lines if p.strip())
        if text.count('"')+text.count("“")*2<10 or text.count(" the ")<12 or text.count(" and ")<6:
            continue
        if not 1200<=len(text.split())<=2250:
            continue
        if not re.search(r"""[.?!][\u2019\u201d"']?$""",text) or not re.match(r"""^[\u2018\u201c"']?[A-Z]""",text):
            continue
        if BAN.search(text) or not suitable(text,15500):
            continue
        words=re.findall("[A-Za-z]+",text)
        proper=Counter(w for w in words if w.istitle() and 3<=len(w)<=11 and w not in STOP)
        common=Counter(w.casefold() for w in words)
        names=[k for k,n in proper.most_common(10) if n>=4 and common[k.lower()]==n]
        objects=[k for k,n in common.most_common() if n>=3 and k in WORDS_MORE and k not in ("little","home","day")]
        if names and objects:
            yield text,names[:4],objects[:5]


def stage(shard):
    root=public.HOME/"v2books"
    dest=root/(shard+"_chapters.jsonl")
    counts=Counter()
    seen=set()
    with dest.open("x",encoding="utf8",newline="\n") as sink:
        for item in records(shard,["text","short_book_title","publication_date"]):
            counts["books"]+=1
            title=item["short_book_title"].casefold()
            if not (1400<=item["publication_date"]<1919) or " by " not in title or " by various" in title:
                continue
            # Assign the author's entire contribution to one partition.
            author=sha256(title.rsplit(" by ",1)[-1].encode()).digest()
            held=author[0]%8==0
            for text,names,nouns in candidates(item["text"]):
                sig=sha256(" ".join(text.lower().split()).encode()).hexdigest()
                if sig in seen:
                    continue
                seen.add(sig)
                counts["reserved" if held else "practice"]+=1
                counts["words"]+=len(text.split())
                frame=dict(held=held,author=author.hex(),text=text,names=names,nouns=nouns,mark=sig)
                sink.write(json.dumps(frame,ensure_ascii=False)+"\n")
            if counts["books"]%300==0:
                print(shard,dict(counts),flush=True)
    mark=public.fingerprint(dest)
    with dest.with_suffix(".sha").open("x",encoding="ascii") as f:
        f.write(mark)
    print(shard,dict(counts),mark,flush=True)


def chapters(shards,held=False):
    seen=set()
    for shard in shards:
        src=public.HOME/"v2books"/(shard+"_chapters.jsonl")
        if public.fingerprint(src)!=src.with_suffix(".sha").read_text(encoding="ascii"):
            raise ValueError("chapter source changed")
        with src.open(encoding="utf8") as f:
            for row in f:
                obj=json.loads(row)
                if obj["held"]==held and obj["mark"] not in seen:
                    seen.add(obj["mark"])
                    yield obj


if __name__=="__main__":
    sources()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("parts",nargs="+",choices=("shelf0","shelf1","shelf2"))
    for source in p.parse_args().parts:
        stage(source)
