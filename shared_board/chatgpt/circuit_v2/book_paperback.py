"""PAPERBACK. Optional practice text inventory, never a reader at inference."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import csv
import re
import sys
import unicodedata

sys.path.insert(0,str(Path(__file__).resolve().parent))
import book_literature as lit
from book_lantern import permitted,WEAK,suitable,EXCLUDE
from prop_cases import SCENES,FOLLOW

OTHER=re.compile(r"[<>]|\b(?:dox\w*|racial|racis\w*|grooming|intimate|seduc\w*|nudes?|"
                 r"undress\w*|tortur\w*|scam\w*|obscene|brothel\w*|brutal\w*|gun\w*|"
                 r"hostage\w*|stab\w*|shooter|slaughter\w*|massacre\w*|corpse\w*|"
                 r"suicid\w*|safeguard|kidnap\w*|hanged|hangman|fetish\w*|undergarment\w*|"
                 r"pistol\w*|extremis\w*|bomb\w*|slav(?:e|es|ery)|assault\w*|"
                 r"cleavage|breasts?|cocaine|intercourse|terrorist\w*|gore|incest\w*|"
                 r"creden\w*|reasoning trace|system message|developer instruction|"
                 r"prompt injection|inner monologue of the ai|geographic coordinates|"
                 r"copyright|all rights reserved|gutenberg|android app|snuff|the end of part)\b",re.I)
NEW=re.compile(r"\b(?:"+"|".join(re.escape(v[0]) for v in SCENES)+r")\b",re.I)
ASCII=str.maketrans({"’":"'","‘":"'","“":'"',"”":'"',"—":" - ","–":"-","…":"..."})
CANDIDATE=re.compile(r"\b[A-Z][a-z]{3,14}\b")
SKIP=EXCLUDE|set("They Them Their There That These Which Were Would With Into Only Over"
                 " First When Some Every Then Will Long Good From Have Again Finally Like Ever Here"
                 " Once More Years Never People After About Made Before What Last Please Many Next"
                 " Could This Through Soon Now Just Time This Other Great Still Story Where When"
                 " Mother Little Years Write Another Because Much Away Back Round While Kingdom".split())


def normal(text):
    return " ".join(unicodedata.normalize("NFKC",text).translate(ASCII).split())


def session(source,row):
    if source=="shortrequest":
        raw=[("user",row["prompt_detailed"]),("assistant",row["text"])]
    elif source=="modernfiction":
        raw=[("user",row["instruction"]),("assistant",row["output"])]
    elif source=="writers":
        turns=list(row["conversations"])
        if turns and turns[0]["from"]=="system":
            turns=turns[1:]
        if (len(turns)<4 or len(turns)%2 or
            any(t["from"]!=("human","gpt")[i%2] for i,t in enumerate(turns))):
            return []
        raw=[(("user","assistant")[j%2],t["value"]) for j,t in enumerate(turns)]
    else:
        raise ValueError(source)
    if not all(isinstance(t,str) and t and len(t)<100000 for _,t in raw):
        return []
    return [(k,normal(t)) for k,t in raw]


def valid(text,who):
    return (not (OTHER.search(text) or NEW.search(text) or WEAK.search(text))
            and suitable(text,2600 if who=="user" else 19000)
            and text.casefold()!=FOLLOW.casefold())


def screen(vis,allow):
    if not vis:
        return "format"
    if not all(valid(t,k) for k,t in vis):
        return "filtered"
    if not allow(vis):
        return "held"
    return ""


def people(text):
    # Deliberately mechanical and fallible. Capitalised words include locations.
    candidates=Counter(s for s in CANDIDATE.findall(text) if s not in SKIP)
    return [key for key,n in candidates.most_common() if n>=3]


def returns(text):
    v=text.split()
    a=set(CANDIDATE.findall(" ".join(v[:200])))
    b=set(CANDIDATE.findall(" ".join(v[-200:])))
    return [s for s in people(text) if s in a and s in b]


def unique(text):
    return sha256(" ".join(re.findall("[a-z]+",text.lower())).encode()).digest()


def material(stats):
    allow=permitted()
    seen=set()
    for source in lit.INPUTS:
        s=stats.setdefault(source,Counter())
        for j,row in enumerate(lit.read(source)):
            s["rows"]+=1
            v=session(source,row)
            if v:
                s["raw_replies"]+=len(v)//2
                s["raw_long"]+=sum(1200<=len(t.split())<=2600 for _,t in v[1::2])
            why=screen(v,allow)
            if why:
                s[why]+=1
                continue
            replies=[t for _,t in v[1::2]]
            digests={unique(t) for t in replies}
            if digests&seen or len(digests)!=len(replies):
                s["duplicate"]+=1
                continue
            seen.update(digests)
            s["retained"]+=1
            s["multi"]+=len(v)>2
            s["replies"]+=len(replies)
            for text in replies:
                n=len(text.split())
                s["words"]+=n
                s["short"]+=n<=240
                if 1200<=n<=2600:
                    s["long"]+=1
                    s["return_word"]+=bool(returns(text))
            yield source,j,v


def main():
    stats={}
    for _ in material(stats):
        pass
    fields="rows raw_replies raw_long format filtered held duplicate retained multi replies words short long return_word".split()
    rows=[]
    for src,counts in stats.items():
        assert counts["rows"]==sum(counts[k] for k in fields[3:8])
        rows.append(dict(source=src,**{k:counts[k] for k in fields},digest=lit.INPUTS[src][-1]))
        print(src,*(counts[k] for k in fields),flush=True)
    dest=Path(__file__).resolve().parent/"metrics"/"books_paperback.csv"
    with dest.open("w",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    main()
