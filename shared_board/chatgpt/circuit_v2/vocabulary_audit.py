"""Look for incidental evaluation names in private practice inventories.

These are complete source parts accessible to a condition, including any
unused suffixes after an early stop. They upper bound *distinct* names
available in the finite parts, not total exposures under repeated reading.
Only public test indices, counts and digests leave the private data area.
"""
from hashlib import sha256
from pathlib import Path
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_pack import ALPHABET
from overlap_text import HOME,GROUPS,ROOT,digest
from candid_cases import PEOPLE,visits
from vellum_cases import TOPICS
import report


def inventories():
    yield "candid",PEOPLE
    yield "vellum",[row[0] for row in TOPICS]


def occurrences(text,person):
    # WORDS uses spaces between normalized ASCII words and NUL at a
    # boundary. Count overlapping adjacent copies of the same name.
    needle=b" "+person.lower().encode("ascii")+b" "
    count=start=0
    while True:
        at=text.find(needle,start)
        if at<0:
            return count
        count+=1
        start=at+len(needle)-1


def inspect(source):
    records=[]
    for k in range(GROUPS[source]):
        label=f"{source}_{k:03d}"
        folder=HOME/label
        meta=json.loads((folder/"manifest.json").read_bytes())
        assert meta["alphabet"]==ALPHABET and digest(ROOT/(label+".u16"))==meta["input"]
        raw=(folder/"words").read_bytes()
        assert sha256(raw).hexdigest()==meta["files"]["words"]
        raw=b" "+raw
        for task,people in inventories():
            for i,person in enumerate(people):
                n=occurrences(raw,person)
                records.append(dict(source=source,part=k,task=task,index=i,occurrences=n,input_sha=meta["input"]))
    return records


def eligible(rows,sources):
    rows=[row for row in rows if row["source"] in sources]
    assert all(sum(1 for row in rows if row["source"]==key)==GROUPS[key]*(len(PEOPLE)+len(TOPICS))
               for key in sources)
    excluded={(z["task"],int(z["index"])) for z in rows if int(z["occurrences"])>0}
    def clean(n):
        return ("candid",PEOPLE.index(n)) not in excluded
    candid={i for i,side,row in visits() if not side and clean(row[1][1][1]) and clean(row[2][1][1])}
    vellum={i for i in range(len(TOPICS)) if ("vellum",i) not in excluded}
    return candid,vellum


def main():
    rows=[]
    for group,n in GROUPS.items():
        if not all((HOME/f"{group}_{j:03d}"/"manifest.json").exists() for j in range(n)):
            print(group,"not indexed")
            continue
        subset=inspect(group)
        print(group,sum(r["occurrences"] for r in subset),flush=True)
        rows+=subset
    report.output("books_name_inventory.csv",rows)
    for sources in ({"chat","fiction","salon","fables","situations"},
                    {"chat","fiction","salon","ballads","castclean"}):
        a,b=eligible(rows,sources)
        print(sorted(sources),"CANDID clean topics",sorted(a),"VELLUM",sorted(b))


if __name__=="__main__":
    main()
