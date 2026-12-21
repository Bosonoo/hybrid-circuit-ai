"""SCHOOLBOOK. Did a writer carry a newly assembled answer or repeat an exercise?"""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import argparse
import csv
import io
import json
import re
import sys

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import autograph_cases as case
import autograph_course as course


def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def shape(t):
    """Restrict slots to one lexical word. Require an exact, case-sensitive match."""
    parts=re.split(r"(\{[njo]\})",t)
    return re.compile("".join(r"([A-Za-z]+)" if x.startswith("{") else re.escape(x) for x in parts))


OPEN=tuple(shape(t) for t in course.FIRST)
NEXT=tuple(shape(t) for t in course.NEXT)


def skeleton(text,templates):
    return int(any(x.fullmatch(text.strip()) for x in templates))


@lru_cache(maxsize=3)
def lesson(root,i):
    settings=read(course.folder(root,i)/"settings.json")
    assert settings["course"]==course.freeze() and settings["lock"]==case.lock()
    assert settings["seed"]==i and settings["episodes"]==case.STEPS*len(course.ROWS)
    proof=sha256()
    names,lines,cont=Counter(),Counter(),Counter()
    for j in range(settings["episodes"]):
        first,reports,panel,event,_=course.episode(i,j)
        proof.update(case.signature([first,reports,panel,event]).encode())
        assert reports[0][1]==reports[1][1]
        text=first[0][1]
        if panel!="assigned":
            name=text.split()[0].rstrip(",")
            assert name in course.NAMES
            names[name]+=1
            if panel=="sentence":
                assert skeleton(text,OPEN)
                lines[text]+=1
        if event in ("next","resume"):
            assert skeleton(reports[0][1],NEXT)
            cont[reports[0][1]]+=1
    assert settings["worlds"]==proof.hexdigest()
    assert sum(names.values())==5376 and sum(lines.values())==3072 and sum(cont.values())==1536
    return names,lines,cont


def folder(root,a,i,k):
    return root/("v2autographread"+k+a+str(i))


def evidence(root,a,i,k,panel):
    p=folder(root,a,i,k)
    settings=read(p/"settings.json")
    assert (settings["arm"],settings["seed"],settings["version"])==(a,i,k)
    assert settings["seal"]==case.lock()
    record=read(p/(panel+".json"))
    raw=p/(panel+".private")
    assert record["mode"]==panel and record["proof"]==digest(raw)
    tape=read(raw)
    data=case.assess(panel,tape)
    assert data==record["data"]
    return tape,data,record,settings


def measure(root,a,i,k,panel):
    tape,data,record,settings=evidence(root,a,i,k,panel)
    names,lines,cont=lesson(root,i)
    assigned=panel=="assigned"
    items=case.rows(panel)
    def get(row):
        j,d=row["j"],row["draw"]
        y={n:x[j] for n,x in tape[str(d)].items()}
        item=items[j]
        name=item["given"] if assigned else case.origin(case.kind(panel),item,y["opening"])
        assert (case.signature(name) if name else "")==row["original"]
        ok=row["valid"]
        familiar=int(bool(name) and name in names)
        novel=int(bool(name) and name not in names)
        if not assigned:
            assert familiar+novel==ok
        start=y["opening"]["text"].strip()
        after=y["continue"]["text"].strip() if not assigned else ""
        edit=y["change"]["text"].strip()
        object_word=y["object"]["text"].strip()
        job_word=y["job"]["text"].strip()
        actual=item["new"]
        common=0
        for x,z in zip(edit,actual):
            if x!=z:
                break
            common+=1
        firstline=case.kind(panel)=="sentence"
        return name,dict(valid=ok,known=ok*familiar,new=ok*novel,now=ok*row["immediate"],
            later=ok*row["later"],later_known=ok*familiar*row["later"],later_new=ok*novel*row["later"],
            both=ok*row["recall"],both_new=ok*novel*row["recall"],
            opening_exact=int(firstline and start in lines),opening_form=firstline*skeleton(start,OPEN),
            cont_exact=int(after in cont),cont_form=skeleton(after,NEXT),cont_grade=0 if assigned else row["line"],
            item=row["item"],job=row["job"],wrong_known_item=int(not row["item"] and object_word in course.ITEMS and object_word!=item["item"]),
            wrong_known_job=int(not row["job"] and job_word in course.JOBS and job_word!=item["job"]),
            ack=case.is_exact("OK",y["replace"]),edit=row["edit"],edit_spelling=case.is_exact(actual,y["change"]),
            edit_old=int(bool(name) and edit==name and edit!=actual),
            edit_common3=int(edit!=actual and common>=3),edit_known=int(edit in names and edit!=actual),
            edit_total=len(actual),edit_common=common,edit_unchanged=int(actual==name),complete=row["success"])
    totals=Counter()
    actual=[]
    for row in data["trials"]:
        n,c=get(row)
        totals.update(c)
        if c["valid"]:
            actual.append(n)
    assert totals["later"]==totals["later_known"]+totals["later_new"]
    return dict(arm=a,seed=i,version=k,panel=panel,n=len(data["trials"]),**totals,
        distinct=len(set(actual)),distinct_new=len(set(actual)-names.keys()),
        repeats=max(Counter(actual).values(),default=0),pool=len(names),
        panel_hash=record["proof"],model=settings["loaded"])


def write(path,rows,make):
    out=io.StringIO()
    w=csv.DictWriter(out,rows[0].keys(),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    text=out.getvalue()
    if make and path.exists():
        old=list(csv.reader(io.StringIO(path.read_text(encoding="utf8"))))
        new=list(csv.reader(io.StringIO(text)))
        assert old[0]==new[0] and all(x in new for x in old[1:])
    if make and (not path.exists() or text!=path.read_text(encoding="utf8")):
        path.write_text(text,encoding="utf8",newline="\n")
    assert text==path.read_text(encoding="utf8")


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("--build",action="store_true")
    args=cli.parse_args()
    f=ROOT/"metrics/schoolbook.csv"
    if args.build:
        targets=[(a,i,k) for a in case.PARENTS for i in (1,2,3) for k in case.CONDITIONS
                 if (folder(args.root,a,i,k)/"assigned.json").is_file()]
    else:
        old=list(csv.DictReader(io.StringIO(f.read_text(encoding="utf8"))))
        targets=list(dict.fromkeys((x["arm"],int(x["seed"]),x["version"]) for x in old))
    rows=[measure(args.root,*q,p) for q in targets for p in case.PANELS]
    write(f,rows,args.build)
    for r in rows:
        if r["panel"] in ("word","begin"):
            print(*[r[k] for k in ("arm","seed","version","panel","valid","known","later","later_new",
                "distinct","distinct_new","opening_form","cont_form","wrong_known_item","wrong_known_job","ack","edit","edit_common3")])
    print("SCHOOLBOOK",len(rows),sum(x["n"] for x in rows),digest(f))


if __name__=="__main__":
    main()
