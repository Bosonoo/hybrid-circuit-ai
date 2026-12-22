"""Recheck three readers against the same decisions, write examples privately."""
from pathlib import Path
from collections import Counter
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from foreleaf_read import (get,digest,inspect,task,quote,COURSES,PARENTS,argparse)

READERS=("original","roles","reversed")
LABELS=("Earlier reader","Roles lesson","Counterbalanced")
KEY=("chosen","direct","own","blank","other")


def check(h,a,i,k):
    base=h/("v2scriptoriumrollgraph"+k+a+str(i))
    parent=h/("v2foreleaf"+k+a+str(i))
    programs=[h/("v2"+name+k+a+str(i)) for name in ("versoread","versorreplies")]
    valid,_=inspect(h,a,i,k)
    assert len(valid)==48
    for p in programs:
        assert get(p/"restart.json")["source"]==digest(p/"result.json")
    groups=[[],[]]
    examples=[]
    counts=Counter()
    for v in ("single","return"):
        books=get(base/(v+".private"))
        for d in range(2):
            key=v+str(d)
            orig=get(parent/(key+".private"))
            modes=[]
            for n,p in enumerate(programs):
                block=get(p/(key+".json"))
                assert digest(p/(key+".private"))==block["proof"]
                modes.append(get(p/(key+".private"))["real"])
                groups[n].append(block)
            for j,t in enumerate(task.cases(v)):
                book=books[d][j]
                twin=books[1-d][j]
                expected=task.named(v,t,book)
                alt=task.named(v,t,twin)
                old=task.old(book)
                focus=0
                rows=[]
                for what in task.TEST:
                    branch=orig[what]
                    took=branch["contacts"][j]["access"]
                    arms=[]
                    for n,section in enumerate((branch["answers"],*(b[what] for b in modes))):
                        outputs={r:section[r][j] for r in KEY}
                        assert outputs["chosen"]==outputs["own" if took else "direct"]
                        assert outputs["direct"]==outputs["blank"]==branch["answers"]["direct"][j]
                        votes={r:task.score(t,what,o,expected,alt,old) for r,o in outputs.items()}
                        score=votes["chosen"][0]
                        strict=int(bool(what in task.PRIMARY and expected and alt and alt!=expected and
                           took and score and not votes["direct"][0] and not votes["blank"][0] and
                           votes["other"][1] and branch["read"]["own"][j]["exact"] and
                           branch["read"]["other"][j]["exact"]))
                        if n>0:
                            matches=[r for r in groups[n-1][-1]["data"] if r["j"]==j and r["kind"]=="real"
                                   and r["path"]=="chosen" and r["what"]==what]
                            assert len(matches)==1 and matches[0]["matched"]==task.signature(outputs["chosen"])
                            assert (score,strict)==(matches[0]["correct"],matches[0]["strict"])
                        if what=="name" and strict and n==1:
                            focus=1+int("know" in outputs["direct"]["text"])
                        counts[n,"correct"]+=score
                        counts[n,"strict"]+=strict
                        arms.append((outputs,score,strict))
                    rows.append((what,took,arms))
                examples.append((focus,v,d,j,book,twin,expected,alt,rows,t))
    for group,p in zip(groups,programs,strict=True):
        ordered=sorted(group,key=lambda x:(x["panel"],x["draw"]))
        assert task.signature(ordered)==get(p/"result.json")["blocks"]
    return counts,sorted(examples,key=lambda r:(-r[0],r[1],r[2],r[3]))


def opening(b):
    return (b.get("opening",{}).get("text","")+"\n"+b["story"]["text"] if "opening" in b
            else b["story"]["text"]).replace("\n"," ")[:288]


def build(h,a,i,k):
    import scriptorium_cases as s
    stats,history=check(h,a,i,k)
    notes=["# When the writer checked its own work",f"Private reading copy · {a} · seed {i} · {k}",
           "48 drafts from 24 requests. All four questions start at the same endpoint, with no clues from other replies. "
           "The decision to inspect comes from a learned comparison before the page is shown. "
           "All three readers use that same decision. On a look the simulator displays the opening automatically. "
           "No mouse movements or typing are scored in this copy.",
           "A strict repair here requires a correct answer after the check, errors on direct and blank trials, "
           "and the counterpart name on switching to its twin's opening. Strict name repairs appear first. "
           "The continuation score accepts the requested job or item in a new line starting with the name. "
           "Read the words as well as the score. Spelling a name cannot establish a coherent plot."]
    for n,label in enumerate(LABELS):
        notes.append(f"**{label}** · {stats[n,'correct']}/192 answers · {stats[n,'strict']} strict repairs")
    for ix,(_,v,d,j,book,other,who,twin,rows,t) in enumerate(history,1):
        story=book["story"]["text"]
        notes.extend(["---",f"## {ix}. {who or 'Unscored opening'} · {len(story.split()):,} words",
            f"{v} · request {j+1} · draw {d+1} · body only in word count",
            "Owner request",quote(t["request"] if s.carry(v) else s.prompts(v)[j])])
        if s.carry(v):
            notes.extend(["Second request",quote(s.prompts(v)[j])])
        notes.extend(["What the opening could show",quote(opening(book)),
            "Twin opening under the same request",quote(opening(other))])
        for what,took,versions in rows:
            notes.extend(["### "+task.prompts(v)[what],
               "**Chose to inspect.**" if took else "**Chose to answer directly.**",
               "No display and blank control agreed",quote(versions[0][0]["direct"]["text"])])
            for label,(answers,point,strict) in zip(LABELS,versions,strict=True):
                status="strict repair" if strict else "scored correct" if point else "miss"
                notes.extend([f"**{label}** · {status}",quote(answers["chosen"]["text"])])
                if not took:
                    notes.extend(["Opening if supplied",quote(answers["own"]["text"])])
                notes.extend(["Other draft if supplied",quote(answers["other"]["text"])])
        notes.extend(["### Story body",quote(story)])
    return ("\n\n".join(notes)+"\n").encode("utf8"),stats,history


def main(h,a,i,k,verify=False):
    directory=h.resolve()/"private_readings"
    assert directory==directory.resolve() and directory.is_dir()
    assert not directory.is_relative_to(Path(__file__).resolve().parent)
    dest=directory/("when_the_writer_checked_"+k+"_"+a+"_"+str(i)+".md")
    content,rows,docs=build(h,a,i,k)
    if not verify:
        with dest.open("xb") as output:
            output.write(content)
    assert dest.read_bytes()==content
    print(a,i,k,len(docs),[(rows[j,"correct"],rows[j,"strict"]) for j in range(3)],digest(dest))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("h",type=Path)
    parser.add_argument("a",choices=PARENTS)
    parser.add_argument("i",type=int,choices=(1,2,3))
    parser.add_argument("k",choices=COURSES)
    parser.add_argument("--verify",action="store_true")
    main(**vars(parser.parse_args()))
