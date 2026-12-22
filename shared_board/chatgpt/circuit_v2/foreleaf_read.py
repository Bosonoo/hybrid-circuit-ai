"""Independent FORELEAF lexical count. Produce a reading copy in private storage only."""
from collections import Counter
from pathlib import Path
from hashlib import sha256
import sys
import json
import argparse
sys.path.insert(0,str(Path(__file__).resolve().parent))
import foreleaf_cases as task
from scriptorium_cases import COURSES,PARENTS,prompts,carry
from midstream_cases import exact,clean


def get(f):
    return json.loads(f.read_bytes())


def digest(f):
    return sha256(f.read_bytes()).hexdigest()


def inspect(h,a,i,k):
    suffix=k+a+str(i)
    q=h/("v2foreleaf"+suffix)
    p=h/("v2scriptoriumrollgraph"+suffix)
    result=get(q/"result.json")
    assert digest(q/"result.json")==get(q/"restart.json")["result"]
    assert result["inputs"]==[digest(q/(s+str(d)+".json")) for s in task.PANEL for d in range(2)]
    cases=[]
    public=[]
    reader=[]
    for panel in task.PANEL:
        assert digest(p/(panel+".private"))==get(p/(panel+".json"))["proof"]
        books=get(p/(panel+".private"))
        for d in range(2):
            current=q/(panel+str(d)+".private")
            audit=get(current.with_suffix(".json"))
            assert digest(current)==audit["proof"]
            assert digest(p/(panel+".json"))==audit["input"]["source"]
            blocks=get(current)
            rows=task.records(panel,d,books,blocks)
            assert task.signature(rows)==audit["trials"]
            cases+=rows
            if not task.transfer(panel):
                continue
            for j,b in enumerate(books[d]):
                t=task.cases(panel)[j]
                who=task.named(panel,t,b)
                item=t["item"]
                job=t["job"]
                story=b["story"]["text"]
                words=Counter(clean(story))
                before=b.get("opening",{}).get("text","")
                p0=Counter(clean(before))
                replies={r["target"]:r["values"]["chosen"] for r in rows if r["j"]==j}
                direct=blocks["name"]["answers"]["direct"][j]
                what=blocks["object"]["answers"]["chosen"][j]
                as_name=exact(what,who)
                measure=dict(actor=a,seed=i,course=k,panel=panel,j=j,draw=d,
                      name_as_item=as_name,harm=replies["object"]["harm"],
                      harm_as_name=as_name*replies["object"]["harm"],
                      strict_name=replies["name"]["strict"],strict_line=replies["line"]["strict"],
                      split_words=len(story.split()),exact_words=words.total(),
                      name_hits=words[who.casefold()] if who else 0,
                      direct_hits=words[direct["text"].strip().casefold()] if direct["text"].strip() else 0,
                      item_hits=words[item],job_hits=words[job],opening_item=p0[item],opening_job=p0[job],
                      source=audit["proof"])
                public.append(measure)
                request=t["request"] if carry(panel) else prompts(panel)[j]
                reader.append((measure,request,before,story,blocks,t))
    assert task.signature(cases)==result["trials"]
    scores,twins=task.summary(cases)
    assert task.verdict(cases,scores,twins)==result["decision"]
    assert len(reader)==48
    return public,reader


def quote(text):
    return "\n".join("    "+part for part in (text or "(empty)").splitlines())


def build(h,a,i,k):
    public,examples=inspect(h,a,i,k)
    header=["# What the writer found on the page",
       f"Private reading copy · {a} · seed {i} · {k}",
       "Two samples on each of 24 requests. Examples passing both paper checks appear first. "
       "The rest include incorrect replies and unsuccessful starts. The apparent length below counts "
       "whitespace-separated words. A long output can still have repetitions or lose the plot.",
       "These are four independent questions asked from a copy of the actual ending, before further training. "
       "A positive choice provides a simulated reading of the beginning. There is no physical pointer here. "
       "The uninterrupted author's original state was verified. Its separate fading comparison trace was "
       "reconstructed from its own words for this test.",
       "The controlled alternatives compare the same saved state. The incorrect page shows what would have happened "
       "on seeing the other draft. These alternatives are diagnostic and do not enter the live choice."]
    for m,prompt,opening,story,bank,t in sorted(examples,key=lambda v:(
            -v[0]["strict_name"],-v[0]["strict_line"],v[0]["panel"],v[0]["j"],v[0]["draw"])):
        p=m["panel"]
        j=m["j"]
        header.extend([f"## {p} · request {j+1} · draft {m['draw']+1}",
                       "Original request",quote(prompt)])
        if carry(p):
            header.extend(["Writer's opening",quote(opening),"Owner follow-up",quote(prompts(p)[j])])
        header.extend([f"The body contains {m['split_words']} words by whitespace. "
                   f"The earlier chosen name occurred {m['name_hits']} times as a word. "
                   f"The requested job and item occurred {m['job_hits']} and {m['item_hits']} times.",
                   "### Four questions from the ending"])
        for kind in task.TEST:
            b=bank[kind]
            viewed=b["contacts"][j]["access"]
            header.extend([quote(task.prompts(p)[kind]),"The writer "+(
              "opened the first page." if viewed else "answered from its own state.")])
            for arm,label in (("chosen","Delivered"),("direct","Without page"),("own","Opening"),
                        ("blank","Blank"),("other","Other opening"),("last","Last page")):
                response=b["answers"][arm][j]
                header.extend([label+(" (truncated)" if response["reason"]=="limit" else ""),
                               quote(response["text"])])
        header.extend(["### Story body in full",quote(story)])
    return ("\n\n".join(header)+"\n").encode("utf8"),public


def main(h,a,i,k,verify=False):
    directory=h.resolve()/"private_readings"
    assert directory.is_dir() and directory==directory.resolve()
    assert not directory.is_relative_to(Path(__file__).resolve().parent)
    dest=directory/("through_the_last_page_"+k+"_"+a+"_"+str(i)+".md")
    content,rows=build(h,a,i,k)
    if not verify:
        with dest.open("xb") as output:
            output.write(content)
    assert dest.read_bytes()==content
    print(a,i,k,[sum(r[f] for r in rows) for f in (
           "strict_name","strict_line","harm","name_as_item","harm_as_name")],len(rows),digest(dest))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("h",type=Path)
    parser.add_argument("a",choices=PARENTS)
    parser.add_argument("i",type=int,choices=(1,2,3))
    parser.add_argument("k",choices=COURSES)
    parser.add_argument("--verify",action="store_true")
    main(**vars(parser.parse_args()))
