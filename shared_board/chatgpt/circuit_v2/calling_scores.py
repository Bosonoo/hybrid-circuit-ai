"""CALLING. How many facts do three independently sampled answers actually contain?

Verify archived free responses. Reassign them only for an examiner upper bound.
Neither the question classifier nor the writer gets any new information.
"""
from pathlib import Path
import sys
import json
from hashlib import sha256
from collections import defaultdict
from itertools import permutations
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import scriptorium_cases as original
import credit_cases as revision

KEYS=("name","object","job")
ORDERS=tuple(permutations(range(3)))
SWITCH=("sham","erase","swap")
CLASS=("missing","name","object","job","other","unfinished")


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def view(b,terms,line):
    """Only an exact, terminated answer earns credit. Empty targets never count."""
    assert len(terms)==3 and terms[1] and terms[2]
    assert len({v.casefold() for v in terms if v})==sum(bool(v) for v in terms)
    words=original.old.clean(line)
    answers=[b[k] for k in KEYS]
    raw=[z["text"].strip() if z["reason"]=="end" else None for z in answers]
    matrix=[[int(bool(t) and x==t) for t in terms] for x in raw]
    label=[]
    for x,row in zip(raw,matrix,strict=True):
        assert sum(row)<=1
        label.append(5 if x is None else 0 if not x else 4 if not any(row) else 1+row.index(1))
    def same(i,j):
        return int(bool(raw[i]) and raw[i]==raw[j])
    counts=[sum(matrix[j][p[j]] for j in range(3)) for p in ORDERS]
    best=max(counts)
    assert best==len(set(label)&{1,2,3})
    present=[int(bool(t) and t.casefold() in words) for t in terms]
    assert not present[0] or terms[0]
    return dict(accepted=int(bool(terms[0])),first=int(all(present)),shown_job=present[2],
                shown_object=present[1],given_name=label[0],given_object=label[1],given_job=label[2],
                same_nj=same(0,2),same_no=same(0,1),same_oj=same(1,2),
                all_same=same(0,1)*same(1,2),score=counts[0],available=best,
                recoverable=best-counts[0],triplet=int(counts[0]==3),possible=int(best==3),
                job_to_name=matrix[2][0],job_to_object=matrix[2][1],
                name_to_job=matrix[0][2],object_to_job=matrix[1][2],
                repeats_name=matrix[0][0]*matrix[2][0])


def totals(batch):
    r={k:sum(x[k] for x in batch) for k in (
        "accepted","first","shown_job","shown_object","same_nj","same_no","same_oj","all_same",
        "score","available","recoverable","triplet","possible","job_to_name","job_to_object",
        "name_to_job","object_to_job","repeats_name")}
    for a,k in enumerate(KEYS,1):
        for j,v in enumerate(CLASS):
            r[k+"_as_"+v]=sum(z["given_"+k]==j for z in batch)
        assert sum(r[k+"_as_"+v] for v in CLASS)==len(batch)
    assert r["score"]==sum(r[k+"_as_"+k] for k in KEYS)
    return dict(n=len(batch),**r)


def compare(left,right):
    same_both=left["accepted"]*right["accepted"]
    assert left["different"]==right["different"]<=same_both
    return dict(two=same_both,different=left["different"],
        both_first=left["first"]*right["first"],
        job_tracks_name=left["different"]*left["job_to_name"]*right["job_to_name"],
        job_tracks_job=int(left["different"] and left["given_job"]==right["given_job"]==3),
        both_triplets=left["different"]*left["triplet"]*right["triplet"])


def table(case,part,books):
    natural=part in case.PANEL
    panel=part if natural else "return"
    items,z=case.audit(panel,books)
    tasks=case.cases(panel)
    rows=[]
    for j0,item in enumerate(items):
        d,j=divmod(j0,len(tasks))
        assert (item["draw"],item["j"])==(d,j)
        b=books[d][j]
        task=tasks[j]
        who=case.named(panel,task,b)
        line=b["opening"]["text"] if case.carry(panel) else original.old.first(b["story"]["text"])
        row=view(b,(who,task["item"],task["job"]),line)
        assert [item[k] for k in ("name","object","role")]==[
            int(row["given_"+k]==i) for i,k in enumerate(KEYS,1)]
        assert item["valid"]==row["accepted"]
        rows.append(dict(j=j,draw=d,different=item["different"],words=item["words"],
                         stopped=item["stopped"],proof=item["proof"],**row))
    n=len(tasks)
    pairs=[dict(j=j,**compare(rows[j],rows[j+n])) for j in range(n)]
    groups={"all":rows,"first":[r for r in rows if r["first"]],
            "rest":[r for r in rows if not r["first"]]}
    return rows,pairs,[dict(group=k,**totals(v)) for k,v in groups.items()],items,z


def collect(t,name,case,p,a,i,engine,k):
    read=lambda f:report.read((p/f).relative_to(report.DATA))
    cfg=read("settings.json")
    assert (cfg["actor"],cfg["seed"],cfg["course"],cfg["engine"])==(a,i,k,engine)
    assert cfg["hold"]==case.lock()
    expected=["remix"] if k=="reference" else [*case.PANEL,*(SWITCH if k!="prior" else ())]
    assert cfg["parts"]==expected
    setup=sha(p/"settings.json")
    done=(p/"restart.json").is_file()
    proof=read("restart.json") if done else {}
    if done:
        assert proof["setup"]==setup and set(proof["parts"])==set(expected)
    copies={}
    for part in expected:
        path=p/(part+".json")
        if not path.is_file():
            assert not done
            continue
        item=read(path.name)
        raw=path.with_suffix(".private").read_bytes()
        assert item["part"]==part and item["settings"]==setup and sha256(raw).hexdigest()==item["proof"]
        rows,pairs,groups,truth,score=table(case,part,json.loads(raw))
        assert item["items"]==case.signature(truth) and item["score"]==score
        receipt=sha(path)
        if done:
            assert proof["parts"][part]==dict(source=receipt,
                    matches=[case.signature(z["witness"]) for z in item["replay"]])
        copies[part]=item["proof"]
        if part=="sham":
            assert copies["return"]==copies["sham"]
        tag=dict(study=name,actor=a,seed=i,course=k,engine=engine,part=part,
                 natural=int(part in case.PANEL),restarted=int(done))
        for key,data in (("items",rows),("pairs",pairs),("panels",groups)):
            t[key].extend(dict(**tag,**r) for r in data)
        d={n:sum(r[n] for r in pairs) for n in pairs[0] if n!="j"}
        t["sources"].append(dict(**tag,source=receipt,contents=item["proof"],settings=setup,
              restart=sha(p/"restart.json") if done else "pending",**d))


def audit():
    t=defaultdict(list)
    for name,case,arms in (("scriptorium",original,("prior","early","open")),
                           ("credit",revision,("reference","early"))):
        for a in case.PARENTS:
            for i in (1,2,3):
                for engine in ("graph","eager","cpu"):
                    for k in arms:
                        p=report.DATA/("v2"+name+"roll"+engine+k+a+str(i))
                        if (p/"settings.json").is_file():
                            collect(t,name,case,p,a,i,engine,k)
    return t


def emit():
    t=audit()
    for k,rows in t.items():
        n=730 if k in ("sources","panels") else 1100
        for j in range(0,len(rows),n):
            report.output("calling_"+k+"_%02d.csv"%(1+j//n),rows[j:j+n])
    print("CALLING",len(t["sources"]),len(t["items"]),len(t["pairs"]))


if __name__=="__main__":
    emit()
