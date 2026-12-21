"""TRESTLE. Reconstruct the preflight question defect without changing or scoring either deck."""
from pathlib import Path
from hashlib import sha256
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import trestle_cases as lessons

DRAFT="1444eac3a62cd2bc5a0e3439641f362c63af8684a9bdaac7b7a53e2378c8f6ff"
SEALED="4bc6e819efaa9a7996a8cc0b187c57f27ef53bf15e4d82297009ff72fc9f5944"


def code(which):
    raw=Path(__file__).with_name("trestle_"+which+".py").read_bytes()
    source=raw.decode("utf8")
    current,old=((r'return re.sub(r"\bred\b",c,exam.ask(w,6))','return exam.ask(w,6).replace("red",c)')
        if which=="cases" else ("v2trestlelesson","v2trestledata"))
    assert source.count(current)==1
    return sha256(raw).hexdigest(),sha256(source.replace(current,old).encode()).hexdigest()


def revision():
    stories=[lessons.account(i,j,f) for i in range(3) for j in range(64) for f in lessons.exam.TELLINGS]
    before=[]
    after=[]
    for i in range(3):
        for w in (0,1,2):
            for b in (0,1):
                current=lessons.challenge(i,w,b)
                word=lessons.EVALUATION[i][1][b]
                earlier=lessons.exam.ask(w,6).replace("red",word) if w!=2 else current
                before.append(earlier)
                after.append(current)
    previous=lessons.signature([lessons.previous.lock(),lessons.SEED,lessons.STEPS,lessons.COURSES,
            lessons.WIDTH,lessons.ROWS,lessons.TASKS,lessons.EVALUATION,stories,before])
    assert previous==DRAFT and lessons.lock()==SEALED
    assert all("coloured" in s for i,s in enumerate(after) if i%6 in (2,3))
    return sum(x!=y for x,y in zip(before,after,strict=True))


def compare(h,i,take):
    path=h/f"v2trestledata{i}"
    new=h/f"v2trestlelesson{i}"
    one=take(path/"settings.json")
    two=take(new/"settings.json")
    assert one["lock"]==DRAFT and two["lock"]==SEALED
    assert one["seed"]==two["seed"]==i
    assert {k for k,v in one.items() if v!=two[k]}=={"code","lock"} and one.keys()==two.keys()
    row=dict(seed=i,initial=DRAFT,corrected=SEALED,changed_questions=revision(),total_questions=18,
             trained_on_draft=0,old_settings=lessons.signature(one),settings=lessons.signature(two))
    for k in ("cases","data"):
        curr,orig=code(k)
        assert two["code"]["trestle_"+k]==curr and one["code"]["trestle_"+k]==orig
        row[k]=curr
        row["old_"+k]=orig
    for file,key in (("stream","stream"),("against","contrasts")):
        before,after=[sha256((p/(file+".u16")).read_bytes()).hexdigest() for p in (path,new)]
        assert before==after==one[key]==two[key]
        row[key]=after
    return row


def emit():
    result=[compare(report.DATA,i,lambda p:report.read(p.relative_to(report.DATA))) for i in (1,2,3)]
    report.output("trestle_edition.csv",result)
    print("TRESTLE preflight",len(result),"packs matched")


if __name__=="__main__":
    emit()
