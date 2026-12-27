"""MILEPOST. Verify every writer at the sealed endpoint, retain all matched outcomes.
Runs only on private, numeric study outputs and verified synthetic texts.
python -I -B milepost_scores.py INPUTS TRIALS
"""
from pathlib import Path
import sys
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import milepost as study
from milepost import o,visit
import midline_scores as ms
from midline_scores import first,h,r,report,split,w
import test_milepost_public as test
from test_milepost_public import earlier


def notes(rows,mask,tok):
    assert 1<=len(rows)<=study.LIMIT
    for raw,rt,x,xt in rows:
        assert 0<=raw<len(mask)and 0<=x<len(mask)and mask[x]
        assert rt in (0,1)and xt in (0,1)
    chosen=[x for _,_,x,_ in rows]
    assert 3 not in chosen[:-1]
    finished=chosen[-1]==3
    if finished:chosen=chosen[:-1]
    else:assert len(rows)==study.LIMIT
    assert all(x>=8 for x in chosen)
    text=tok.decode([v-8 for v in chosen])
    ties=sum(q[-1]for q in rows)
    gap=sum(q[0]!=q[2]for q in rows)
    return text,int(finished),ties,gap


def parse(src,out,i,lesson,d,t):
    tag=dict(seed=i,arm=lesson)
    tok,mask,letters,_,_=r.make_views(src,i)
    mask=mask.tolist()
    docs=[w.read(d/("trips_"+phase+".json"))for phase in ("exam","repeat")]
    p=docs[0]["proof"]
    assert p==docs[1]["proof"] and p["code"]==r.scripts()
    assert p["alphabet"]==letters and p["mask"]==w.stamp(mask)
    assert p["fresh"]==test.FRESH and p["trips"]==w.stamp(o.cases())
    base=w.read(d/"forms_exam.json")
    assert p["writer"]==base["whole"]and p["source"]==w.stamp(base)
    assert p["ticks"]>0 and max(v["maximum"]for v in docs)<86
    tickets=base["panels"]["0"]["reply"]
    fit=w.read(d/"fit.json")["spec"]
    info=fit["course"]
    assert info["lesson"]==lesson and info["manifest"]==study.PINS[lesson][i-1]
    assert info["tokens"]==info["count"]==4096 and info["fresh"]==test.FRESH
    assert info["first"]==info["second"]==288 and info["gap"]<224
    assert info["original"]==study.m.base.COURSES[i-1]
    t["trips"].append(dict(**tag,writer=p["writer"],source=p["source"],
       exam=w.digest(d/"trips_exam.json"),repeat=w.digest(d/"trips_repeat.json"),
       script=w.stamp(p["code"]),cases=p["fresh"],onward=earlier.DECK,lesson=info["manifest"],
       shared=info["shared"],episodes=info["pairings"],changed_words=info["tokens"],
       distinct=info["questions"],maximum=info["gap"],ticks=p["ticks"],seconds=sum(z["seconds"]for z in docs)))
    part=visit.UNSEEN
    for j,((a,b),line)in enumerate(zip(visit.held(),p["records"]["new"],strict=True)):
        x,_,m=part[a]
        n=part[b][2]
        assert set(line)==set(study.FRESH)
        for lane in study.FRESH:
            detail=line[lane]
            assert detail["first"]==tickets[a]
            for key in ("first","second"):
                raw,h1,v,h2,u,h3=detail[key]
                assert min(raw,v,u)>=0 and all(g in (0,1)for g in (h1,h2,h3))
            story,finished,ties,gap=notes(detail["account"],mask,tok)
            order,form,exact=test.phrasing(story,m,n)
            quiet,ended,problem,_=notes(detail["cancel"],mask,tok)
            stay=int(ended and len(detail["cancel"])==1 and not quiet and not problem)
            t["fresh"].append(dict(**tag,form=lane,j=j,a=a,b=b,start=x,mid=m,end=n,
                first=o.parse(detail["first"],letters),second=o.parse(detail["second"],letters),
                ordered=order,formed=form,exact=exact,finished=finished,ties=ties,raw_gap=gap,
                n=len(detail["account"]),quiet=stay,length=len(detail["cancel"]),
                first_tape=w.stamp(detail["first"]),second_tape=w.stamp(detail["second"]),
                post=detail["post"],account=w.stamp(detail["account"]),cancel=w.stamp(detail["cancel"])))
    for j,((a,b),line)in enumerate(zip(o.cases(),p["records"]["original"],strict=True)):
        replies=line["replies"]
        assert set(replies)==set(o.BRANCH)
        for raw,rt,x,xt,y,yt in replies.values():
            assert min(raw,x,y)>=0 and all(v in (0,1)for v in (rt,xt,yt))
        assert tickets[a]==replies["first"]
        inter=line["interrupt"]
        assert 3 not in inter[:-1]and min(inter)>=0
        silent=0 if inter==[3]else 1 if inter[-1]==3 else 2
        t["onward"].append(dict(**tag,j=j,first_i=a,next_i=b,start=part[a][0],middle=part[a][2],
               end=part[b][2],inter=silent,inter_len=len(inter),
               **{k:o.parse(replies[k],letters)for k in o.BRANCH},
               first_raw=w.stamp(tickets[a]),record=w.stamp(line),state=earlier.mark(line["saved"])))


def emit(src,out):
    split(src,out)
    ms.sources=first.sources=source=study.Input("named")
    study.install(source)
    first.check_model=ms.check_model
    t=defaultdict(list)
    for i in (1,2,3):
        orig=h.historic(src,i)
        h.at(t,i,"baseline",orig["whole"],orig,orig["stories"],orig["old"],orig["ordinary"],
              orig["items"],orig["proofs"],False)
        for a in study.ARMS:
            d=study.dest(out,i,a)
            if not(d/"trips_repeat.json").is_file():continue
            source.lesson=a
            temp=defaultdict(list)
            first.grade(src,out,i,"after",temp,orig)
            for key,rows in temp.items():
                for row in rows:
                    assert row["arm"]=="after"
                    row["arm"]=a
                    t[key].append(row)
            old=ms.m.destination
            try:
                ms.m.destination=study.dest
                ms.more(src,out,i,a,t)
            finally:ms.m.destination=old
            parse(src,out,i,a,d,t)
    for row in t["writers"]:row.pop("integrated")
    assert t["runs"]
    t.update(test.derive(t))
    for k,rows in t.items():
        size={"visits":288,"fresh":234,"onward":270}.get(k,512)
        for j in range(0,len(rows),size):
            report.output(f"milepost_{k}_{j//size+1:03d}.csv",rows[j:j+size])
    for row in t["transfer"]:print(row)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    emit(*map(Path,sys.argv[1:]))
