"""Report only aggregate checks and numeric outputs from frozen replays."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import clauseway_clock as run
import report

FIELDS="content words characters role item name echo okay_word only_number done count first_stop first_p first_rank equal trace prefix identical".split()


def emit():
    assert not sys.flags.optimize
    h=report.DATA.resolve()
    rows=[]
    marks=[]
    counts=[]
    load=lambda p:report.read(p.relative_to(h))
    for i in (1,2,3):
        for a in run.pc.PARENTS:
            root=run.folder(h,a,i)
            if not (root/"settings.json").is_file():continue
            cfg=load(root/"settings.json")
            assert cfg["seed"]==i and cfg["actor"]==a and cfg["card"]==run.study.lock()
            assert run.digest(run.sw.folder(h,a,i)/"result.json")==cfg["source"]
            assert all(run.digest(Path(__file__).with_name(k+".py"))==v for k,v in cfg["script"].items())
            mark=run.digest(root/"settings.json")
            again=(root/"restart.json").is_file()
            result=root/"result.json"
            key=dict(actor=a,seed=i)
            start=len(rows)
            seen=[]
            for j in [*run.study.VISITS,16]:
                f=root/("case%02d.json"%j)
                if not f.is_file():continue
                packet=load(f)
                assert packet["seal"]==mark
                seen.append(run.digest(f))
                for z in packet["rows"]:
                    m=z["site"]
                    assert z["script"]==j//4
                    if j==16:
                        q,expected,goal=run.study.NEW[m][1:4]
                    else:
                        q,expected,goal=run.c.PLANS[j//4][m]
                    assert expected==z["wanted"]
                    kind=("wait"if not goal else "number" if goal.isdigit() else "reply"if goal=="OK" else goal)
                    assert set(z["outputs"])==set(run.study.ARMS)
                    for arm in run.study.ARMS:
                        item=z["outputs"][arm]
                        assert item is None or set(item)==set(FIELDS)
                        row=dict(**key,j=j,site=m,kind=kind,arm=arm,present=int(item is not None),
                            replay=int(again),case=seen[-1],**{k:v for k,v in z.items()if k not in ("outputs","site")})
                        row.update({k:(item[k] if item is not None else (""if k=="trace" else -1))for k in FIELDS})
                        rows.append(row)
            if result.is_file():
                assert len(seen)==5 and load(result)==dict(files=seen,seal=mark)
            if again:
                assert load(root/"restart.json")==dict(mark=run.digest(result),sequence=[16,12,8,4,0])
            marks.append(dict(**key,packets=len(seen),course=cfg["card"],parent=cfg["source"],settings=mark,
                 full=int(result.is_file()),replay=int(again)))
            for arm in run.study.ARMS:
                for j in ("ordinary","new"):
                    r=[x for x in rows[start:]if x["arm"]==arm and (x["j"]==16)==(j=="new")]
                    if not r:continue
                    active=[x for x in r if x["wanted"]!=2 and x["kind"]!="discussion"]
                    receipts=[x for x in r if x["sent"]==1]
                    stories=[x for x in r if x["kind"]=="story"]
                    count=lambda z,k:sum(x[k]==1 for x in z)
                    counts.append(dict(**key,arm=arm,block=j,n=len(r),route=count(r,"route"),
                       active=len(active),present=count(active,"present"),correct=count(active,"content"),
                       story=len(stories),opening=count(stories,"content"),complete=count(r,"turn"),
                       noun=count(stories,"item"),role=count(stories,"role"),first=count(stories,"name"),
                       receipts=len(receipts),exact=count(receipts,"equal"),early=sum(
                       x["done"]==1 and x["words"]<6 for x in stories),replay=int(again)))
            print(a,i,len(seen),len(rows)-start,int(again))
    if rows:report.output("clauseway_choices.csv",rows)
    if marks:report.output("clauseway_sets.csv",marks)
    if counts:report.output("clauseway_summary.csv",counts)


if __name__=="__main__":
    emit()
