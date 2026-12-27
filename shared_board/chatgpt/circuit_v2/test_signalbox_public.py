"""Rebuild SIGNALBOX turnover, durability, displacements and group counts from public rows."""
from pathlib import Path
import sys,csv,random
from collections import Counter,defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import tramline_cases as t
g=t.c
BASE=Path(__file__).resolve().parent/"metrics"
LABELS=t.LETTERS+"?"


def world():
    r=random.Random(g.SALT)
    seats=r.sample(range(g.N),g.N)
    word=r.sample(range(g.N),g.N)
    pos={v:i for i,v in enumerate(seats)}
    for panel in t.seats():
        for x,y,z in panel:
            assert (pos[x]+word[y])%23==pos[z]
    return pos,t.seats()[1]


def codes(line):
    a=line["symbols"].split(".")
    assert list(map(len,a))==[16]*7+[3]
    return tuple(LABELS.index(v) for v in "".join(a))


def errors(deck,guess,pos):
    out=defaultdict(Counter)
    n,other,left,right=0,0,0,0
    for (x,y,z),a in zip(deck,guess,strict=True):
        if a==z:continue
        n+=1
        for k,v in zip(("place","service","intended"),(x,y,z),strict=True):
            out[k][v]+=1
        if a==23:
            other+=1
            continue
        left+=int(a==x)
        right+=int(a==y)
        out["guess"][a]+=1
        out["offset"][(pos[a]-pos[z])%23]+=1
    data=dict(errors=n,blank=other,echo_place=left,echo_service=right)
    for k in ("place","service","intended","guess","offset"):
        data["largest_"+k]=max(out[k].values(),default=0)
        data["different_"+k]=len(out[k])
    data["common_offset"]=int(n>=30 and 4*data["largest_offset"]>=3*n)
    data["same_answer"]=int(n>=30 and 4*data["largest_guess"]>=3*n)
    return data


def track(tag,course):
    pos,deck=world()
    gold=tuple(z for x,y,z in deck)
    assert len(course)==1281 and [int(x["step"])for x in course]==list(range(0,32001,25))
    practice=[int(p["practice"])for p in course]
    monitor=[int(p["monitor"])for p in course]
    choices=[codes(p)for p in course]
    good=[tuple(i==j for i,j in zip(vector,gold,strict=True))for vector in choices]
    assert list(map(sum,good))==monitor and all(0<=v<=300 for v in practice)
    pass_now=[p>=297 and m>=104 for p,m in zip(practice,monitor,strict=True)]
    count=0
    longest=0
    collapses=set()
    for j,passed in enumerate(pass_now):
        if passed:
            count+=1
            longest=max(count,longest)
            # Count exits once, not once for each high reading preceding that drop.
            for at in range(j+1,min(len(course),j+41)):
                if practice[at]<297:break
                if monitor[at]*3<115:
                    collapses.add(at)
                    break
        else:count=0
    peak=monitor.index(max(monitor))
    low=min(range(peak+1,len(course)),key=lambda k:monitor[k])if peak+1<len(course)else peak
    start=next((j for j,e in enumerate(pass_now)if e),None)
    examples=[]
    for kind,n in (("best",peak),("later_low",low),("last",len(course)-1)):
        details=errors(deck,choices[n],pos)
        assert details["errors"]==115-monitor[n]
        examples.append(dict(**tag,where=kind,step=n*25,practice=practice[n],monitor=monitor[n],**details))
    durable=[sum(b)for b in zip(*good[-80:],strict=True)]
    useful=sum(v>=72 for v in durable)
    flicks=sum(v==115 for v in monitor)
    short=[]
    for j in range(1,len(course)):
        fixed=sum(not a and b for a,b in zip(good[j-1],good[j],strict=True))
        lost=sum(a and not b for a,b in zip(good[j-1],good[j],strict=True))
        change=sum(a!=b for a,b in zip(choices[j-1],choices[j],strict=True))
        assert fixed-lost==monitor[j]-monitor[j-1]
        raw=int(course[j]["raw_change"])
        assert int(course[j]["fixed"])==fixed and int(course[j]["lost"])==lost
        assert int(course[j]["change"])==change and fixed+lost<=change<=raw<=115
        if j>1200:
            short.append((fixed,lost,change,raw,int(practice[j]==practice[j-1]==300)))
    fixed,lost,changes,raw,both=list(map(sum,zip(*short)))
    assert len(short)==80 and fixed-lost==monitor[-1]-monitor[-81]
    perfect=sum(z[2]for z in short if z[4])
    per=[]
    for j,(x,y,z)in enumerate(deck):
        per.append(dict(**tag,index=j,place=x,service=y,intended=z,n=durable[j],
            ever=int(any(v[j]for v in good)),last=int(good[-1][j]),
            changes=sum(choices[k][j]!=choices[k-1][j]for k in range(1201,len(course)))))
    assert sum(v["changes"]for v in per)==changes
    return dict(**tag,best=monitor[peak],best_at=25*peak,final=monitor[-1],
          later_low=monitor[low],fall=monitor[peak]-monitor[low],subsequent=int(peak<1280),
          first=-1 if start is None else 25*start,high=sum(pass_now),perfect=flicks,
          streak=longest,span=max(longest-1,0)*25,collapses=len(collapses),
          ever=sum(v["ever"]for v in per),any_last=sum(v>0 for v in durable),durable=useful,
          always=sum(v==80 for v in durable),all_last=sum(durable),fixed=fixed,lost=lost,flips=changes,
          raw_flips=raw,practice_perfect=both,perfect_flips=perfect,other_flips=changes-perfect,
          fragile=int(monitor[peak]>=104 and useful<92 and min(fixed,lost)>=10)),examples,per


def summarize(records):
    seq=defaultdict(list)
    for item in records:
        seq[item["study"],int(item["seed"]),item["arm"]].append(item)
    assert seq
    report,events,items=[],[],[]
    for (study,i,arm),rows in sorted(seq.items()):
        assert study in ("homeroom","crosstown")and i in (1,2,3)
        key=dict(study=study,seed=i,arm=arm)
        summary,err,detail=track(key,rows)
        report.append(summary)
        events.extend(err)
        items.extend(detail)
    return dict(summary=report,intervals=events,items=items)


def read(part):
    values=[]
    for path in sorted(BASE.glob("signalbox_"+part+"_???.csv")):
        with path.open(encoding="utf8",newline="")as f:values.extend(csv.DictReader(f))
    return values


def test():
    pos,deck=world()
    moved=[(lambda i:next(v for v in pos if pos[v]==(pos[i]+4)%23))(q[2])for q in deck]
    ans=errors(deck,moved,pos)
    assert ans["common_offset"]and not ans["same_answer"]
    assert errors(deck,[4]*115,pos)["same_answer"]
    assert not errors(deck,[23]*115,pos)["common_offset"]
    assert not errors(deck,[q[2]for q in deck],pos)["errors"]
    print("Diagnostic controls passed")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    test()
    if sys.argv[1:]!=["test"]:
        proof=summarize(read("series"))
        for k,values in proof.items():
            assert read(k)==[{a:str(b) for a,b in row.items()}for row in values]
        files=read("sources")
        assert len(files)==len(proof["summary"])
        assert all(len(k[field])==64 for k in files for field in ("fit","payload","shape","alphabet"))
        print("SIGNALBOX",len(files),"curves",len(proof["items"]),"cases")
