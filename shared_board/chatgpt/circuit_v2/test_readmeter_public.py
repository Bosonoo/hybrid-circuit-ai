"""READMETER. Reconcile public aggregates against the original guided scores."""
import sys,csv,math
from collections import defaultdict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_education_public import M,table,key


def metrics(stem):
    rows=[]
    for file in sorted(M.glob("readmeter_"+stem+"_*.csv")):
        with file.open(encoding="utf8",newline="")as f:rows.extend(csv.DictReader(f))
    return rows


def identify(r):
    return int(r["seed"]),r["arm"],int(r["step"])


def summarise(group):
    n,a,h,s,u,v,f=[math.fsum(float(r[k])for r in group)for k in
                     ("labels","correct","guessed_stop","loss","pstop","actual","confident")]
    assert n and 0<=a<=n and 0<=h<=n and s>=0 and 0<=u<=n and 0<=v<=f+1e-3 and f<=n+.001
    return dict(labels=int(n),correct=int(a),guessed_stop=int(h),loss=s,
                nll=s/n,pstop=u/n,actual=v/n,confidence=f/n)


def recalc(t):
    guided={(key(v),v["window"]):v for v in table("guided")}
    writers={(key(v),v["window"]):v["writer"] for v in table("blocks")}
    writers.update({((v["seed"],v["arm"],0),0):v["starting"] for v in table("origins")})
    cells=defaultdict(list)
    for r in t["cells"]:
        cells[identify(r)].append(r)
    assert len(t["runs"])==len(cells)==len({identify(v)for v in t["runs"]})
    values={}
    for row in t["runs"]:
        i=identify(row)
        tag=dict(seed=i[0],arm=i[1],step=i[2])
        pointer=(i,int(row["window"]))
        mark=guided[pointer]
        assert row["writer"]==writers[pointer] and row["score"]==mark["proof"]
        block=cells[i]
        assert len(block)==48 and sorted(int(x["cell"])for x in block)==list(range(48))
        groups=defaultdict(list)
        for x in block:
            j=int(x["cell"])
            slot=("opening","early","later","end")[j%4]
            assert x["part"]==slot
            assert int(x["cross"])==(j//4)%2 and int(x["many"])==(j//8)%2 and int(x["size"])==j//16
            assert 0<=int(x["guessed_stop"])<=int(x["labels"])
            assert 0<=int(x["correct"])<=int(x["labels"])
            if slot=="end":assert int(x["correct"])==int(x["guessed_stop"])
            for k in ("all",slot,"cross"+str(x["cross"]),"many"+str(x["many"]),"size"+str(x["size"])):
                groups[k].append(x)
        tab={}
        for k,x in sorted(groups.items()):
            if not sum(int(v["labels"])for v in x):continue
            tab[k]=summarise(x)
            t["summary"].append(dict(**tag,part=k,**tab[k]))
        assert tab["end"]["labels"]==tab["opening"]["labels"]==192
        assert tab["all"]["labels"]==int(mark["labels"]) and tab["all"]["correct"]==int(mark["correct"])
        assert abs(tab["all"]["nll"]-float(mark["nll"]))<=1e-6
        values[i]=tab
    for (seed,arm,step),new in sorted(values.items()):
        if not step or (seed,arm,0) not in values:continue
        initial=values[seed,arm,0]
        assert new.keys()==initial.keys()
        for k in initial:
            assert new[k]["labels"]==initial[k]["labels"]
        def gain(k):
            return initial[k]["loss"]-new[k]["loss"]
        delta=gain("all")
        share=gain("later")/delta if delta>0 else -1.
        a,b=initial["opening"],new["opening"]
        first=(gain("opening")+gain("early"))/(a["labels"]+initial["early"]["labels"])
        later=gain("later")/initial["later"]["labels"]
        t["changes"].append(dict(seed=seed,arm=arm,step=step,loss_reduction=delta,
                later_share=share,mostly_late=int(share>.5),first_gain=first,later_gain=later,per_piece=int(first>later and later>0),opened=b["correct"]-a["correct"],
                first_stop_old=a["guessed_stop"],first_stop_new=b["guessed_stop"],
                p_old=a["pstop"],p_new=b["pstop"],
                higher=int(b["guessed_stop"]>a["guessed_stop"]or b["pstop"]>=2*a["pstop"])))


def check():
    assert not sys.flags.optimize
    t=defaultdict(list)
    for name in ("cells","runs"):t[name]=metrics(name)
    assert t["runs"]
    recalc(t)
    for name in ("summary","changes"):
        expected=[{k:str(v)for k,v in x.items()}for x in t[name]]
        assert expected==metrics(name),name
    print("READMETER",len(t["runs"]),len(t["changes"]))


if __name__=="__main__":check()
