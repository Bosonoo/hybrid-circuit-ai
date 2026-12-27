"""CABSHIFT. Cross-check the original and repeat tapes and reduce to outcome codes."""
from pathlib import Path
import json,hashlib,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import cabshift as exp
import test_cabshift_public as check
import report
from cabshift import study,o
from test_carriage_public import rows

def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def load(file):
    return json.loads(file.read_bytes())


def main(src,out):
    exp.m.split(src,out)
    runs,items=[],[]
    for i in (1,2,3):
        for a in study.ARMS:
            root=exp.path(out,i,a)
            if not (root/"repeat.json").is_file():continue
            parent=study.dest(out,i,a)
            first,repeat=(parent/f"trips_{phase}.json"for phase in ("exam","repeat"))
            original=load(first)["proof"]
            assert original==load(repeat)["proof"]
            r,s=(root/f"{phase}.json"for phase in ("exam","repeat"))
            u,v=load(r),load(s)
            p=u["proof"]
            assert p==v["proof"] and p["seed"]==i and p["arm"]==a
            assert p["tests"]==check.stamp(exp.TESTS)
            assert p["code"]==digest(Path(exp.__file__))
            assert p["writer"]==original["writer"] and p["alphabet"]==original["alphabet"]
            assert p["layout"]==load(parent/"exam.json")["proof"]["layout"]
            assert p["source"]==check.stamp(original)
            alpha=p["alphabet"]
            assert len(alpha)==len(set(alpha))==23
            records=original["records"]["original"]
            for j,(answers,line)in enumerate(zip(p["records"],records,strict=True)):
                codes=[]
                for (k,b),result in zip(exp.TESTS,answers,strict=True):
                    assert len(result)==6 and all(result[h] in (0,1)for h in (1,3,5))
                    assert all(result[h]in range(4096)for h in (0,2,4))
                    codes.append(o.parse(result,alpha))
                    if b in (0,63):
                        src_key={"live":("live","separate"),"there":("there","empty0"),
                                 "swap":("there","there")}[k][int(b>0)]
                        ix=j^int(k=="swap"and b==63)
                        assert result==records[ix]["replies"][src_key]
                items.append(dict(seed=i,arm=a,j=j,source=check.stamp(line),codes=check.encode(codes)))
            runs.append(dict(seed=i,arm=a,writer=p["writer"],parent_exam=digest(first),
                parent_repeat=digest(repeat),exam=digest(r),repeat=digest(s),code=p["code"],
                raw=check.stamp(p),reduction=check.stamp([q["codes"]for q in items[-270:]]),
                replay=1,ticks=p["ticks"],seconds=u["seconds"]+v["seconds"],
                slowest=max(u["seconds"],v["seconds"]),peak=max(u["peak"],v["peak"]),
                maximum=max(u["maximum"],v["maximum"])))
    t=check.derive(runs,items,rows("onward","milepost"),rows("trips","milepost"))
    for key,records in dict(runs=runs,items=items,**t).items():
        for i in range(0,len(records),270):
            report.output(f"cabshift_{key}_{i//270+1:03d}.csv",records[i:i+270])
    print(len(runs),"verified endpoints")
    for row in t["decisions"]:
        if row["candidate"]or row["transferred"]:print(row)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    main(*map(Path,sys.argv[1:3]))
