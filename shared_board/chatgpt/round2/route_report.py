"""Y1. Recompute the grades from public per-history symbols and generated worlds."""
from pathlib import Path
import argparse
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import WORK,HERE,load_json,save_json
from route_book import ANSWER,OK
from route_panels import N,DEPTH,panel
from social_report import retention,ORDER
from spatial_report import draw,rate
from joint_report import pct

EXPECT = {a:dict(D=True,W=False,L=a=="C",X=False,Q=True,A=a=="C",V=a=="C",R=False) for a in "CG"}
COUNT = 2*N


def summarize(row,target):
    def values(k):
        read = row[k]
        assert len(read)==COUNT
        assert set(read)<=set("0123" if k in ("held","precise","said") else "01")
        return np.fromiter(map(int,read),dtype=np.int64)
    speech = values("said")
    held = values("held")
    fine = values("precise")
    assert np.all((speech==3)|(values("ended")==1))
    assert np.all((fine==3)|(fine==held))
    assert set(target)=={0,1,2} and (np.bincount(target)==COUNT//3).all()
    good = (speech==target)&(held==target)
    pair = good[:N]&good[N:]
    moved,ink = values("motion"),values("ink")
    freq = lambda x:int(x.sum())
    return dict(n=COUNT,sentence=freq(speech==target),held=freq(held==target),fine=freq(fine==target),
                both=freq(good),pairs=freq(pair),contact=freq(values("contact")),ack=freq(values("ack")),
                motion=freq(moved),ink=freq(ink),quiet=freq((ink+moved)==0),ended=freq(values("ended")),
                ack_count=row["ack_count"])


def grade(z,delta):
    def meets(s):
        return (min(pct(s,k) for k in ("sentence","held"))>=90 and
                pct(s,"both")>=85 and 2*pct(s,"pairs")>=75)
    passed = {k:meets(z[k]) for k in DEPTH}
    passed["Q"] = all(pct(z[k],"quiet")>=95 and pct(z[k],"contact")<=1 for k in "DW")
    original = pct(z["L"],"both")
    passed["A"] = (passed["L"] and pct(z["donor"],"both")>=75 and original-pct(z["own"],"both")>=50)
    passed["V"] = (passed["L"] and original-pct(z["voltage"],"both")<=5
                   and original-pct(z["clear"],"both")>=40)
    passed["R"] = min(delta[:3])>=-3 and min(delta[3:])>=-5
    return passed


def earlier(get,tag,paired=False):
    social = get("social",tag)["F"]
    layout = get("layout",tag)
    return (retention(get,tag,paired=paired)[:9]+[pct(social["all"],"exact")]+
            [rate(draw(layout[k])) for k in ("S","D","H")])


def examples(evidence,story,mode,world):
    rows,want,view,checksum,proof = world
    assert story["example"]==proof
    ex = story["full" if mode=="donor" else mode]
    for i,j in enumerate((0,N)):
        start,end = ex["history"][i],ex["final"][mode][i]
        assert [x[0] for x in start]+[end["question"],end["move"]]==rows[j]
        assert bool(int(evidence["ended"][j]))==end["done"]
        y = end["said"]
        value = ANSWER.index(y) if y in ANSWER and end["done"] else 3
        assert int(evidence["said"][j])==value
        assert bool(int(evidence["ack"][j]))==(end["response"]==OK and end["finished"])
        trace = np.array(end["trace"])
        assert trace.shape==(150,4)
        assert trace[:,3].any()==bool(int(evidence["contact"][j]))
        error = np.linalg.norm(trace[-10:,None,:2]-view.xy[j][None],axis=2).max(0)
        for k,r in (("held",1.5),("precise",1.)):
            code = int(evidence[k][j])
            if code<3:
                assert error[code]<=r+.0001
            else:
                assert error.min()>=r-.0001


def report(export=False,prefix="Y1",base="O1R",expect=EXPECT,updates=14400,
           build=panel,salt=314011,against=None,extra=None):
    folder = HERE/"results"/prefix
    lines = [prefix+" | Follow the same spoken route. 384 histories, 192 matched pairs per row.",
             "On every row the last two columns are spoken acknowledgements after the opener and actions.",
             "Other counts are histories. Fine means all last ten ticks within 1 pixel, held within 1.5.",
             "Donor and own score the same voltage intervention. Voltage and clear run at every turn.",
             "Run  test     exact held fine both pairs quiet move ink press ack   earlier ok / total"]
    records,worlds = {},{}
    for name in ORDER:
        def get(k,tag=prefix):
            src = tag[:-1] if tag.endswith("f") else tag
            path = HERE/"results"/src/f"{tag}_{name}_{k}_result.json"
            if export and src==prefix:
                save_json(path,load_json(WORK/path.name))
            return load_json(path)
        info = get("route")
        path = folder/f"{name}_first.json"
        if export:
            save_json(path,load_json(WORK/f"{prefix}_{name}_route_examples.json"),compact=True)
        ex = load_json(path)
        prior = get("layout",base)["meta"]
        meta = info["meta"]
        assert info["name"]==meta["name"]==name and info["started"]<=info["ended"]
        assert info["quiet"]==20 and info["movement"]==150 and info["salt"]==salt
        assert meta["updates"]==updates and meta["previous"]==base
        assert prior["practice"]==meta["parent"] and meta["model_parent"]==prior["model_hash"]
        added = 0 if extra is None else extra[name[0]]
        assert meta.get("additional",0)==added
        assert meta["state"]==prior["state"] and meta["total"]==prior["total"]+added
        if name[0]=="G":
            twin = records["C"+name[1]][0]
            assert all(info[k]["inputs"]==twin[k]["inputs"] for k in DEPTH)
            assert twin["meta"]["practice"]==meta["practice"]
            assert all(abs(twin["meta"][k]/meta[k]-1)<.01 for k in ("total","trainable"))
        for k in ("alias","language","memory","retention","pictures","sequence","follow","social","layout"):
            x,y = get(k),get(k,against or base)
            assert x["name"]==y["name"]==name and x["meta"]==meta
            assert y["meta"]==get("layout",against or base)["meta"]
            for f in ("panels","inputs"):
                if f in x:
                    assert x[f]==y[f]
            for a in dict(alias=["D","S"],layout=["S","D","H"]).get(k,()):
                assert x[a]["inputs"]==y[a]["inputs"]
        z = {}
        for k,length in DEPTH.items():
            code = (k,int(name[1]))
            if code not in worlds:
                worlds[code] = build(*code,salt)
            world = worlds[code]
            assert info[k]["inputs"]==world[3]
            assert info[k]["want"]=="".join(map(str,world[1]))
            assert np.all(world[1][:N]!=world[1][N:])
            for mode in (("full","donor","own","voltage","clear") if k=="L" else ("full",)):
                source = mode if mode!="own" else "donor"
                row = info[k][source]
                examples(row,ex[k],source,world)
                target = np.roll(world[1],N) if mode=="donor" else world[1]
                key = k if mode=="full" else mode
                z[key] = counts = summarize(row,target)
                ack = counts["ack_count"]
                assert 0<=ack<=COUNT*(length+1)
                keys = ("sentence","held","fine","both","pairs","quiet","motion","ink","contact","ack")
                lines.append(f"{name}   {key:7}  "+" ".join(f"{counts[t]:4}" for t in keys)+
                             f"    {ack:6}/{COUNT*(length+1):6}")
        before = earlier(get,against or base,paired=True)
        after = earlier(get,prefix,paired=True)
        delta = [x-y for x,y in zip(after,before)]
        records[name] = info,z,grade(z,delta),before,after,delta
    if expect is None:
        return records,lines
    lines.append("\nRetention %. paired-M2 T1 named 8/8 M1R P I1 H1-D H1-S Q1-F O1-S O1-D O1-H.")
    for name,(info,z,g,b,a,d) in records.items():
        for label,v in (("before",b),("after ",a),("change",d)):
            lines.append(name+" "+label+" "+" ".join(f"{x:6.2f}" for x in v))
        m = info["meta"]
        lines.append(f"{name} {m['total']} parameters, {m['trainable']} trained, {m['state']} state values.")
    for arm,pred in expect.items():
        for key,val in pred.items():
            ok = [records[arm+s][2][key] for s in "123"]
            lines.append(f"{arm} {key}  "+"".join("P" if x else "F" for x in ok)+
                         ("  PASS" if all(ok) else "  FAIL")+("  RIGHT" if all(ok)==val else "  WRONG"))
        other = "G" if arm=="C" else "C"
        lead = min(pct(records[arm+s][1][k],"both")-pct(records[other+s][1][k],"both")
                   for k in "LX" for s in "123")
        test = lead>=10 and all(records[arm+s][2][k] for s in "123" for k in "DLAV")
        lines.append(f"{arm} smallest L or X lead {lead:.3f} points. Comparative criterion "+("met" if test else "missed"))
    txt = "\n".join(lines)+"\n"
    path = folder/"digest.txt"
    if export:
        path.write_text(txt,encoding="utf-8",newline="\n")
    assert path.read_text(encoding="utf-8")==txt
    print(txt)
    return records


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--export",action="store_true")
    ap.add_argument("--base",default="O1R")
    a = ap.parse_args()
    report(a.export,base=a.base)
