"""Regenerate numeric exhibits for the state recombination study.

Only public data. Run the symbolic graders and the historical recount
first to check the inputs. Optional --check reads the manuscript figure file.
Original ppm scores are rounded to the nearest displayed decimal. Matching
rates are rounded from exact integer ratios. Ties use the even digit.
"""
import argparse
import csv
from fractions import Fraction
from functools import lru_cache
from itertools import product
import json
from pathlib import Path
from statistics import median
import sys

HOME = Path(__file__).resolve().parent
sys.path.insert(0, str(HOME))
import factortable_cases as fc
import factortable_layout as grid


def read(prefix):
    paths = sorted((HOME/"metrics").glob(prefix+"_???.csv"))
    assert paths
    for j, p in enumerate(paths, 1):
        assert p.name == f"{prefix}_{j:03d}.csv"
        with p.open(encoding="utf8", newline="") as stream:
            yield from csv.DictReader(stream)


def pct(ppm, digits=2):
    # Both exact ties and half-way display values use nearest-even.
    y = Fraction(int(ppm), 10**(4-digits))
    v = round(y)
    return f"{v/10**digits:.{digits}f}"


def multi(row, columns):
    return [row[k] for k in columns.split()]


def legacy():
    count = {(r["arm"], r["seed"]): r for r in read("grover_results")}
    mk = {(r["arm"], r["seed"]): r for r in read("crossgrid_checks")}
    data = {(r["arm"], r["seed"], r["split"]): r for r in read("crossgrid_panel")
            if r["step"] == "32000" and r["panel"] == "Vtrain"}
    out = []
    for arm, label in zip(("rc","raw","shuffled"),("Cyclic +","Cyclic 0","Perm. +")):
        for i in "123":
            a = mk[arm, i]
            ref = count[arm, i]
            pred = data[arm,i,"both"]
            assert int(ref["practice"]) == 300
            assert int(a["practiced_ppm"]) == int(pred["taught_ppm"])
            stop = int(a["wrong"]) == 0
            assert stop == (int(a["same_error_ppm"]) == -1)
            out.append([label, i, ref["reserved"],
                        pct(a["practiced_ppm"]), pct(pred["clean_ppm"]),
                        pct(a["held_ppm"]), "—" if stop else pct(a["same_error_ppm"]),
                        f'{int(a["hit"]):,}'])
    return out


def geometry():
    out = []
    for i,t in enumerate(fc.TABLES,1):
        cells = fc.full(t)
        sham = fc.decks(t,"permute")[0]
        fixed = sum(s == d for s,d in zip(cells,sham))
        a, refl = grid.layout(cells)
        for name, lo, hi in [("All",300,529),("Monitor",300,415),("Reserved",415,529)]:
            part = [(u,v) for l,r,u,v in a if lo<=u<hi]
            vlist = [v for u,v in part if v<300]
            both = sum(lo<=v<hi and u<v for u,v in part)
            cross = sum(v>=300 and not lo<=v<hi for u,v in part)
            assert len(part) == len(vlist) + 2*both + cross
            out.append(["T"+str(i),name,f"{len(part):,}",f"{len(vlist):,}",
                        f"{both:,}",f"{cross:,}",str(len(set(vlist))),str(fixed)])
    return out


def tindex(t):
    return "T"+str(fc.TABLES.index(int(t))+1)


def label(t,s):
    return tindex(t)+" S"+str(fc.STARTS.index(int(s))+1)


def index(name, fields="table seed arm step", **where):
    data = {}
    for r in grid.load(name):
        if any(r[k]!=str(v) for k,v in where.items()):
            continue
        key = tuple(int(r[k]) if k in ("table","seed","step") else r[k] for k in fields.split())
        assert key not in data
        data[key]=r
    return data


def inputs():
    emb = 32*48
    total = sum([emb, *[2*v for v in (3*32*32,32**2,128*32,32*64,2*32)]])
    assert total == 22144
    a = [["Cyclic" if k.startswith("rule") else "Permuted",
          "0" if k.endswith("0") else "0.2", "9", k] for k in fc.ARMS]
    return a


def combinations():
    for t,s in product(fc.TABLES,fc.STARTS):
        yield t,s,label(t,s)


def percent(row,cols):
    return [pct(row[k]) for k in cols.split()]


def main_scores(n):
    z=index("paired","table seed",step=n,panel="all")
    assert len(z)==9
    return [[tag,*percent(z[t,s],"clean_decay clean_zero diff random advantage forward repeat")]
            for t,s,tag in combinations()]


def panelcheck():
    z=index("gates","table panel",step=8000)
    alt=index("panels","table seed",step=8000,arm="permute",panel="all",
              split="physical",destination="practised")
    out=[]
    for t in fc.TABLES:
        rows=[alt[t,s] for s in fc.STARTS]
        for k in ("targets","retained","available","exception_targets","exception_n"):
            assert len({r[k] for r in rows})==1
        out.append([tindex(t),str(rows[0]["exception_targets"]),f'{int(rows[0]["exception_n"]):,}',
                    pct(median([int(r["exceptions_ppm"]) for r in rows])),
                    *[pct(z[t,u][k]) for u in ("all","monitor","sealed")
                      for k in ("recovery","gain")]])
    return out


def delay():
    z=index("course",arm="rule")
    stability=index("stability",arm="rule")
    paired=index("paired","table seed",step=32000,panel="all")
    out=[]
    for t,s,tag in combinations():
        key=t,s,"rule",32000
        row=z[key]
        f=z[t,s,"rule",8000]
        x=stability[key]
        assert f["arrival"]=="-1" and f["monitor"]==x["mid"]
        out.append([tag,row["mastery"],f'{int(row["arrival"]):,}',f'{int(row["rise"]):,}',
                    row["monitor"],row["reserved"],pct(paired[t,s]["dual"]),
                    *multi(x,"dips minimum weakest")])
    return out


def courses():
    courses=index("course")
    out=[]
    for t,s,tag in combinations():
        rows=[courses[t,s,a,n] for n in (8000,32000) for a in fc.ARMS]
        out.append([tag,*[r["reserved"] for r in rows]])
    return out


def split_test():
    runs=index("runs",split="variance")
    panels=index("panels",panel="all",destination="practised",split="physical")
    held=index("panels",panel="all",destination="held",split="physical")
    mask=grid.fixed()["physical"]
    out=[]
    for n in fc.MILESTONES:
        for a,name in zip(fc.ARMS,("Cyclic +","Perm. +","Cyclic 0","Perm. 0")):
            ids=[(t,s,a,n) for t,s,_ in combinations()]
            k=[sum(x!=y for x,y in zip(mask,runs[uid]["mask"],strict=True)) for uid in ids]
            p=[int(panels[key]["clean_ppm"]) for key in ids]
            q=[int(held[key]["rule_ppm"]) for key in ids]
            out.append([name,f"{n:,}",str(k.count(0)),str(min(k)),str(max(k)),
                        pct(min(p)),pct(median(p)),pct(max(p)),pct(median(q))])
    return out


def traces():
    data = [[tag,"",""] for _,_,tag in combinations()]
    pos = {(t,s):i for i,(t,s,_) in enumerate(combinations())}
    for r in grid.load("series"):
        if r["arm"]!="rule":
            continue
        entry=data[pos[int(r["table"]),int(r["seed"])]]
        assert len(entry[1])//3==len(entry[2])//2==int(r["step"])//25
        entry[1]+=format(int(r["practice"]),"03x")
        entry[2]+=format(int(r["monitor"]),"02x")
    assert all(len(q[2])==2562 for q in data)
    return data


def specific():
    w=dict(arm="permute",panel="all",step=8000,split="physical")
    estimates=index("specificity", "table seed",**w)
    z=index("panels","table seed",**w,destination="held")
    paired=index("paired","table seed",step=8000,panel="all")
    out=[]
    for t,s,tag in combinations():
        k=t,s
        f=estimates[k]
        assert f["row_size"] == f["column_size"] == z[k]["wrong"]
        assert f["row_self"] == f["column_self"] == z[k]["repeat_ppm"]
        out.append([tag,z[k]["wrong"],*percent(f,"row_self row_null column_null"),
                    pct(paired[k]["random_repeat"]),pct(z[k]["repair_ppm"]),
                    f'{int(z[k]["repaired"]):,}',f'{int(z[k]["spoiled"]):,}'])
    return out


def block(arm):
    src=index("blockdetail","table seed",arm=arm,panel="all",side="v",subset="clean")
    main=index("panels","table seed",arm=arm,panel="all",split="physical",step=32000,
               destination="practised")
    out=[]
    for t,s,tag in combinations():
        r=src[t,s]
        assert r["physical_ppm"]==main[t,s]["clean_ppm"]
        assert int(r["best"])==max(int(r[k+"_ppm"]) for k in ("v1","d1","v2","d2"))
        gap=int(r["both_only_ppm"])-int(r["any_single_only_ppm"])
        cols="physical_ppm v1_ppm d1_ppm v2_ppm d2_ppm gain both_only_ppm any_single_only_ppm"
        out.append([tag,*percent(r,cols),pct(gap)])
    return out


def geomenergy():
    data=index("blockenergy","table seed arm block")
    paired=index("blockpaired","table seed arm",panel="all")
    out=[]
    for a,name in zip(fc.ARMS,("Cyclic +","Perm. +","Cyclic 0","Perm. 0")):
        for block in ("v1","d1","v2","d2"):
            values=[]
            for t,s,_ in combinations():
                rec=data[t,s,a,block]
                e=float(rec["centred"])
                triplet=[float(rec[k])/e for k in ("start","command","residual")]
                assert abs(sum(triplet)-1)<1.e-10
                off=float(rec["off"])
                assert abs(triplet[int(block[0]=="d")]+off-1)<1.e-10
                values.append([e,*[100*v for v in triplet],100*off])
                if block=="d2":
                    avg=sum(float(data[t,s,a,k]["off"]) for k in ("v1","v2","d2"))/3
                    pin=paired[t,s,a.rstrip("0")]["off0" if a.endswith("0") else "off"]
                    assert abs(avg-float(pin))<1.e-12
            e,r,c,j,los=zip(*values,strict=True)
            widths=(median(r),median(c),median(j),min(los),median(los),max(los))
            out.append([name,block.upper(),f"{median(e):.4f}",
                        *[f"{v:.2f}" for v in widths]])
    return out


def donor_ceiling():
    z=index("labeldetail","table seed",arm="permute",subset="anti",step=8000,split="physical")
    out=[]
    for t,s,tag in combinations():
        r=z[t,s]
        assert max(int(r[k]) for k in ("left_ppm","right_ppm"))==int(r["stronger_ppm"])
        cols="correct_ppm answers_ppm left_ppm right_ppm choose_ppm gain_ppm adapt_gain_ppm match_choose_ppm"
        out.append([tag,*percent(r,cols)])
    return out


def collision():
    z=index("labeldetail","table seed",arm="permute",subset="anti",step=8000,split="physical")
    y=index("labeldetail","table seed",arm="permute",subset="all",step=8000,split="physical")
    out=[]
    for t,s,tag in combinations():
        r=z[t,s]
        out.append([tag,*[f'{int(r[k]):,}' for k in "a_twins a_hits b_twins b_hits".split()],
                    *percent(y[t,s],"correct_ppm stronger_ppm gain_ppm")])
    return out


def trans():
    return index("trans_scores","table seed arm step split")


def rate(n, d):
    top = round(Fraction(int(n)*10000, int(d)))
    return f"{top/100:.2f}"


def stable():
    m = trans()
    out = []
    for t,s,tag in combinations():
        y=m[t,s,"permute",8000,"physical"]
        base=m[t,s,"permute0",8000,"physical"]
        rand=m[t,s,"permute",8000,"random"]
        Q=int(y["matchings"])
        assert Q==int(y["discordant"])==int(base["matchings"])==int(rand["matchings"])
        out.append([tag,*multi(y,"p_min p_med p_max r_min r_med r_max"),
                    *[rate(z["p_sum"],300*Q) for z in (y,base,rand)]])
    return out


def stabilitycuts():
    m=trans()
    out=[]
    for t,s,tag in combinations():
        r=m[t,s,"permute",8000,"physical"]
        record=[tag,r["p_always"],r["p_never"]]
        for k in ("clean","except"):
            n=r[k+"_obs"]
            record.extend([r[k+"_kept"],f"{int(n):,}",rate(r[k+"_hits"],n)])
        out.append(record)
    return out


def common():
    m=trans()
    out=[]
    for t,s,tag in combinations():
        y=m[t,s,"permute",32000,"physical"]
        z=m[t,s,"rule",32000,"physical"]
        q=int(z["matchings"])
        assert q == int(y["matchings"])
        out.append([tag,y["p_min"],y["r_max"],f'{int(y["discordant"]):,}',
                    (">99.99" if 0<q-int(y["discordant"])<q/20000 else rate(y["discordant"],q)),z["p_min"],z["r_min"],f'{int(z["both90"]):,}',
                    rate(z["both90"],q)])
    return out


def matchbars():
    m=trans()
    out=[]
    for t,s,tag in combinations():
        result=[]
        for step in (8000,32000):
            for a in ("rule","permute"):
                z=m[t,s,a,step,"physical"]
                both=[]
                for k in "pr":
                    pts=[int(z[k+"_"+x]) for x in ("min","q1","med","q3","max")]
                    assert sorted(pts)==pts
                    both.append(pts)
                result.append(both)
        out.append([tag,result])
    return out


def freeranges():
    # Variables per graph, separated because the graphs are unequal.
    z=index("free_scores", "table seed arm step split")
    w=index("free_cells","table seed arm step split")
    t=index("trans_scores","table seed arm step split")
    out=[]
    for a,s,name in combinations():
        k=(a,s,"permute",8000,"physical")
        f=z[k]
        row=w[k]
        tr=t[k]
        assert f["p_min_lo"] == f["p_min_hi"] == row["p_min"]
        assert f["r_max_lo"] == f["r_max_hi"] == row["r_max"]
        assert int(row["p_all"])<=int(row["p_min"])<=int(tr["p_min"])
        assert int(row["r_any"])>=int(row["r_max"])>=int(tr["r_max"])
        out.append([name,row["p_all"],row["p_min"],tr["p_min"],tr["r_max"],
                    row["r_max"],row["r_any"],f'{int(row["p_calls"]):,}',row["r_calls"]])
    return out


def endpoints(lo,hi):
    assert int(lo)<=int(hi)
    return str(lo) if int(lo)==int(hi) else f"{lo}–{hi}"


def freecontrols():
    z=index("free_scores", "table seed arm step split")
    tests=index("free_tests", "table seed", step=8000)
    out=[]
    for a,s,name in combinations():
        d=z[a,s,"permute",8000,"physical"]
        raw=z[a,s,"permute0",8000,"physical"]
        rnd=z[a,s,"permute",8000,"random"]
        w=tests[a,s]
        record=[name,d["p_min_lo"]]
        for r,kind in ((raw,"decay"),(rnd,"random")):
            lo=int(r["p_max_lo"])
            hi=int(r["p_max_hi"])
            mx=int(d["p_min_lo"])-lo
            mn=int(d["p_min_lo"])-hi
            assert mx==int(w[kind+"_hi"]) and mn==int(w[kind+"_lo"])
            record.extend([endpoints(lo,hi),endpoints(mn,mx),w[kind].capitalize()])
        out.append(record)
    return out


def freecheck():
    out=[]
    z=index("free_scores", "table seed arm step split")
    tests=index("free_tests","table seed",step=32000)
    for a,s,name in combinations():
        p=z[a,s,"permute",32000,"physical"]
        c=z[a,s,"rule",32000,"physical"]
        v=tests[a,s]
        def extreme(d,k):
            return endpoints(d[k+"_lo"],d[k+"_hi"])
        out.append([name,extreme(p,"p_min"),extreme(p,"r_max"),v["joint"].capitalize(),
                    extreme(c,"p_min"),extreme(c,"r_min"),v["both90"].capitalize()])
    return out


def freegaps():
    rows=list(grid.load("free_extrema"))
    assert len(rows)==576
    out=[]
    for arm,display in [("permute","Perm. +"),("permute0","Perm. 0"),("rule","Cyclic +"),("rule0","Cyclic 0")]:
        for split in ("physical","random"):
            cols=[display,split.title()]
            for pan,side in product(("p","r"),("min","max")):
                gaps=[int(r["gap"])for r in rows if (r["arm"],r["split"],r["panel"],r["side"])==(arm,split,pan,side)]
                assert len(gaps)==18 and min(gaps)>=0
                cols.append(f"{gaps.count(0)} / {max(gaps)}")
            out.append(cols)
    return out



def parameter_table():
    # Dimensions in the Small network, doubled where two layers share
    # the same shape. The two layers' weights are distinct.
    rows=[
        ("Input and tied readout",48,32,1),
        ("Drive $W$",96,32,2),
        ("Output $P$",32,32,2),
        ("Mix $M$",128,32,2),
        ("Return $Q$",32,64,2),
        ("Gate vectors $l,g$",32,1,4)]
    data=[]
    total=0
    for name,u,v,n in rows:
        count=u*v*n
        data.append([name, f"{u} × {v}" if v>1 else str(u), str(n), f"{count:,}"])
        total+=count
    assert total==22144
    data.append(["All learned values","","",f"{total:,}"])
    return data


def singles():
    import blockswap_core as b
    shift=str.maketrans("AB","BA")
    shape=grid.fixed()["physical"][::32].upper()
    data=[["Integrated and delay","Two of each",shape,"Two of each",shape.translate(shift)]]
    for name in b.BLOCKS:
        h=b.SHAPES[name].upper()
        base=max("AB",key=h.count)
        label=name[0].upper()+"_{"+name[1]+"}"
        data.append(["Replace $"+label+"$",base,h,base.translate(shift),h.translate(shift)])
    return data


def progress():
    saved=index("free_extrema","table seed arm step split panel side")
    labels={"rule":"Cyclic", "permute":"Permuted"}
    data=[]
    for q in grid.load("free_extra"):
        t,s,h=int(q["table"]),int(q["seed"]),int(q["step"])
        z=saved[t,s,q["arm"],h,"random","p","max"]
        assert z["low"]==q["early_low"] and z["high"]==q["early_high"]
        assert q["low"]==q["high"]==q["w_p"]
        budget=int(q["buckets"])+int(q["relax"])
        assert budget<=int(q["limit"])
        data.append([label(t,s),labels[q["arm"]],f"{h:,}",q["early_low"],
                     q["early_high"],q["low"],q["w_r"],f"{budget:,}"])
    assert len(data)==8
    return data


def prefixgraph():
    z=index("prefix_graph","table")
    assert len(z)==3
    rows=[]
    for j,t in enumerate(fc.TABLES,1):
        w=z[t,]
        k=[int(w[a]) for a in ["edges","allowed","possible","allowed_choices","coextend"]]
        n,c,r,i,b=k
        assert i<=r and b<=i and c<=n
        rows.append([f"T{j}",str(c),str(n-c),f"{r:,}",f"{i:,}",f"{b:,}",f"{i-b:,}"])
    return rows


def prefixcosts():
    z=index("prefix_budget","table seed mode")
    v=index("free_cells","table seed arm step split")
    b=index("trans_scores","table seed arm step split")
    assert len(z)==23
    out=[]
    for t,s,name in combinations():
        k=t,s,"permute",8000,"physical"
        d=z.get((t,s,"budget"))
        edge=z[t,s,"edge"]
        pair=z[t,s,"pair"]
        levels=[int(v[k]["p_min"]),int(edge["w_p"]),int(pair["w_p"]),int(b[k]["p_min"])]
        assert levels==sorted(levels)
        assert edge["high"]==edge["low"]==edge["w_p"]
        assert pair["high"]==pair["low"]==pair["w_p"]
        assert int(pair["unseen_pairs"])==0
        assert (d is not None)==(levels[0]<225)
        if d:
            assert d["high"]==d["low"]==d["prefixes"] and int(d["w_p"])<225
            suffix=multi(d,"prefixes w_p w_r nodes")
        else:
            suffix=["–"]*4
        out.append([name,*map(str,levels),*suffix])
    return out


def supportmap():
    """One exact 35-prefix witness after changing two row choices.

    A/B/C/D = unused source, row only, column only, both.
    E/F/G/H = taught success/error and reserved success/error.
    """
    import freedonor_verify as readout
    import prefixcost_support as support
    from collections import Counter
    h=("820993","72011","permute","8000","physical")
    z=next(r for k,r in readout.grids() if k==h)
    p,r,idx,x,y=readout.inputs(h)
    m=list(idx)
    cols=grid.decode("jqvgjknvdeoiuwos.nkmsdnr",23)
    rows=grid.decode("qlbipfldverasgkd.bwplmtn",23)
    u=[idx[i,j] for i,j in enumerate(cols)]
    v=[idx[i,j] for j,i in enumerate(rows)]
    allow=support.support(23,m)
    assert all((u[i],v[j]) in allow for i,j,_ in p+r)
    a = [[""]*23 for i in range(23)]
    for k,(i,j) in enumerate(m):
        a[i][j]="ABCD"[(k in u)+2*(k in v)]
    for panel,letters in ((p,"EF"),(r,"GH")):
        for i,j,label in panel:
            assert not a[i][j]
            a[i][j]=letters[int(z[u[i]][v[j]]!=label)]
    result=["".join(w) for w in a]
    assert Counter("".join(result))==dict(zip("ABCDEFGH",(80,12,12,11,224,76,6,108)))
    return result


def exhibit(extended=True):
    out=dict(arms=inputs(),params=parameter_table(),legacy=legacy(),geometry=geometry(),
             singles=singles(),primary=main_scores(8000),sensitivity=panelcheck(),
             atend=main_scores(32000),rawcourse=courses(),dynamics=delay(),
             separation=split_test(),specific=specific(),blocksh=block("permute"),
             blockcy=block("rule"),blockgeom=geomenergy(),ceilings=donor_ceiling(),
             twins=collision(),trmain=stable(),trcuts=stabilitycuts(),trlater=common(),
             rulepanels=traces(),matchbars=matchbars())
    if extended:
        out.update(freeranges=freeranges(),freecontrols=freecontrols(),
                   freecheck=freecheck(),freegaps=freegaps(),progress=progress(),
                   prefixgraph=prefixgraph(),prefixcosts=prefixcosts(),supportmap=supportmap())
    return out


def compare(obj, path):
    doc=json.loads(path.read_bytes())
    fields={"rulepanels":"traces","matchbars":"ranges","supportmap":"gridcode"}
    assert set(doc)-set(obj)=={"rectstates","bankmatch"}
    for label,values in obj.items():
        expected=doc[label][fields.get(label,"data")]
        assert expected==values, (label, next(((x,y) for x,y in zip(expected,values)
                                              if x!=y), None))
    print("Checked",len(obj)-len(fields),"tables and",len(fields),"plots")


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",type=Path)
    args=cli.parse_args()
    out=exhibit()
    if args.check:
        compare(out,args.check)
    else:
        print(json.dumps(out,ensure_ascii=False))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    main()
