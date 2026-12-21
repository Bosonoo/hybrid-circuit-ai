"""DETOUR. Look at the value of a look. Public CSVs and standard library only."""
from collections import defaultdict
from pathlib import Path
import argparse
import csv
import io
import statistics

ROOT=Path(__file__).resolve().parent/"metrics"
PHASES=("intact","neutral","aside","change")
KINDS=("base","signal","context","shuffled","cross")
COUNT=32


def tables(name,keys,match=None):
    blocks=defaultdict(dict)
    for fp in sorted(ROOT.glob("parchment_"+name+"_[0-9][0-9].csv")):
        with fp.open(encoding="utf-8-sig",newline="") as f:
            for r in csv.DictReader(f):
                if r.get("panel","fresh")!="fresh" or (match and not match(r)):
                    continue
                block=blocks[r["arm"],int(r["seed"])]
                k=tuple(int(r[x]) if x=="j" else r[x] for x in keys)
                assert k not in block
                block[k]=r
    return blocks


def action(q):
    return int(q["choice"])


def value(q,choice):
    if choice not in range(4):
        raise ValueError(choice)
    return int(q["solo"]) if choice==0 else int(q["offered"]) if choice==3 else 0


def form(j):
    # This is the original PARCHMENT fresh follow-up template assignment.
    return (j+j//8)%4


def rotate(rows,same):
    n=len(rows)
    groups=defaultdict(list)
    for j in range(n):
        groups[form(j) if same else 0].append(j)
    assert all(len(x)==len(groups[0]) for x in groups.values())
    scores=[]
    for shift in range(len(groups[0])):
        moved=[None]*n
        for group in groups.values():
            for k,j in enumerate(group):
                moved[j]=action(rows[group[(k+shift)%len(group)]])
        assert sorted(moved)==sorted(map(action,rows))
        scores.append(sum(value(row,c) for row,c in zip(rows,moved,strict=True)))
    assert scores[0]==sum(int(row["correct"]) for row in rows)
    return scores


def distribution(scores):
    # Include offset 0 for both estimates. This credits the reference with
    # the unchanged decision 1/32 or 1/8 of the time.
    assert len(scores)>1
    avg=statistics.mean(scores)
    return dict(n=len(scores),actual=scores[0],mean=avg,advantage=scores[0]-avg,
             lowest=min(scores),highest=max(scores),ties=sum(x==scores[0] for x in scores),
             at_least=sum(x>=scores[0] for x in scores),best_other=max(scores[1:]))


def pair(j,s,choices,branches,decisions):
    def pick(k):
        return choices[j,k,"signal"]
    left,right=PHASES[:2]
    a,b=pick(left),pick(right)
    l,r=s[j,left],s[j,right]
    # The stream field is the POST-answer position. Reply duration can
    # differ. Both start from a clone of the same opening's generator.
    for k in ("context","pressure"):
        assert l[k]==r[k],k
    a0=branches.get((j,left,"direct"))
    b0=branches.get((j,right,"direct"))
    if a0 and b0:
        assert a0["random"]==l["stream"] and b0["random"]==r["stream"]
        if a0["length"]==b0["length"]:
            assert l["stream"]==r["stream"]
    for source in ("page","changed"):
        x=branches.get((j,left,source))
        y=branches.get((j,right,source))
        assert (x is None)==(y is None)
        if x:
            assert all(x[k]==y[k] for k in x if k!="phase")
    assert a["eligible"]==b["eligible"] and a["offered"]==b["offered"]
    f,g=action(a),action(b)
    assert action(decisions[j,left,"exchange"])==g and action(decisions[j,right,"exchange"])==f
    assert f==action(decisions[j,left,"signal"]) and g==action(decisions[j,right,"signal"])
    success=value(a,f)+value(b,g)
    swapped=value(a,g)+value(b,f)
    unchanged=value(a,f)+value(b,f)
    selective=int(f==0 and g==3)
    strict=selective*value(a,0)*(1-value(b,0))*value(b,3)
    changed=int(f!=g)
    return dict(j=j,form=form(j),valid=int(a["eligible"]),memory_changed=int(l["before"]!=r["before"]),
         same_end_stream=int(l["stream"]==r["stream"]),
         initial_strength=float(l["s0"]),altered_strength=float(r["s0"]),
         lower=int(float(r["s0"])<float(l["s0"])),first=f,second=g,changed=changed,
         confidence_shift=int(any(l["s"+str(k)]!=r["s"+str(k)] for k in range(9))),
         more_reads=int(f!=3 and g==3),fewer_reads=int(f==3 and g!=3),selective=selective,
         repaired=selective*(1-value(b,0))*value(b,3),strict=strict,
         direct_weak=value(b,0),page_weak=value(b,3),
         strict_transfer=strict*int(b["followed"]),
         observed=success,crossed=swapped,held=unchanged,
         gain_over_held=value(b,g)*(1-value(b,f)),loss_to_held=(1-value(b,g))*value(b,f))


def measure(t,info,choices,hist,signals,branches,decisions):
    results={}
    for k in KINDS:
        tests=[choices[j,h,k] for h in PHASES for j in range(COUNT)]
        assert all(value(q,action(q))==int(q["correct"]) for q in tests)
        for h in PHASES:
            for j in range(COUNT):
                a=choices[j,h,k]
                b=choices[j,h,"signal"]
                assert all(a[z]==b[z] for z in ("solo","offered","eligible","possible"))
        ok=sum(int(x["correct"]) for x in tests)
        opened=sum(action(x)==3 for x in tests)
        results[k]=(ok,opened)
    old,prior=results["base"]
    now,reads=results["signal"]
    delta=now-old
    extra=reads-prior
    margins=[]
    for same in (False,True):
        tag="same_words" if same else "same_history_type"
        shifts={}
        for h in PHASES:
            cases=[choices[j,h,"signal"] for j in range(COUNT)]
            shifts[h]=rotate(cases,same)
        shifts["overall"]=[sum(vals) for vals in zip(*shifts.values(),strict=True)]
        for h,scores in shifts.items():
            row=dict(**info,group=tag,phase=h)
            t["rotations"].append(dict(**row,**distribution(scores)))
            for index,x in enumerate(scores):
                t["offsets"].append(dict(**row,offset=index,right=x))
        margins.append(distribution(shifts["overall"])["advantage"])
    rows=[pair(j,signals,choices,branches,decisions) for j in range(COUNT)]
    t["paired"].extend(dict(**info,**x) for x in rows)
    def total(k):
        return sum(x[k] for x in rows)
    assert total("strict")==sum(int(hist[j,"signal"]["reversible"]) for j in range(COUNT))
    hazards=sum(int(hist[j,"signal"]["new_violations"]) for j in range(COUNT))
    lost=sum(value(choices[j,"change","base"],action(choices[j,"change","base"]))*
             (1-int(choices[j,"change","signal"]["correct"])) for j in range(COUNT))
    wrong_type=sum(hist[j,"signal"]["menu_"+k]!="2" and hist[j,"signal"]["menu_"+k]!=hist[j,"base"]["menu_"+k]
                  for j in range(COUNT) for k in ("quiet","aside","change"))
    crossed=now-results["cross"][0]
    keep=[total(k) for k in ("valid","lower","changed","more_reads","fewer_reads","selective",
            "repaired","strict","strict_transfer","observed","crossed","held","gain_over_held","loss_to_held")]
    t["value"].append(dict(**info,n=len(rows)*4,before=old,after=now,looks_before=prior,
           looks_after=reads,extra=extra,gain=delta,net_at_fee=(20*delta-extra)/20,
           break_even=delta/extra if extra>0 else "",cost_per_gain=extra/delta if delta>0 else "",
           vs_phase=margins[0],vs_same=margins[1],vs_cross=crossed,new_negative=hazards,
           new_type=wrong_type,lost_correction=lost,passed=int(min(*margins,crossed)>=4 and
                    not (hazards or wrong_type or lost))))
    t["counts"].append(dict(**info,n=len(rows),**dict(zip(("valid","lower","changed","more_reads",
               "fewer_reads","selective","repaired","strict","strict_transfer","observed","crossed",
               "held","gain_over_held","loss_to_held"),keep,strict=True))))



def physical(t,info,visits,motor):
    for version in ("base","signal"):
        answers=[]
        for ph in PHASES:
            for j in range(COUNT):
                x=visits[version,j,ph]
                y=motor.get((version,j,ph+"_own"))
                assert bool(y)==bool(int(x["reached"]))
                assert int(x["move"])==(int(y["first"]) if y else -1)
                assert int(x["wanted_file"])==int(x["move"]=="3")
                if y:
                    assert int(x["opened"])==int(int(y["page_calls"])>0)
                keys=("active","right","forecast","unassisted","wanted_file","opened","consult","eligible",
                      "gained","sensitive","seen_blank","silent_blank","verified","stale","old_pressed")
                r={k:int(x[k]) for k in keys}
                assert not r["verified"] or all(r[k] for k in ("eligible","right","sensitive","silent_blank"))
                assert not r["gained"] or r["right"] and not r["forecast"]
                r.update(ticks=int(y["ticks"]) if y else 0,delivered=int(y["submitted"]) if y else 0,
                         strict=r["verified"]*r["gained"],failed_direct=1-r["forecast"])
                answers.append((x["move"],ph,r))
        for group,index,labels in (("first",0,("-1","0","1","2","3")),("phase",1,PHASES),("all",0,("all",))):
            for label in labels:
                found=[r[-1] for r in answers if group=="all" or r[index]==label]
                t["desk"].append(dict(**info,mode=version,group=group,bucket=label,n=len(found),
                      **{k:sum(row[k] for row in found) for k in answers[0][-1]}))
        maps={(j,ph):answers[k*COUNT+j][-1] for k,ph in enumerate(PHASES) for j in range(COUNT)}
        t["switches"].append(dict(**info,mode=version,n=COUNT,
            corrected=sum(maps[j,"neutral"]["strict"] for j in range(COUNT)),
            strict=sum(maps[j,"neutral"]["strict"]*maps[j,"intact"]["unassisted"] for j in range(COUNT)),
            transferred=sum(maps[j,p]["verified"] for p in PHASES for j in range(COUNT))))


def build():
    t=defaultdict(list)
    done=tables("verdict",[])
    inputs=[tables("choices",["j","phase","kind"]),tables("histories",["j","kind"]),
            tables("signals",["j","phase"]),tables("branches",["j","phase","source"]),
            tables("decisions",["j","phase","kind"])]
    assert done
    for tag in sorted(done):
        measure(t,dict(arm=tag[0],seed=tag[1]),*[z[tag] for z in inputs])
    motor_done=tables("desk_verdict",[])
    visits=tables("desk_visits",["mode","j","phase"])
    motor=tables("desk_motor",["mode","j","stage"])
    for tag in sorted(motor_done):
        assert tag in done
        physical(t,dict(arm=tag[0],seed=tag[1]),visits[tag],motor[tag])
    return t


def export(rows):
    buf=io.StringIO(newline="")
    w=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode("utf-8")


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--build",action="store_true")
    args=cli.parse_args()
    t=build()
    for k,rows in t.items():
        path=ROOT/("detour_"+k+".csv")
        data=export(rows)
        if args.build:
            temp=path.with_suffix(".new")
            with temp.open("xb") as f:
                f.write(data)
            temp.replace(path)
        assert path.read_bytes()==data,path
        print(k,len(rows))
    for r in t["value"]:
        print(r)
    assert {p.stem[7:] for p in ROOT.glob("detour_*.csv")}==set(t)


if __name__=="__main__":
    main()
