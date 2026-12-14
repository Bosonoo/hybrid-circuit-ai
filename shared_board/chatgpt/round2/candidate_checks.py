"""B1 component checks. A gate is evaluated within each seed before aggregation."""
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from candidate_path import ROOT,public
from candidate_extra import OFFICIAL,FRESH
from joint_report import pct
from eye_report import verdict,BLOBS,SHAPES
from integrated_report import joint,combined
from refer_report import short,long,paired
import alias_report as h
import project_report as w
import social_report as q
import topic_report as th
import spatial_report as o
import compose_report as z
import route_report as y
import contact_report as j
from varied_report import xgrade


def numbers(values):
    return " ".join("n/a" if v is None else f"{v:.3f}" if type(v)==float else str(v) for v in values)


def flags(checks):
    return " ".join(f"{key}={'P' if v else 'F'}" for key,v in checks.items())


def speech(name,take,novel,log):
    speech = take("language")["speech"]
    past = public("L1",name)["talk"]
    assert past==public("L1R",name)["talk"]
    u = speech["chat"]
    assert u["chars"]==past["chars"] and u["paired_n"]==234
    memory,second = take("memory"),take("memory",True)
    assert memory["short"]==second["short"] and memory["old_both"]==second["old_both"]
    assert memory["exact_follow"]==second["exact_follow"]
    v = memory["short"]
    assert all(x["n"]==512 and abs(pct(x,"hits")-x["score"])<1.e-6 for x in v.values())
    log.append(name+" short /512 each, hits at gaps 0 1 2 6 12, invented values at 0 1 2, corrected kept unknown erase")
    log.append(numbers([v[k]["hits"] for k in ("held0","held1","held2","held6","held12","made0","made1","made2",
                                               "newest","kept","unknown","erase")]))
    log.append("   Exact % in same order. Last two are stale % on corrected and invented % on unknown")
    log.append(numbers([v[k]["exact"] for k in ("held0","held1","held2","held6","held12","made0","made1","made2",
                                               "newest","kept","unknown","erase")]+[v["newest"]["prior"],v["unknown"]["invented"]]))
    losses = [u[k]-past[k] for k in ("M2_paired","T1")]
    a = short(v) and min(losses)>=-3.
    log.append("   L1 A "+("PASS" if short(v) else "FAIL")+f"    paired M2 and T1 changes {losses[0]:+.2f} {losses[1]:+.2f}")
    log.append("   30 messages. Whole, exact /128, known newest stale kept declined and exact %")
    for label,panel in zip(("original","old ask","old both","F1","F1R","B1f 000","B1f 111"),
                           (speech["familiar"],speech["blind"],memory["old_both"],memory["fresh"],
                            second["fresh"],novel["000"],novel["111"])):
        assert panel["n"]==128 and 0<=panel["exact8"]<=panel["all8"]<=128
        log.append(f"   {label:9} "+numbers([panel[k] for k in
                    ("all8","exact8","known","newest","stale","kept","unknown","exact")])+
                   (" PASS" if long(panel) else " FAIL"))
    b = long(speech["familiar"]) and long(novel["111"])
    correct = memory["exact_follow"]
    log.append("   M2 control paired T1 control T1-new exact T1/234 exact new/207 BPC old BPC now, characters")
    log.append("   "+numbers([u[k] for k in ("M2","M2_ctrl","M2_paired","T1","T1_ctrl","T1_new")]+
                              [correct[k]["same"] for k in ("new pairing","new subject")]+
                              [past["bpc"],u["bpc"],u["chars"]]))
    assert correct["new pairing"]["n"]==234 and correct["new subject"]["n"]==207
    log.append("   "+flags(dict(M2=u["M2"]>=50,T1=u["T1"]>=50,
                                 triple=all(u[k]>=3.*u[k+"_ctrl"] for k in ("M2","T1")),
                                 BPC=(u["bpc"]-past["bpc"])<=.05)))
    follow = {}
    for tag in (False,True):
        f = take("follow",tag)
        assert f["panels"]==public("I1R"+("f" if tag else ""),name,"follow","I1R")["panels"]
        g = {k:paired(f[k]) for k in "PBD"}
        g["V"] = g["P"] and pct(f["V"],"both")>=70 and pct(f["P"],"both")-pct(f["V"],"original")>=50
        log.append("   "+("F1R" if tag else "F1")+" follow-up pairs /224 P B D. V donor and own /448. "+
                   numbers([f[k]["pairs"] for k in "PBD"]+[f["V"]["both"],f["V"]["original"]])+"  "+flags(g))
        follow.update({("F1R." if tag else "F1.")+k:v for k,v in g.items()})
    return dict(S=a,L=b,T=u["T1"]>=50),follow


def hand(name,take,log):
    r = take("retention")
    x = r["earlier"]
    old = public("J1R",name,"world")
    assert all(x[k]==old[k] for k in ("single_checksum","discrete_checksum"))
    u = take("language")["speech"]["chat"]
    earlier = public("L1R",name)["mixed"]
    a = joint(x,u,old,earlier)
    single = x["single"]
    assert all(v["n"]==384 for v in (single,r["strict"],r["blank"],x["chat"]))
    b = min(pct(single,"hit"),pct(r["strict"],"within_one"),
            pct(x["chat"],"quiet"),pct(r["blank"],"quiet"))>=90
    log.append(name+" single /384 hit, stopped, up, quiet blank, blank up, chat still. Median error. Prior hit")
    log.append("   "+numbers([single["hit"],r["strict"]["within_one"],r["strict"]["up"],
                               r["blank"]["quiet"],r["blank"]["up"],x["chat"]["quiet"],single["median"],
                               old["hand"]["single"]["hit"]]))
    log.append("   Named and shuffle, new and shuffle, correction and erase, spot naming. Changes vs L1R M2 T1")
    log.append("   "+numbers([x[k]["held"] for k in ("named","named_shuffle","new","new_shuffle","memory","erase")]+
              [x["colour"]["exact"],u["M2"]-earlier["M2"],u["T1"]-earlier["T1"]]))
    return dict(J=a,P=b)


def scene(name,take,log):
    x = take("layout")
    simple = o.draw(x["S"])
    log.append(name+" ten single marks. Starts, made /64, median coverage and stray at 3px")
    assert set(simple["by_shape"])==set(o.SHAPES)
    passed = o.grade(x,[0.]*9)["S"]
    assert simple["n"]==640 and sum(row["starts"] for row in simple["by_shape"].values())==simple["starts"]
    for key in o.SHAPES:
        v = simple["by_shape"][key]
        assert 0<=v["whole"]<=v["starts"]<=v["n"]==64
        log.append(f"   {key:9} "+numbers([v[k] for k in ("starts","whole","coverage","stray")]))
        passed &= pct(v,"starts")>=90 and pct(v,"whole")>=80 and v["coverage"]>=.90 and v["stray"]<=.10
    m = take("pictures")["new"]
    minimum = min(v["coverage"] for v in m["by_kind"].values())
    assert set(m["by_kind"])==set(public("M1R",name,"pictures")["new"]["by_kind"])
    pictures = pct(m,"whole")>=80 and minimum>=.90
    log.append(f"   Single {simple['whole']}/640, different name {o.draw(x['S'],'substitute')['whole']}/640.")
    log.append(f"   12 strokes {m['whole']}/{m['n']} worst object {minimum:.4f}")
    log.append("   "+numbers([f"{k}={v['coverage']:.3f}" for k,v in sorted(m["by_kind"].items())]))
    return dict(D=passed and pictures),dict(single=passed,picture=pictures)


def visual(name,x,idx,log,twin=None):
    seed,probe = OFFICIAL[idx]
    assert (x["original_seed"],x["probe_seed"])==(seed,probe) and x["blobs"]==BLOBS
    for k in ("official","fresh","blind","live"):
        a = x[k]
        expected = (200,1500,seed) if k=="official" else (48,900,probe)
        assert (a["streams"],a["ticks"],a["seed"])==expected
        assert set(a["by_shape"])==set(SHAPES)
    main = x["official"]
    if not idx:
        assert main["first"]==public("E1R",name)["official"]["first"]
    v = verdict(x,twin)
    passed = all(v[k] for k in ("D0","D1","D2","D3","E"))
    log.append(f"{name} V10 {seed} "+flags(v))
    log.append("   strokes, started %, both %, coverage, accuracy, stray, quiet pen %, quiet motion %, median ms, jerk")
    log.append("   "+numbers([main[k] for k in ("strokes","started_pct","start_and_finish_pct","coverage_median",
                                                "accuracy_median_px","stray_median","quiet_pen_pct",
                                                "quiet_move_pct","ms_median","jerk_median")]))
    log.append("   Coverage "+numbers([f"{k}={a['coverage']:.4f}" for k,a in sorted(main["by_shape"].items())]))
    log.append("   Ring both %, control %, without patch %, without image %   "+
               numbers([main["by_shape"]["ring"]["start_finish_pct"]]+
                       [x[k]["start_and_finish_pct"] for k in ("fresh","blind","live")]))
    return passed


def visit(name,u,second,log):
    assert u["bench"]==(FRESH[1] if second else 41509)
    assert (u["n"],u["messages"],u["ticks"],u["quiet_n"])==(128,14,3104,1024)
    assert u["blobs"]==BLOBS
    assert u["plus_quiet"]<=u["complete"]<=min(u[k] for k in ("summary","exact_name","exact_colour"))
    assert u["complete"]<=min(u["drawing"]["whole"],u["remembered"]["held"],u["named"]["held"])
    log.append(name+(" fresh" if second else " original")+
               " trace %, /128 remembered named summary picture dog colour six six+still. /1024 quiet ink")
    log.append("   "+numbers([u["vision"]["start_and_finish_pct"],u["remembered"]["held"],u["named"]["held"],
                 u["summary"],u["drawing"]["whole"],u["exact_name"],u["exact_colour"],u["complete"],
                 u["plus_quiet"],u["quiet"],u["false_ink"]]))
    return combined(u)


def topic(name,take,r,examples,log):
    assert r["salt"]==216045 and r["paired"]["inputs"]==th.DIGEST
    assert r["old"]["inputs"]==public("TH_Q1",name,folder="TH")["old"]["inputs"]
    old = th.count(r,"old")
    assert abs(pct(old["live"],"topic")-take("language")["speech"]["chat"]["T1"])<1.e-7
    assert old["live"]["exact"]==take("memory")["exact_follow"]["new pairing"]["same"]
    log.append(name+" TH old topic and exact /234. New correct, donor /654, pairs /327, all three /109, exact /654")
    for panel in ("old","paired"):
        ex = examples[panel]
        indices = (0,327,1,328) if panel=="paired" else range(4)
        for row,jj in zip(ex,indices,strict=True):
            for k,item in row["outputs"].items():
                raw = r[panel]["events"][k]
                assert item[1]==bool(int(raw["done"][jj]))
                assert (item[0]==row["reference"] and item[1])==bool(int(raw["exact"][jj]))
    for condition,m in th.count(r,"paired").items():
        early = old[condition] if condition in old else dict(topic="-",exact="-")
        log.append(f"   {condition:20} "+numbers([early["topic"],early["exact"]]+
                   [m[k] for k in ("right","donor","pairs","uniform","exact")]))
    return th.grade(r,None)


def social(name,v,ex,src,log,extra=None):
    log.append(name+" Q1"+("R" if extra else "")+" visits. Greeting joined other remembered bye full /512, sets /128,")
    log.append("   late /512, exact /6144, quiet move ink /6144 in F B and /18432 in L")
    log.extend(q.show(v,name,ex,src))
    grade = q.grade(v)
    if extra:
        x = extra
        grade["X"] = xgrade(x)
        assert x["meta"]==v["meta"] and x["source"]==src
        co = x["score"]
        log.append(name+" X "+numbers([co["speech"][j]["exact"] for j in q.MAIN]+
                   [co["all"]["exact"],co["all"]["sets"],co["late"]["exact"],co["exact"],
                    co["hand"]["quiet"],co["hand"]["move"],co["hand"]["ink"]]))
    a = v["F"]["control"]
    log.append(f"   Transfer donor {a['transfer']['donor']}/512 own {a['transfer']['own']}/512 "+
               f"erased {a['erase']['own']}/512. Everyday {v['C']['exact']}/72")
    return grade


def omit_retention(result):
    # Each prior R was a comparison of specific before and after models.
    # It is never awarded again for the final endpoint.
    return {k:v for k,v in result.items() if k!="R"}


def previous(name,take,log):
    outputs = {}
    f = take("sessions")
    pictures = take("pictures")
    assert f["panels"]==public("I1R",name,"sessions")["panels"]
    outputs["W1"] = omit_retention(w.grade(f,take("language")["speech"],pictures,[0.]*7))
    log.append(name+" W1 conditional pictures. Speech, drawing, both, no premature contact /n, pairs /192")
    for k in ("D","C_yes","C_no","N_yes","N_no","L_yes","L_no","A_yes","A_no","original_yes","original_no"):
        v = f[k]
        assert v["both"]<=min(v["sentence"],v["whole"])<=v["n"]
        pair = str(f[k[0]+"_pairs"]) if k.endswith("_yes") and k[0]!="o" else ""
        log.append(f"   {k:12} "+numbers([v[j] for j in ("sentence","whole","both","no_ink")])+f" /{v['n']}  "+pair)
    a = take("alias")
    outputs["H1"] = omit_retention(h.grade(a,[0.]*7))
    log.append(name+" H1. Each /384, pairs /192, U held means still. Speech held within one both pairs premature motion ink.")
    for k in "DWSNU":
        v = a[k]["full"]
        assert v["n"]==384 and a[k]["inputs"]==public("Q1",name,"alias")[k]["inputs"]
        log.append("   "+k+"  "+numbers([v[j] for j in ("sentence","held","within_one","both","pairs")]+
                   [a[k]["premature_motion"],a[k]["premature_ink"]]))
    s = a["S"]
    log.append("   Both /384 after 1 3 6 9 12 internal steps, donor, prior after donation and erase. "+
               numbers([s[k]["both"] for k in ("t1","t3","t6","t9","full","donor")]+
                       [s["donor"]["original"]["both"],s["erase"]["both"]]))
    layout = take("layout")
    outputs["O1"] = omit_retention(o.grade(layout,[0.]*9))
    log.append(name+" O1 placement. Whole trials, pairs /160 when applicable, coverage, stray and earlier contact")
    for k in o.PANELS[:6]:
        v = o.draw(layout[k])
        assert layout[k]["inputs"]==public("O1",name,"layout")[k]["inputs"]
        log.append(f"   {k:3} {v['whole']}/{v['n']} "+numbers([v["pairs"],v["coverage"],v["stray"],layout[k]["early_ink"]]))
    route = take("route")
    counts = {}
    log.append(name+" Y1 spoken route /384. Speech held precise both pairs quiet contact")
    for k in y.DEPTH:
        v = route[k]
        assert v["inputs"]==public("Y1",name,"route")[k]["inputs"]
        want = np.fromiter(map(int,v["want"]),dtype=np.int64)
        for act in (("full","own","donor","voltage","clear") if k=="L" else ("full",)):
            target = np.roll(want,y.N) if act=="donor" else want
            out = y.summarize(v["donor" if act=="own" else act],target)
            key = k if act=="full" else act
            counts[key] = out
            log.append(f"   {key:9} "+numbers([out[t] for t in ("sentence","held","fine","both","pairs","quiet","contact")]))
    outputs["Y1"] = omit_retention(y.grade(counts,[0.]*13))
    a = take("both")
    # Current performance and held interventions only. The gain over a
    # newly trained, unwired twin is specific to Z1. It has no J2 twin.
    outputs["Z1"] = z.grade(a)
    outputs["Z1"]["A"] = all(outputs["Z1"][k] and pct(a[k]["donor"],"both")>=75 and
                   pct(a[k]["full"],"both")-pct(a[k]["donor"]["original"],"both")>=50 and
                   pct(a[k]["full"],"both")-pct(a[k]["mute"],"both")>=40 for k in "CG")
    log.append(name+" Z1. Speech, held, within 1, both /384, sets /192 (D /96), quiet and ink /384")
    for k in z.DEPTH:
        v = a[k]
        assert v["inputs"]==public("Z1",name,"both")[k]["inputs"]
        for mode in (("full","donor","mute") if k in ("C","G") else ("full",)):
            r = v[mode]
            log.append(f"   {k} {mode:6} "+numbers([r[p] for p in ("sentence","held","within_one","both","groups","quiet","ink")]))
    click = take("contact")
    outputs["J2"] = omit_retention(j.grade(click,[0.]*16))
    log.append(name+" J2. Click, point, both /192. Program control hit. Unwanted clicks, unrelated and absent target")
    for k in j.MAIN:
        v = click[k]["live"]
        log.append(f"   {k} "+numbers([v["click"]["pass_count"],v["point"]["pass_count"],v["pairs"]]))
    log.append("   Tk correct on click and point-only  "+numbers([click["B"]["live"]["control"][k]["right"]
                                                              for k in ("click","point")]))
    for k in ("quiet","blank"):
        v = click[k]["live"]
        log.append("   "+k+f" entirely quiet {v['quiet']}/{v['n']}, moved {v['move']}, pressed {v['down']}")
    return outputs
