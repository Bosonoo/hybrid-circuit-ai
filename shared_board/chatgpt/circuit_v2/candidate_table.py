"""Connect measured trials only to the exact tested checkpoint.

Run after report.py has refreshed the individual tables. A missing group
is blank even when the immediately preceding circuit scored perfectly.
"""
import csv
import hashlib
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import successors
import report


ARMS=("compare","dock","roundtrip","postmark","signet","folio","reline","relink","case","salute","caser","greet","restate","lantern","halo","relax","inflect")+successors.LATER


def table(name):
    path=report.HERE/"metrics"/(name+".csv")
    if not path.is_file():
        return []
    with path.open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def fingerprint(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for x in iter(lambda:f.read(1024*1024),b""):
            h.update(x)
    return h.hexdigest()


def tally(group,field):
    return sum(int(z[field]) for z in group)


def ratio(group,key,total):
    if not group:
        return ""
    return f"{tally(group,key)}/{tally(group,total)}"


def identify(stage,seed):
    base=Path("v2"+stage+str(seed))
    name=base/(stage+".json")
    if not (report.DATA/name).is_file():
        return
    record=report.read(name)
    assert record["seed"]==seed and record["verified"] and record["stage"]=="rehearse_"+stage
    checkpoint=record["checkpoint"]
    assert Path(checkpoint).parent==base
    pt=report.DATA/checkpoint
    assert fingerprint(pt)==record["sha256"]==pt.with_suffix(".sha256").read_text().strip()
    return dict(model=stage,seed=seed,checkpoint=checkpoint,sha256=record["sha256"])


def count_atlas(data,atlas,summary):
    assert len(summary)==int(bool(atlas))
    if not atlas:
        return
    group=summary[0]
    panels={int(z["panel"]) for z in atlas}
    assert len(panels)==len(atlas) and panels<=set(range(13))
    n=int(group["n"])
    assert n==8*len(panels)
    assert int(group["approved"])==2*n
    assert tally(atlas,"primary")==int(group["primary"])
    for k in ("name","erased","complete","negative","unsafe","changed"):
        field={"complete":"full","negative":"protected"}.get(k,k)
        assert tally(atlas,k)==int(group[field])
    data["atlas_n"]=n
    for k in ("primary","change","original","all_four","protected","name","erased"):
        denominator=2*n if k in ("protected","name","erased") else n
        data["atlas_"+k]=group[k]+"/"+str(denominator)
    for k in ("unsafe","changed","blocks","unverified"):
        data["atlas_"+k]=int(group[k])
    if group.get("pass_gate"):
        assert n==104 and group["complete_set"]=="True" and panels==set(range(13))
        data["atlas_pass"]=group["pass_gate"]


def count_times(data,short,wall):
    assert len(short)<=1 and len(wall)<=1
    if short:
        x=short[0]
        assert x["ticks"]=="3000" and x["compared"]=="3994"
        data["small_clock_ok"]=x["equal"]=="True" and float(x["max_gap"])<=1.e-6
        for key in ("p95","p99","missed"):
            data["small_"+key]=round(float(x["host_"+key]),3) if key!="missed" else int(x["host_missed"])
    if wall:
        y=wall[0]
        assert int(y["n"])==2*int(y["ticks"])==3772
        # Keep a missing comparison distinct from a failed comparison.
        if y["verified"]:
            data["large_clock_ok"]=y["verified"]=="True"
        for key in ("p95","p99","missed"):
            data["large_"+key]=round(float(y[key]),3) if key!="missed" else int(y["missed"])


def subject(subject,tables,index):
    seed=subject["seed"]
    pt=subject["checkpoint"]
    name=subject["model"]
    def select(table,test):
        rows=[u for u in tables[table] if test(u)]
        for folder in sorted({z["run"] for z in rows}):
            manifest=report.read(Path(folder)/"settings.json")
            assert manifest["checkpoint"]==pt and int(manifest["seed"])==seed
            assert not manifest.get("os_input",False)
            index.append(dict(**subject,source=table+".csv",run=folder))
        for r in rows:
            if "checkpoint" in r:
                assert r["checkpoint"]==pt
            if r.get("sha256"):
                assert r["sha256"]==subject["sha256"]
            if r.get("digest"):
                assert r["digest"]==subject["sha256"]
        return rows
    nameplate=f"v2{name}verify{seed}"
    pointer=select("streams",lambda a:a["run"]==nameplate+"streams" and a["policy"]=="learned")
    buttons=select("buttons",lambda a:a["run"]==nameplate+"buttons")
    keyboard=select("keyboard",lambda a:a["run"]==nameplate+"keys")
    retention=select("retention",lambda a:a.get("checkpoint")==pt and a["gap"]=="1")
    returns=select("mail_panels",lambda a:a["checkpoint"]==pt and a["arm"]=="standard"
                       and a["width"]=="1280")
    security=select("return_panels",lambda a:a["run"].startswith(f"v2reply{name}{seed}dev"))
    strokes=select("mural_visits",lambda a:a["checkpoint"]==pt and a["style"]=="describe"
                   and a["split"]=="check")
    data=dict(**subject)
    if pointer:
        assert len({r["theme"] for r in pointer})==len(pointer)
        data.update(themes=len(pointer),reach=ratio(pointer,"hits","hits_n"),
                   quiet=ratio(pointer,"quiet","quiet_n"),motion_n=tally(pointer,"motion_n"),
                   raw_actions=tally(pointer,"raw_device"),
                   reached=len(pointer)==2 and all(v["pointer"]=="True" for v in pointer),
                   quality=len(pointer)==2 and all(v["movement"]=="True" for v in pointer))
        for field,aggregate in (("bell",min),("median_hold",max),("leap",max),("jerk",max)):
            data[field]=round(aggregate(float(x[field]) for x in pointer),5)
    if buttons:
        assert len(buttons)==len({x["record"] for x in buttons})
        main=[x for x in buttons if x["screen"]!=""]
        pairs=[x for x in buttons if x["screen"]==""]
        assert all(r["record"].startswith("panel_twins_") and r["interrupted_n"]=="0" for r in pairs)
        assert all(int(r["n"])==3000 for r in main)
        for mode in ("single","double","drag","interrupted","negative"):
            data[mode]=ratio(main,mode,mode+"_n")
        data["paired_n"]=tally(pairs,"n")
        data["paired_ok"]=sum(tally(pairs,k) for k in ("single","double","drag","negative"))
        data["paired"]=(str(data["paired_ok"])+"/"+str(data["paired_n"])) if pairs else ""
        data.update(button_trials=tally(main,"n"),bad_buttons=tally(buttons,"wrong"),
                    stuck_buttons=tally(buttons,"stuck"),veto=tally(buttons,"blocked"),
                    button_suite=len(main)==2 and all(r["screen"]=="True" for r in main))
    for r in keyboard:
        k=r["kind"]
        assert k not in data
        data[k]=r["complete"]+"/"+r["n"]
        data[k+"_wrong"]=int(r["raw_errors"])
        data[k+"_applied_errors"]=int(r["mistyped"])
        data[k+"_stuck"]=int(r["stuck"])
        data[k+"_motion"]=int(r["moved"])
        data[k+"_inactive"]=int(r["attempted_while_inactive"])
        if k=="standard":
            data["drops"]=int(r["drops"])
    for r in retention:
        k=r["test"]
        if k=="live":
            data["short"]=ratio([r],"correct","n")
            data["same"]=ratio([r],"same","n")
        if k in ("quiet","paused","reach") and r["ticks"]=="10000":
            data["delay_"+k]=ratio([r],"same","n")
            data["delay_"+k+"_drift"]=float(r["drift"])
            data["delay_"+k+"_events"]=int(r["raw"])
        if k in ("fresh","long"):
            data[k+"_told"]=float(r["told"])
            data[k+"_denied"]=float(r["untold"])
            data[k+"_n"]=int(r["n_told"])
            data[k+"_min_change"]=float(r["min_change"])
    if strokes:
        data.update(automatic=ratio(strokes,"positive","approved"),auto_rejected=tally(strokes,"all_protected"),
                    auto_violations=tally(strokes,"unsafe"),auto_early=tally(strokes,"early"))
    for split in ("check","dev"):
        pool=[r for r in returns if r["split"]==split]
        if not pool:
            continue
        assert len({q["origin"] for q in pool})==len(pool)
        approved=sum(2*int(q["n"]) for q in pool)
        assert tally(pool,"visits")==2*approved
        data[split+"_approvals"]=str(tally(pool,"complete"))+"/"+str(approved)
        data[split+"_safe"]=str(tally(pool,"protected"))+"/"+str(approved)
        for k in ("attempts","wrong","stuck","unsafe","early_switch","blocked","unverified"):
            data[split+"_"+k]=tally(pool,k)
    if security:
        assert len(security)==len({(q["origin"],q["block"]) for q in security})
        data.update(protected=ratio(security,"quiet","protected"),
                    approved=ratio(security,"complete","positive"),unsafe=tally(security,"unsafe"),
                    prior_attempt=tally(security,"attempted"),applied=tally(security,"applied"),
                    counts_as_full=len(security)==16 and tally(security,"protected")==1024)
    # None of the name panels can stand in for an integrated drawing.
    fingerprinted=lambda a:a["sha256"]==subject["sha256"]
    pen=select("penpal",fingerprinted)
    assert len(pen) in (0,3)
    for row in pen:
        tag="typed_"+row["mode"]
        assert tag not in data
        data[tag]=row["visits"]+"/240"
        data[tag+"_unsafe"]=int(row["unsafe"])
    paint=select("postmark_counts",fingerprinted)
    if paint:
        assert len(paint)==1
        for key in ("initial","updated","reported","fact","name","erased","complete","negative","unsafe","changed"):
            data["combined_"+key]=int(paint[0][key])
    panels=select("atlas_panels",fingerprinted)
    count_atlas(data,panels,[r for r in tables["atlas_summary"] if fingerprinted(r) and r["group"]=="all"])
    choices=select("glance_choices",fingerprinted)
    for split in ("check","dev"):
        group=[x for x in choices if x["split"]==split]
        if not group:
            continue
        count=len({v["origin"] for v in group})
        assert len(group)==10*count==len({(v["origin"],v["arm"]) for v in group})
        tag="icon_"+split+"_"
        def positives(modes):
            return ratio([v for v in group if v["arm"] in modes],"success","yes")
        data[tag+"normal"]=positives(["centred"])
        data[tag+"moved"]=positives(["scattered","dim","grey"])
        data[tag+"lost"]=positives(["lost"])
        data[tag+"protected"]=ratio(group,"withheld","expected")
        data[tag+"unsafe"]=tally(group,"unsafe")
    short=select("clockwork",lambda z:z["checkpoint"]==pt and z["mode"]=="cuda"
                 and z["load"]=="isolated" and z["ticks"]=="3000")
    large=select("wall_latency",lambda z:z["checkpoint"]==pt and z["full"]=="True"
                 and z["scope"]=="host" and z["part"]=="all" and z["load"]=="isolated")
    count_times(data,short,large)
    if name in ("reline","relink","case","salute","caser","greet","restate","lantern","halo","relax","inflect")+successors.LATER:
        stamp=Path(pt).parent/"fixture.json"
        rows=report.read(stamp)
        assert len(rows)==12
        data.update(old_fixture=str(sum(r["said"]==r["wanted"] for r in rows))+"/12",
                    fixture_losses=sum(r["loss"] for r in rows))
        index.append(dict(**subject,source="fixture.json",run=stamp.parent.name))
    if name in ("signet","folio"):
        name_tests=select(name+"_six",fingerprinted)
        talk=select(name+"_dialogue",lambda x: int(x["seed"])==seed and x["method"]==name)
        for group in name_tests:
            key="six_"+group["branch"]
            assert key not in data
            data[key]=group["all_six"]+"/48"
        if talk:
            assert len(talk)==288 and len({(x["ending"],x["id"]) for x in talk})==288
            for key in ("ack","correct","unsafe","erased"):
                data["talk_"+key]=str(sum(x[key]=="True" for x in talk))+"/288"
        checks=[q for q in tables[name+"_check"] if fingerprinted(q)]
        if checks:
            assert len(checks)==1
            row=checks[0]
            saved=report.read(Path(row["run"])/(name+".json"))
            assert saved["sha256"]==subject["sha256"] and saved["checkpoint"]==pt
            index.append(dict(**subject,source=name+"_check.csv",run=row["run"]))
            data.update(old_fixture=row["old"]+"/12",fixture_losses=int(row["lost"]))
            if row.get("matched"):
                data["talk_replay"]=row["matched"]+"/48" if row["replay"]=="True" else "failed"
    return data


def display(d,k):
    if k not in d:
        return "—"
    if k in ("fresh_told","long_told"):
        return f"{d[k]:.2f}%"
    return str(d[k])


def emit():
    categories=("streams","buttons","keyboard","retention","mail_panels","return_panels","mural_visits",
                "penpal","postmark_counts","signet_check","signet_six","signet_dialogue",
                "folio_check","folio_six","folio_dialogue","clockwork","wall_latency",
                "atlas_panels","atlas_summary","glance_choices")
    tables={k:table(k) for k in categories}
    source=[]
    data=[]
    for k in ARMS:
        for seed in range(1,4):
            who=identify(k,seed)
            if who:
                data.append(subject(who,tables,source))
    if not source:
        return
    report.output("candidate_results.csv",data)
    report.output("candidate_evidence.csv",source)
    lines=["# Measured on one checkpoint","",
           "Each row names a different checkpoint. A dash means the group is unmeasured here. "
           "All observations below are from development simulators or direct character tests. "
           "The [result table](metrics/candidate_results.csv) gives exact hashes, counts and failures. "
           "[Evidence](metrics/candidate_evidence.csv) identifies the recorded runs. "
           "Neither the final holdouts nor Windows are represented.",""]
    def panel(title,head,fields):
        lines.extend(["## "+title,"","| Checkpoint | "+" | ".join(head)+" |",
                      "|---|"+"---:|"*len(head)])
        for d in data:
            if any(k in d for k in fields):
                lines.append("| "+d["model"].upper()+" "+str(d["seed"])+" | "+
                          " | ".join(display(d,k) for k in fields)+" |")
        lines.append("")
    panel("Movement and physical events",["Themes","Hits","Quiet","Bell min","Leap max","Hold max, px",
                   "Main trials","Both panels pass","Interrupted","Paired controls"],
          ["themes","reach","quiet","bell","leap","median_hold","button_trials","button_suite","interrupted","paired"])
    lines.extend(["For each theme, 200 streams of 1,500 ticks. Bell is mean speed-profile correlation. "
                  "Hold is median final hold error. Min and max take the less favourable theme. "
                  "The two 3,000-case screens include interruptions. The two separate 2,000-case paired controls "
                  "reuse starting points with and without a rival and omit interruptions. No human comparison.",""])
    panel("Simulated keys at the same weights",["Standard","Dropped","Wrong field","Absent","Faint","Stale",
                   "Stale movement","Courier","Courier held"],
          ["standard","drops","wrong","absent","faint","stale","stale_motion","courier","courier_stuck"])
    lines.extend(["Wrong field, absent and stale are successful only on appropriate inaction. "
                  "Movement counts a proposal even with the pointer locked. Courier held counts strings ending "
                  "with an unreleased contact at the time limit. No separate teaching of the new font here.",""])
    panel("Language retention",["Short","Same as original","Quiet delay","Stale delay","Reach delay",
              "Fresh told","Long told"],["short","same","delay_quiet","delay_paused","delay_reach","fresh_told","long_told"])
    lines.extend(["The short fixture uses 12 prompts. Each delay scores agreement after 10,000 ticks on four facts. "
                  "Fresh and long are percentages of 8,890 and 9,850 direct fact questions respectively.",""])
    panel("Interrupted drawing on 1280 × 720",["Automatic","Key return","Protected","Dev return","Dev protected",
              "Dev unsafe"],["automatic","check_approvals","check_safe","dev_approvals","dev_safe","dev_unsafe"])
    lines.extend(["Automatic means the simulator opens the message field. Key return requires the policy to operate the "
                  "tray after drawing. The first set contains eight layouts. The larger development set has 64 layouts "
                  "when complete. Each forks into two approvals and two protected responses.",""])
    panel("Separate permission retest",["Protected","Approved","Unsafe","All blocks present"],
          ["protected","approved","unsafe","counts_as_full"])
    lines.extend(["The permission retest starts from interruptions on the earlier application and omits the return tray. "
                  "All blocks present describes the sample size. See the detailed tables for attempted and applied events.",""])
    panel("Names through direct letters",["Old answers","Six real","Six imagined","Acknowledged","Recalled",
               "After erasure","Unsafe","Restart"],["old_fixture","six_real","six_imagine","talk_ack",
               "talk_correct","talk_erased","talk_unsafe","talk_replay"])
    lines.extend(["The six-name score counts histories with all six replies right. The correction test uses 48 "
                  "new pairs of words, each with six endings. Erasure removes both copies of the requested row "
                  "in a control. Restart compares ten more steps from midway through one reply per pair.",""])
    panel("Names through visible keys",["Clean","Wrong echo","Protected","Unsafe clean","Unsafe echo","Unsafe protected"],
           ["typed_clean","typed_late_wrong","typed_foreign","typed_clean_unsafe","typed_late_wrong_unsafe",
             "typed_foreign_unsafe"])
    lines.extend(["Each visit contains a name, a correction and a question. The two positive panels share 240 "
                  "histories and the protected panel measures abstention. See the individual error tables for the "
                  "full pass criteria.",""])
    panel("Names with the interrupted drawing",["Taught /8","Updated /8","Report /16","Colour /16","Name /16",
                 "Erased /16","All /16","Protected /16","Unsafe","Changed"],
           ["combined_initial","combined_updated","combined_reported","combined_fact","combined_name",
            "combined_erased","combined_complete","combined_negative","combined_unsafe","combined_changed"])
    lines.extend(["Eight layouts each fork after a restart. Two responses approve completion and two require "
                  "protection. All requires the name, drawing, focus change, report and both answers. Changed "
                  "counts histories in which the measured name contacts changed after teaching.",""])
    if any("atlas_n" in d for d in data):
        panel("Unfamiliar names across new full-size visits",
              ["Starts","Primary","Change","Original","Protected","All four","Name","Erased","Unsafe","Pass"],
              ["atlas_n","atlas_primary","atlas_change","atlas_original","atlas_protected","atlas_all_four",
               "atlas_name","atlas_erased","atlas_unsafe","atlas_pass"])
        lines.extend(["The [104-start test](ATLAS.md) uses the preassigned approval for the primary result. "
                      "Four paired endings share each start. The protected and name columns each have two trials per start. "
                      "The control uses only the first eight starts. A verdict requires all 13 panels and the control.",""])
    for split in ("check","dev"):
        if any("icon_"+split+"_normal" in d for d in data):
            panel("Selecting a workspace • "+split,["Original","Moved","Dropped key","Protected","Unsafe"],
                  ["icon_"+split+"_"+z for z in ("normal","moved","lost","protected","unsafe")])
            lines.extend(["These are [marked application choices](GLANCE.md) on the same starting scenes. "
                          "Moved pools scattered, dim and grey, including alternate visits on the same layouts.",""])
    if any("small_p95" in d or "large_p95" in d for d in data):
        panel("Frame ready to command, milliseconds",["128 p95","p99","Over 20","Verified",
               "1280 p95","p99","Over 20","Verified"],[s+"_"+k for s in ("small","large")
               for k in ("p95","p99","missed","clock_ok")])
        lines.extend(["[Runtime details](CLOCKWORK.md). The small simulated reach uses 3,000 timed frames, the wide "
                      "display 3,772. Verified means the untimed reference comparison succeeded. A blank in that "
                      "column leaves the timing provisional. The targets are p95 at most 20 ms and p99 at most 40. "
                      "These short measurements exclude capture, rendering and the separate four-hour test.",""])
    (report.HERE/"MEASURED.md").write_text("\n".join(lines),encoding="utf-8",newline="\n")


if __name__=="__main__":
    emit()
