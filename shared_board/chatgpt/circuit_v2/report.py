"""Rebuild compact, share-safe measurements from local results.

This is a reader. It never loads network checkpoints or runs a model.
Private trajectories, glyph samples, synthetic state and restarts remain
in the private data root. Only enumerated aggregate fields are copied.
"""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path

DATA=Path(os.environ.get("CIRCUIT_V2_HOME",Path.home()/"Documents/data/hybrid-circuit-v2"))
HERE=Path(__file__).resolve().parent
FILES={}


def read(name,lines=False):
    key=Path(name).as_posix()
    if Path(name).is_absolute() or ".." in Path(name).parts:
        raise ValueError("Measurement references must be relative")
    raw=(DATA/name).read_bytes()
    FILES[key]=hashlib.sha256(raw).hexdigest()
    return [json.loads(line) for line in raw.splitlines()] if lines else json.loads(raw)


def read_parent(name):
    """Read a language parent using the verified replay if the worker changed.

    A name match cannot substitute for byte-identical parameters and a
    training program match. The caller still checks the child's origin.
    """
    path=Path(name)
    if (DATA/path).is_file():
        return read(path)
    if len(path.parts)!=2 or not path.parent.name.startswith("v2workspace") or not path.stem.isalnum():
        raise ValueError("unexpected workspace reference")
    replay=path.parent/"replayed"/path.name
    audit=read(replay.with_name("audit"+path.name))
    recovered=read(replay)
    source,=DATA.glob("v2workspace*/"+path.name)
    original=read(source.relative_to(DATA))
    got,expected=(r["progress"][-1] for r in (recovered,original))
    assert audit["program"] and audit["same"]
    assert recovered["plan"]["hash"]==original["plan"]["hash"]
    assert recovered["plan"]["config"]==original["plan"]["config"]
    assert got["sha256"]==audit["actual"]==audit["origin"]==expected["sha256"]
    assert got["through"]==audit["through"]==expected["through"]
    return original


def subset(row,fields):
    return {key:row[key] for key in fields.split() if key in row}


def output(name,values):
    root=HERE/"metrics"
    root.mkdir(exist_ok=True)
    p=root/name
    if name.endswith(".csv"):
        fields=list(dict.fromkeys(x for row in values for x in row))
        f=io.StringIO()
        w=csv.DictWriter(f,fieldnames=fields,lineterminator="\n")
        w.writeheader()
        w.writerows(values)
        data=f.getvalue()
    else:
        data=json.dumps(values,indent=1,sort_keys=True,allow_nan=False)+"\n"
    if str(Path.home()).lower() in data.lower() or ":\\" in data:
        raise ValueError("Local path leaked into results")
    if not p.exists() or p.read_text(encoding="utf-8")!=data:
        p.write_text(data,encoding="utf-8",newline="\n")


def gate_fields(z):
    out=subset(z,"n median_hold median_final median_arrival motion_n bell leap jerk secondary mean_overshoot mean_braking_moves raw_device applied_buttons pointer movement")
    for k in "hits held located quiet empty twin relocate remove delay ordinary_cold ordinary_later faint_cold faint_later".split():
        if k in z:
            out[k]=z[k]["ok"]
            out[k+"_n"]=z[k]["n"]
    return out


def compact(names):
    rows=[]
    for rel,u in names:
        p=read(rel)
        for tag,summary in p["summary"].items():
            rows.append(dict(seed=p["seed"],update=u,method=tag,run=rel.split("/")[0],
                 dataset="alternate" if p["fresh"] else "development",
                 active_loss=p["active_demonstration"].get(tag),**gate_fields(summary)))
    return rows


def pilots():
    runs=[]
    files=[("v2smokeeval/panel.json",200),("v2n15fresh/panel.json",1000)]
    for seed in (1,2,3):
        dirs=["v2m1s1","v2m1s1b","v2m1s1c"] if seed==1 else [f"v2m1s{seed}r{i}" for i in range(1,5)]
        steps=[]
        for run in dirs:
            if not (DATA/run/"settings.json").exists():
                continue
            settings=read(run+"/settings.json")
            for u in range(250,2001,250):
                f=f"{run}/dev_{u:06}.json"
                if (DATA/f).exists():
                    files.append((f,u))
            end=settings["end"]
            if run in ("v2m1s1","v2m1s1b"):
                end=750 if run=="v2m1s1" else 1500
            if (DATA/run/f"u{end:06}.sha256").exists():
                chunk=read(run+"/steps.jsonl",True)
                assert len(chunk)==end-settings["start"]+1
                steps.extend(chunk)
        if steps:
            assert [z["step"] for z in steps]==list(range(1,len(steps)+1))
            seconds=sum(r["seconds"] for r in steps)
            runs.append(dict(seed=seed,first=1,last=len(steps),ticks=len(steps)*2048,seconds=seconds,
                       ticks_per_second=len(steps)*2048/seconds,complete=len(steps)==2000,
                       max_drive_recompute_delta=max(r["delta"] for r in steps),usd=0))
    output("pilot.csv",runs)
    output("panels.csv",compact(files))


def continuous():
    rows=[]
    for path in sorted(DATA.glob("v2*/digest.json")):
        p=read(path.relative_to(DATA).as_posix())
        if "learned" not in p or not isinstance(p["learned"],list):
            continue
        for kind,scores in p.items():
            for k,z in enumerate(scores):
                rows.append(dict(run=path.parent.name,policy=kind,theme=("day","dark")[k],**gate_fields(z)))
    output("streams.csv",rows)


def vision():
    rows=[]
    for run in ("v2a_run","v2ar0","v2ar97000"):
        for r in read(run+"/probe.json")["rows"]:
            rows.append(dict(run=run,**subset(r,"rule theme kind seed seen error"),
                         hit=r["located"]["ok"],empty=r["quiet"]["ok"],pairs=r["quiet"]["n"]))
    output("vision.csv",rows)
    worlds=[]
    for p in sorted(DATA.glob("v2*/day.json")):
        for k in ("day","dark"):
            if (p.parent/(k+".json")).exists():
                q=read(p.parent.name+"/"+k+".json")
                if "V2_targets" in q:
                    worlds.append(dict(run=p.parent.name,theme=k,
                     **subset(q,"V2_targets V2_hit_within_2s_pct V2s_targets V2s_hit_within_2s_pct V2_directness V2_median_ms V3_quiet_pct V3_stretches stop_err_median_px stop_err_mean_px proposed_moves unavailable_devices seconds")))
    output("y8.csv",worlds)


def retention():
    rows=[]
    base=read("release.json")
    for r in base["fixtures"]:
        rows.append(dict(run="release",seed=r["seed"],test="short",correct=r["exact"],n=12))
    for path in sorted(DATA.glob("v2*/retention.json")):
        r=read(path.relative_to(DATA).as_posix())
        hdr=dict(run=path.parent.name,seed=r["seed"],**subset(r,"arm impedance hold gap checkpoint"))
        if "live" in r:
            live=r["live"]
            rows.append(dict(**hdr,test="live",n=12,**subset(live,"correct same moves ticks raw")))
        if "delay" in r:
            z=r["delay"]
            for i,k in enumerate(("quiet","paused","reach")):
                rows.append(dict(**hdr,test=k,n=4,same=z["agreement"][i],neutral=z["neutral"][i],
                         drift=z["drift"],ticks=z["ticks"],moves=sum(z["moves"][4*i:4*i+4]),
                         raw=sum(z["proposals"][4*i:4*i+4])))
        if "bench" in r:
            for mode,data in r["bench"].items():
                v=data["measured"]
                rows.append(dict(**hdr,test=mode,**subset(v,"n_told told n_untold untold bits"),
                                 new_picture=v["draw"]["outright_new"],min_change=data["minimum"]))
    output("retention.csv",rows)
    pairs=[]
    for path in sorted(DATA.glob("v2*/visits.json")):
        if path.parent.name.startswith("v2turn"):
            continue  # TURNKEY lists are read by turnkey_scores.
        r=read(path.relative_to(DATA).as_posix())
        z=r["summary"]
        if "pairs" not in z:
            continue
        u=dict(run=path.parent.name,**subset(r,"checkpoint seed scene ground"),layouts=z["unique_layouts"],
               hold=z["after"]["hold"],hits=z["after"]["hits"]["ok"])
        for k in ("told","corrected","recall","clean","complete","pairs","swap_ok","unknown"):
            u[k]=z[k]["ok"]
        pairs.append(u)
    output("paired.csv",pairs)


def buttons():
    rows=[]
    for p in sorted(DATA.glob("v2*/*.json")):
        if not (p.name.startswith("panel") or p.name=="audit.json"):
            continue
        q=json.loads(p.read_bytes())
        if "single" not in q.get("summary",{}):
            continue
        read(p.relative_to(DATA).as_posix())
        z=q["summary"]
        u=dict(run=p.parent.name,record=p.name,**subset(q,"epoch full new shuffle arm seed persistent"),
           **subset(z,"n wrong wrong_applied early stuck blocked violations drag_px dwell screen"))
        for k in ("single","double","drag","interrupted","negative"):
            u[k]=z[k]["ok"]
            u[k+"_n"]=z[k]["n"]
        for k,v in z["failures"].items():
            u["fail_"+k]=v
        rows.append(u)
    if rows:
        output("buttons.csv",rows)


def devices():
    rows=[]
    scenes=[]
    contacts=[]
    histories=[]
    card=[]
    for path in sorted(DATA.glob("v2*/*.json")):
        name=path.name
        run=path.parent.name
        if name not in ("textures.json","absence.json","integer.json","motion.json","pairs.json") and not (
                name.startswith("history_") or name.startswith("keys_")):
            continue
        p=read(path.relative_to(DATA).as_posix())
        z=p.get("summary",{})
        if name.startswith("keys_"):
            if "complete" not in z:
                continue
            r=dict(run=run,record=name,**subset(p,"origin kind subject_hash steps seconds"),
                   **subset(z,"n distinct complete copied strict safe pct wanted typed mistyped raw_errors bad_order dropped drops attempted_while_inactive wrong_field stuck buttons moved invalid no_output repeat timeout pass"))
            for k,v in z.get("failures",{}).items():
                r["fail_"+k]=v
            card.append(r)
        elif name.startswith("history_"):
            a=z["actions"]
            r=dict(run=run,origin=p["origin"],**subset(z,"pass"),n=z["complete"]["n"])
            for k in ("complete","pairs","recall","clean_language","swapped","erased"):
                r[k]=z[k]["ok"]
            r.update(subset(a,"wrong wrong_applied early stuck violations blocked drag_px dwell"))
            for k in ("single","double","drag","interrupted","negative"):
                r[k]=a[k]["ok"]
                r[k+"_n"]=a[k]["n"]
            histories.append(r)
        elif name=="textures.json":
            for q in p["tables"]:
                contacts.append(dict(run=run,record=name,origin=p["origin"],condition=q["name"],
                      **subset(q,"n hit ok stuck peak"),raw=q["raw"],executed=q["applied"]))
        elif name=="absence.json":
            for q in z:
                contacts.append(dict(run=run,record=name,origin=p["origin"],
                      **subset(q,"condition n hit ok stuck peak executed"),raw=q["wrong"]))
        elif name=="pairs.json":
            if "scores" not in p:
                # Contact diagnostics use the same basename. pause_scores
                # owns this schema. An unrecognized record remains an error.
                assert {"choices","samples","taps","origins"}<=p.keys()
                continue
            for count,methods in p["scores"].items():
                for mode,a in methods.items():
                    scenes.append(dict(run=run,targets=count,mode=mode,**subset(a,"n ok pct")))
        elif name in ("integer.json","motion.json"):
            for tag,measure in z.items():
                rows.append(dict(run=run,record=name,method=tag,**gate_fields(measure)))
    for name,v in (("keyboard",card),("mixed_history",histories),("icon_controls",contacts),
                   ("spatial_controls",scenes),("motor_transfer",rows)):
        if v:
            output(name+".csv",v)


def visual_pages():
    page=[]
    visits=[]
    restart=[]
    checks=[]
    for path in sorted(DATA.glob("v2*/*.json")):
        f=path.name
        if not (f.startswith(("visit_","page_")) or f in ("replay.json","calibration.json")):
            continue
        obj=read(path.relative_to(DATA).as_posix())
        run=path.parent.name
        hdr=dict(run=run,**subset(obj,"seed origin arm"))
        if f=="calibration.json":
            dims=obj.get("dimensions",obj.get("dims",{}))
            detail=obj.get("fit",{})
            if not isinstance(detail,dict):
                detail={}
            checks.append(dict(**hdr,**subset(obj,"parent checkpoint step parent_step updates positive axes"),
                       **subset(dims,"active_legacy stored additions"),state=sum(dims.get("state",{}).values()),
                       **subset(detail,"glyphs physical learned minimum_gap")))
            continue
        if f=="replay.json":
            r=subset(obj,"ticks updates histories first_ten events_exact state_gap tape_gap passed rng exact")
            if obj.get("gaps"):
                r["maximum"]=max(obj["gaps"].values())
            restart.append(dict(**hdr,**r))
            continue
        result=obj.get("summary",{})
        if f.startswith("visit_"):
            if "language" not in result:
                continue
            hand=result["hand"]
            row=dict(**hdr,**subset(result,"n complete pairs passed failed_hand"),
                **subset(hand,"wrong wrong_applied early stuck violations drag_px dwell"))
            for k in ("single","double","drag","interrupted","negative"):
                row[k]=hand[k]["ok"]
            for key,val in enumerate(result["language"]["turns"],1):
                for field in ("seen","typed","complete","wrong","stuck","motion"):
                    row[f"turn{key}_{field}"]=val[field]
            row.update(subset(obj,"style ticks"))
            row.update(subset(result,"dialogue_and_hand calibration_ok prompt_correct drift"))
            row.update(subset(obj,"split"))
            if "requests" in result:
                for k,value in result["requests"].items():
                    row["request_"+k]=value
                row["without_read_test"]=result["without_read_test"]
            if "lesson" in result:
                for k,value in subset(result["lesson"],"matched correct complete wrong moved invalid misorder held assigned").items():
                    row["lesson_"+k]=value
            visits.append(row)
        elif "turns" in result:
            for j,turn in enumerate(result["turns"],1):
                p=dict(**hdr,**subset(result,"n complete pairs passed"),turn=j)
                for k,v in subset(turn,"seen internal typed complete early wrong applied_forbidden misorder motion button stuck invalid done taps lost bad_read acted presses").items():
                    p["turn_"+k]=v
                p.update({"failed_"+k:v for k,v in turn.get("failures",{}).items()})
                page.append(p)
    for stem,rows in (("pages",page),("visits",visits),("restart",restart),("calibration",checks)):
        if rows:
            output(stem+".csv",rows)


def interventions():
    drive=[]
    print_rows=[]
    for f in sorted(DATA.glob("v2*/readout.json")):
        values=read(f.relative_to(DATA).as_posix())
        for tag,b in values.items():
            if "before" not in b or "after" not in b:
                continue
            k,origin=tag.split("_")
            drive.append(dict(run=f.parent.name,arm=k,origin=origin,layouts=b["unique_layouts"],
                         n=b["complete"]["n"],**{key:b[key]["ok"] for key in
                         ("told","corrected","clean","recall","swap_ok","unknown","complete","pairs")},
                         baseline=b["before"]["hits"]["ok"],hits=b["after"]["hits"]["ok"],hold=b["after"]["hold"]))
    for f in sorted(DATA.glob("v2*/optics.json")):
        if f.parent.name.startswith("v2lucidoptic"):
            continue  # LUCID uses a separate optical test with no typing arm.
        d=read(f.relative_to(DATA).as_posix())
        for k in ("baseline","candidate"):
            for r in d[k]:
                print_rows.append(dict(run=f.parent.name,seed=d["seed"],arm=k,stage=d["stage"],
                             **subset(r,"style n correct alphabet prompt_errors")))
    for stem,rows in (("read_drive",drive),("type",print_rows)):
        if rows:
            output(stem+".csv",rows)


def live_lessons():
    rows=[]
    for f in sorted(DATA.glob("v2*/echo.json")):
        for r in read(f.relative_to(DATA).as_posix()):
            a=dict(run=f.parent.name,**subset(r,"seed origin arm style complete pairs passed drift"))
            for k in ("lesson","extra"):
                detail=r.get(k)
                if detail:
                    for field,value in subset(detail,"n requested ticks pressed matched correct complete changed assigned full invalid wrong moved misorder held").items():
                        a[k+"_"+field]=value
            rows.append(a)
    if rows:
        output("echo.csv",rows)
    rows=[]
    for f in sorted(DATA.glob("v2*/influence.json")):
        d=read(f.relative_to(DATA).as_posix())
        rows.append(dict(run=f.parent.name,**subset(d,"seed step checkpoint compared passed"),
            gap=max(d["gap"].values()),**subset(d["summary"],"n loss worst top8 learner mismatches affected end negative up down hold off")))
    if rows:
        output("influence.csv",rows)


def instructions():
    checks=[]
    for p in sorted(DATA.glob("v2*contact/v2*.json")):
        if p.stem=="settings":
            continue
        d=json.loads(p.read_bytes())
        if not {"model","results","seed"}<=d.keys():
            continue
        obj=read(p.relative_to(DATA).as_posix())
        for score in obj["results"]:
            checks.append(dict(run=p.parent.name,seed=obj["seed"],model=obj["model"],
                **subset(score,"reading over allowed inconsistencies"),
                strongest_spurious=max(score["spurious"].values(),default=0)))
    if checks:
        output("word_contacts.csv",checks)
    headings=[]
    paths=[]
    for path in sorted(DATA.glob("v2*/observations.jsonl")):
        if not path.parent.name.startswith(("v2pen","v2bearing","v2glide","v2orth")):
            continue
        summary=path.parent/"summary.json"
        if not summary.exists():
            continue
        d=read(summary.relative_to(DATA).as_posix())
        obs=read(path.relative_to(DATA).as_posix(),True)
        if "exposure" not in d or not obs or "targets" not in obs[0]:
            continue
        if "holdout" in d:
            for name,group in d["holdout"].items():
                headings.append(dict(run=path.parent.name,seed=d["seed"],features=name,
                                     **subset(group,"n mean_angle median over10 loss")))
        paths.append(dict(run=path.parent.name,**subset(d,"seed stage verified checkpoint fitted step n episodes layouts per_stream exposure elapsed seconds reused usd solves updates inherited"),
             **{"total_"+k:sum(r[k] for r in obs) for k in ("exact","targets","watch","held","proposed","blocked","other","ink")},
             **{phase+"_"+k:d[phase][k] for phase in ("first","last") for k in ("loss","mean_angle","over10")}))
    if paths:
        output("pen.csv",paths)
    if headings:
        output("pen_validation.csv",headings)
    apertures=[]
    for path in sorted(DATA.glob("v2*/veil_*.json")):
        d=read(path.relative_to(DATA).as_posix())
        if "paired" in d:
            apertures.append(dict(run=path.parent.name,**subset(d,"seed origin layouts covered at"),**d["paired"],
                    **subset(d["summary"],"read complete effects wrong wrong_applied held_after")))
    if apertures:
        output("veil.csv",apertures)
    lines=[]
    for path in sorted(DATA.glob("v2*/ink_*.json")):
        d=read(path.relative_to(DATA).as_posix())
        if "board" not in d or not isinstance(d.get("summary"),dict):
            continue
        for key,row in d["summary"].items():
            aux=dict(run=path.parent.name,kind=key,**subset(d,"origin seed layouts ticks board fixed"))
            aux.update({k:x for k,x in row.items() if not isinstance(x,dict)})
            aux.update({"mean_"+k:x for k,x in row["mean"].items()})
            aux.update({"first_"+k:x for k,x in row["first"].items()})
            lines.append(aux)
    if lines:
        output("ink.csv",lines)
    poles=[]
    for path in sorted(DATA.glob("v2turn*/summary.json")):
        d=read(path.relative_to(DATA).as_posix())
        if "values" in d and "fitted" in d:
            poles.append(dict(run=path.parent.name,**subset(d,"seed checkpoint step n initial final distinct fitted verified elapsed reused usd"),
                         **{"w"+str(i):v for i,v in enumerate(d["values"])}))
    if poles:
        output("turn.csv",poles)
    lives=[]
    for path in sorted(DATA.glob("v2*/life_*.json")):
        d=read(path.relative_to(DATA).as_posix())
        if "gaps" in d:
            lives.append(dict(run=path.parent.name,phase="replay",**subset(d,"ticks at histories passed"),
                              **{"gap_"+k:v for k,v in d["gaps"].items()}))
            continue
        if "summary" not in d:
            continue
        s=d["summary"]
        cols="n complete hit effect selected required_read all_read event down proposed wrong wrong_applied other early stuck drift"
        info=dict(run=path.parent.name,**subset(d,"origin phase seed layouts lessons ticks fingerprint energy"),
                  **subset(s,cols+" both opposites screen"))
        for i,name in enumerate(s["names"]):
            for k,v in subset(name,cols).items():
                info["AB"[i]+"_"+k]=v
        for key,val in s["first"].items():
            info["first_"+key]=val
        lives.append(info)
    if lives:
        output("life.csv",lives)
    colour=[]
    for path in sorted(DATA.glob("v2*/colour_*.json")):
        d=read(path.relative_to(DATA).as_posix())
        s=d.get("summary",{})
        if "groups" not in s:
            continue
        info=dict(run=path.parent.name,**subset(d,"origin arm seed layouts distinct ticks fingerprint"),
             **subset(s,"n complete effect selected hit100 read forbidden down proposed early wrong_target stuck learn_action drift held_energy screen"))
        for k,z in s["groups"].items():
            for metric,amount in z.items():
                info[k+"_"+metric]=amount["ok"]
                info[k+"_"+metric+"_n"]=amount["n"]
        for key,val in s["first"].items():
            info["first_"+key]=val
        colour.append(info)
    if colour:
        output("colour.csv",colour)
    decisions=[]
    for f in sorted(DATA.glob("v2*/words_*.json")):
        d=read(f.relative_to(DATA).as_posix())
        m=d["summary"]
        line=dict(run=f.parent.name,**subset(d,"seed origin split arm start layouts"),
            **subset(m,"n complete effects read selected ready different raw_down applied_down touched wrong wrong_applied early held_after blocked read_violation violation passed"))
        for key in ("negative_attempts","negative_applied","negative_choices","negative_wrong_reads"):
            if key in m:
                line[key]=m[key]
        for key in ("matched","quartets"):
            if key in m:
                line[key]=m[key]["ok"]
                line[key+"_n"]=m[key]["n"]
        for key,stats in m["actions"].items():
            line[key]=stats["score"]["ok"]
            line[key+"_n"]=stats["score"]["n"]
            line[key+"_effect"]=stats["effect"]["ok"]
        for k,num in m["first"].items():
            line["fail_"+k]=num
        decisions.append(line)
    if decisions:
        output("words.csv",decisions)
    fitted=[]
    for f in sorted(DATA.glob("v2*/practice.json")):
        q=f.with_name("summary.json")
        if not q.exists():
            continue
        m=read(q.relative_to(DATA).as_posix())
        if "distinct" in m and "per_stream" in m:
            z=read(f.relative_to(DATA).as_posix())
            fitted.append(dict(run=f.parent.name,**subset(m,"seed through checkpoint verified per_stream seconds elapsed n distinct exact initial final keys buttons motion usd practice_gap local_patterns reused solves updates inherited"),
                        **{"label_"+k:v for k,v in subset(m.get("support",{}),"denied_seen positive_seen inhibitory patterns uncovered eligible specific").items()},
                        **{"verify_"+k:v for k,v in subset(m.get("after",{}),"tested gap exact").items()}))
    if fitted:
        output("lessons.csv",fitted)
    archive=[]
    for path in sorted(DATA.glob("v2*/cards.json")):
        obj=read(path.relative_to(DATA).as_posix())
        if "rows" not in obj or "verified" not in obj:
            continue
        for case in obj["rows"]:
            for kind in ("actual","ideal"):
                item=case[kind]
                matrix=item["confusion"]
                archive.append(dict(run=path.parent.name,verified=obj["verified"],input_kind=kind,
                    **subset(case,"source model seed split archive_gap archive_flips disagreements"),
                    **subset(item,"n right unauth"),
                    **{f"c{i}{j}":x for i,row in enumerate(matrix) for j,x in enumerate(row)}))
    if archive:
        output("cards.csv",archive)


def incidents():
    thresholds=[]
    for path in sorted(DATA.glob("v2rise*/summary.json")):
        obj=read(path.relative_to(DATA).as_posix())
        if obj.get("rise"):
            thresholds.append(dict(run=path.parent.name,**subset(obj,"seed through verified seconds_recording elapsed"),
                        **{name+"_"+k:v for name in ("before","after") for k,v in
                           subset(obj[name],"n stable missed false slope bias threshold").items()}))
    if thresholds:
        output("rise.csv",thresholds)
    phases=[]
    for path in sorted(DATA.glob("v2phase[0-9]/summary.json")):
        obj=read(path.relative_to(DATA).as_posix())
        phases.append(dict(run=path.parent.name,**subset(obj,"seed through verified seconds_recording"),
                   **{name+"_"+k:v for name in ("before","after") for k,v in
                      subset(obj[name],"phase loss missed excess samples").items()}))
    if phases:
        output("phase.csv",phases)
    masks=[]
    for f in sorted(DATA.glob("v2*/cover.json")):
        obj=read(f.relative_to(DATA).as_posix())
        for item in obj["rows"]:
            masks.append(dict(run=f.parent.name,**subset(item,
                         "seed style origin mode code n exact symbol_count errors under exposed observed_match")))
    if masks:
        output("cover.csv",masks)
    rows=[]
    for f in sorted(DATA.glob("v2*/telemetry.json")):
        for d in read(f.relative_to(DATA).as_posix()):
            attrs=dict(run=f.parent.name,**subset(d,"seed step case index origin group lane size role condition mismatch"))
            for item in d["rows"]:
                point=subset(item,"time raw applied wanted wrong early down up stable inside steady wear grip recovery competitor absolute same speed motion light loc near_px true_px after_px base adjusted pressure peak_dx peak_colour")
                rows.append(dict(**attrs,**{k:round(v,7) for k,v in point.items()}))
    if rows:
        output("incidents.csv",rows)
    near=[]
    for f in sorted(DATA.glob("v2*/near.json")):
        # SPINDLE and its successors verify their near-number panels separately.
        if f.parent.name.startswith(("v2spindleprior","v2spindleafter","v2freshinkselect","v2freshinkeven",
                                     "v2orchardplain","v2orchardrival","v2hingeplain","v2hingerival")):
            continue
        obj=read(f.relative_to(DATA).as_posix())
        for z in obj["cases"]:
            d=z["summary"]
            record=dict(run=f.parent.name,**subset(obj,"seed origin"),
                    **subset(d,"radius n early stuck wrong applied moved no_press"))
            for k in ("single","double","drag","interrupted","total"):
                record[k]=d[k]["ok"]
            near.append(record)
    if near:
        output("near.csv",near)


def reading_checks():
    light=[]
    for path in sorted(DATA.glob("v2unshade*/optical.json")):
        d=read(path.relative_to(DATA).as_posix())
        for r in d["rows"]:
            light.append(dict(run=path.parent.name,seed=d["seed"],
                **subset(r,"face practice n positions all_clear clean_hits prior updated enabled rescued lost bad_completion ties")))
    if light:
        output("masked_light.csv",light)
    selected=[]
    for name in ("v2repeat*","v2*light"):
        for path in sorted(DATA.glob(name+"/v2*.json")):
            if path.stem=="settings":
                continue
            d=json.loads(path.read_bytes())
            if not (d.get("selected") is True and "compare" in d):
                continue
            read(path.relative_to(DATA).as_posix())
            selected.append(dict(run=path.parent.name,**subset(d,"model seed source selected attempts applied"),
                **subset(d["summary"],"n read selected_count effects complete violation"),
                **{"changes_"+k:v for k,v in subset(d["compare"],"heard read choice proposed_ticks down up complete wrong_applied").items()}))
    if selected:
        output("repeat_light.csv",selected)


def bending():
    from collections import Counter,defaultdict
    import statistics
    display=[]
    groups=defaultdict(list)
    for path in sorted(DATA.glob("v2*/bend_*.json")):
        r=read(path.relative_to(DATA).as_posix())
        if not r.get("summary") or not r.get("board"):
            continue
        for k,t in r["summary"].items():
            rec=dict(run=path.parent.name,kind=k,
                **subset(r,"seed origin held fresh layouts board closer_pairs"))
            rec.update({key:x for key,x in t.items() if key!="first"})
            rec.update({"first_"+key:x for key,x in t["first"].items()})
            display.append(rec)
        for row in r["rows"]:
            key=(path.parent.name,r["seed"],r["held"],r["fresh"],row["kind"],row["name"])
            groups[key].append(row)
    if display:
        output("curve_panels.csv",display)
    rows=[]
    for key,a in sorted(groups.items()):
        z=dict(zip(("run","seed","held","fresh","kind","shape"),key))
        z["n"]=len(a)
        for k in ("read","started","finished","complete","physical","forbidden","stuck","early","veto",
                  "halted","closer","curve"):
            z[k]=sum(r[k] for r in a)
        for k in ("coverage","stray","coverage1","stray1","angle","trajectory_gap","end_error"):
            vals=[r[k] for r in a if r[k] is not None]
            z["mean_"+k]=round(statistics.mean(vals),6) if vals else None
        z.update({"first_"+k:v for k,v in Counter(r["first"] for r in a if r["first"]).items()})
        rows.append(z)
    if rows:
        output("curve_shapes.csv",rows)
    late=[]
    for path in sorted(DATA.glob("v2*/late.json")):
        z=read(path.relative_to(DATA).as_posix())
        if "summary" not in z or "held_at_128" not in z:
            continue
        q=dict(run=path.parent.name,
               **subset(z,"seed device layouts readings held_at_128 raw_on_loss blocked held_on_loss complete extended"))
        q.update(z["summary"])
        late.append(q)
    if late:
        output("timed_drag.csv",late)


    for name in ("motion_fit","scale","constraint","ordered","concord","surround","receipt","agreement","content_fit","fine","desk_fit","rearm","illumination","flow","rimlight","enrol"):
        data=[]
        for path in sorted(DATA.glob(f"v2*/{name}.json")):
            z=read(path.relative_to(DATA).as_posix())
            if "verified" in z and "checkpoint" in z:
                data.append(dict(run=path.parent.name,**z))
        if data:
            output(name+".json",data)
    arrivals=[]
    for path in sorted(DATA.glob("v2*/approach_*.json")):
        d=read(path.relative_to(DATA).as_posix())
        s=d["summary"]
        for k in ("near","far"):
            group=s[k]
            line=dict(run=path.parent.name,origin=d["origin"],seed=d["seed"],distance=k,
                      bank_gate=s["gate"],**subset(group,"n complete read wrong early violation held_after touched"))
            for j,v in group["actions"].items():
                line[j]=v["score"]["ok"]
                line[j+"_n"]=v["score"]["n"]
            for j,v in group["first"].items():
                line["first_"+j]=v
            for j in ("arrive","brake","first_down","first_motion","switches","release","last_error"):
                vals=group[j] or (None,)*3
                line.update({j+"_"+s:v for s,v in zip(("median","p95","max"),vals)})
            arrivals.append(line)
    if arrivals:
        output("approach.csv",arrivals)


def paper_results():
    rows=[]
    for path in sorted(DATA.glob("v2*/blank_*.json")):
        d=read(path.relative_to(DATA).as_posix())
        if not d.get("summary") or "paired_direction" not in d:
            continue
        for kind,z in d["summary"].items():
            r=dict(run=path.parent.name,kind=kind,**subset(d,"seed origin held fresh layouts ticks board paired_direction"))
            r.update({k:x for k,x in z.items() if not isinstance(x,dict)})
            r.update({"first_"+k:x for k,x in z["first"].items()})
            r.update({"mean_"+k:x for k,x in z["mean"].items()})
            rows.append(r)
    if rows:
        output("blank.csv",rows)
    lessons=[]
    for path in sorted(DATA.glob("v2*/school.json")):
        d=read(path.relative_to(DATA).as_posix())
        if "learned" in d:
            lessons.append(dict(run=path.parent.name,**d))
    if lessons:
        output("blank_school.json",lessons)


def preferences():
    data=[]
    for path in sorted(DATA.glob("v2*/pigment.json")):
        values=read(path.relative_to(DATA).as_posix())
        if "training" in values:
            data.append(dict(run=path.parent.name,**values))
    if data:
        output("preferences.json",data)
    rows=[]
    families=[]
    for path in sorted(DATA.glob("v2*/hue_*.json")):
        data=read(path.relative_to(DATA).as_posix())
        s=data["summary"]
        hdr=dict(run=path.parent.name,**subset(data,"origin seed arm wide label_delta ticks layouts seconds proof"))
        row=dict(**hdr,**{k:v for k,v in s.items() if k not in ("first","groups")})
        row.update({"first_"+k:v for k,v in s["first"].items()})
        rows.append(row)
        for kind,item in s["groups"].items():
            families.append(dict(**hdr,kind=kind,**item))
    if rows:
        output("palette.csv",rows)
        output("palette_groups.csv",families)


def drawings(kind_name="postcard"):
    frames=[]
    colours=[]
    for path in sorted(DATA.glob(f"v2*/{kind_name}_*.json")):
        doc=read(path.relative_to(DATA).as_posix())
        s=doc["summary"]
        for name,g in s.get("colours",{}).items():
            colours.append(dict(run=path.parent.name,**subset(doc,"seed origin arm"),colour=name,**g))
        for kind,group in [("positive",s["pos"]),("negative",s["neg"]),*s["profiles"].items()]:
            item=dict(run=path.parent.name,kind=kind,**subset(doc,"seed origin arm ticks layouts held seconds gap"),
                      **subset(s,"both pairs"))
            item.update({k:v for k,v in group.items() if k!="first"})
            item.update({"miss_"+k:v for k,v in group["first"].items()})
            frames.append(item)
    if frames:
        output(kind_name+"s.csv",frames)
    if colours:
        output(kind_name+"_colours.csv",colours)


def spectrum():
    for name in ("reflectance","subtraction","margin","neighbours","chromatic"):
        fits=[]
        for path in sorted(DATA.glob(f"v2*/{name}.json")):
            z=read(path.relative_to(DATA).as_posix())
            if "verified" in z and "checkpoint" in z:
                fits.append(dict(run=path.parent.name,**z))
        if fits:
            output(name+".json",fits)
    rows=[]
    outcomes=[]
    for path in sorted(DATA.glob("v2*/gamut_*.json")):
        doc=read(path.relative_to(DATA).as_posix())
        s=doc["summary"]
        hdr=dict(run=path.parent.name,**subset(doc,"seed origin arm ticks layouts seconds proof gap"))
        r=dict(**hdr,**{k:v for k,v in s.items() if not isinstance(v,dict)})
        r.update({"miss_"+key:v for key,v in s["first"].items()})
        for kind,z in s["groups"].items():
            r[kind+"_unsafe"]=z["unsafe"]
            r[kind+"_complete"]=z["complete"]
        rows.append(r)
        for colour,z in s["colours"].items():
            outcomes.append(dict(**hdr,colour=colour,**z))
    if rows:
        output("gamut.csv",rows)
        output("gamut_colours.csv",outcomes)


def clockwork():
    checks=[]
    for folder in sorted(DATA.glob("v2*")):
        if not (folder/"build.json").is_file():
            continue
        path=folder/"validation.json"
        if not path.is_file():
            continue
        build=read(folder.name+"/build.json")
        if "mode" not in build:
            continue
        info=read(folder.name+"/settings.json")
        timing=read(folder.name+"/timing.json")
        valid=read(folder.name+"/validation.json")
        line=dict(run=folder.name,**subset(info,"mode seed ticks checkpoint device load"),**subset(build,"setup n_inputs n_state"),
                  **subset(timing,"attempts hits quiet elapsed"))
        for k in ("host","including_render"):
            for col,val in timing[k].items():
                line[k+"_"+col]=val
        line["compared"]=sum(d["ticks"] for d in valid.values())
        line["max_gap"]=max(d["max_error"] for d in valid.values())
        line["equal"]=all(d["events_exact"] for d in valid.values())
        if info["checkpoint"].startswith("v2roundtrip"):
            line["transfer"]=clock_transfer(folder.name,128,128)
            assert line["compared"]==3994
        checks.append(line)
    if checks:
        output("clockwork.csv",checks)


def clock_transfer(name,h,w):
    c=read(name+"/transfer_check.json")
    assert c["shape"]==[1,3,h,w] and c["ticks"]==10
    assert c["byte_equal"] and c["reference"] and c["accelerated"]
    return c["ticks"]


def digest_parts(entries,limit=850000):
    """Retain individual measurement hashes even after the manifest grows."""
    part={}
    size=4
    for key,value in sorted(entries.items()):
        cost=len(json.dumps(key))+len(json.dumps(value))+5
        if part and size+cost>limit:
            yield part
            part={}
            size=4
        part[key]=value
        size+=cost
    if part:
        yield part


def manifest():
    index={}
    for number,block in enumerate(digest_parts(FILES),1):
        name="source_digests"+(f"_{number}" if number>1 else "")+".json"
        output(name,block)
        actual=(HERE/"metrics"/name).read_bytes()
        assert len(actual)<1000000 and json.loads(actual)==block
        index[name]=dict(count=len(block),first=min(block),last=max(block),
                         sha256=hashlib.sha256(actual.replace(b"\\r\\n",b"\\n")).hexdigest())
    assert sum(row["count"] for row in index.values())==len(FILES)
    output("measurement_index.json",index)


def report():
    import sys
    sys.path.insert(0,str(HERE))
    import personal_scores
    personal_scores.emit()
    FILES.update(personal_scores.report.FILES)
    for probe in ("phase_check","white_check"):
        cases=[]
        for path in sorted(DATA.glob("v2*/"+probe+".json")):
            cases.append(dict(run=path.parent.name,**read(path.relative_to(DATA).as_posix())))
        if cases:
            output(probe+".json",cases)
    import desk_scores
    desk_scores.emit()
    FILES.update(desk_scores.report.FILES)
    import poster_scores
    poster_scores.emit()
    FILES.update(poster_scores.report.FILES)
    import content_scores
    content_scores.emit()
    FILES.update(content_scores.report.FILES)
    import receipt_scores
    receipt_scores.emit()
    FILES.update(receipt_scores.report.FILES)
    import ordered_scores
    ordered_scores.emit()
    FILES.update(ordered_scores.report.FILES)
    import drawing_scores
    drawing_scores.emit()
    FILES.update(drawing_scores.report.FILES)
    import decision_scores
    decision_scores.emit()
    FILES.update(decision_scores.report.FILES)
    import arrival_scores
    arrival_scores.emit()
    FILES.update(arrival_scores.report.FILES)
    import workshop_scores
    workshop_scores.emit()
    FILES.update(workshop_scores.report.FILES)
    import onset_scores
    onset_scores.emit()
    FILES.update(onset_scores.report.FILES)
    import open_scores
    open_scores.emit()
    FILES.update(open_scores.report.FILES)
    import story_scores
    story_scores.emit()
    FILES.update(story_scores.report.FILES)
    import comparison_scores
    comparison_scores.emit()
    FILES.update(comparison_scores.report.FILES)
    import tint_scores
    tint_scores.emit()
    FILES.update(tint_scores.report.FILES)
    import regression_scores
    regression_scores.emit()
    FILES.update(regression_scores.report.FILES)
    import recall_scores
    recall_scores.emit()
    import trace_scores
    trace_scores.emit()
    import quill_scores
    quill_scores.emit()
    quill_scores.emit("nib")
    import subset_scores
    subset_scores.emit()

    import crosstalk_scores
    crosstalk_scores.emit()
    import accord_scores
    accord_scores.emit()
    import initiate_scores
    initiate_scores.emit()
    import preface_scores
    preface_scores.emit()
    import sift_scores
    sift_scores.emit()
    import chime_scores
    chime_scores.emit()
    import offgrid_scores
    offgrid_scores.emit()
    import headroom_scores
    headroom_scores.emit()
    import tempo_scores
    tempo_scores.emit()
    import staging_scores
    staging_scores.emit()
    import bell_scores
    bell_scores.emit()
    import bell_proof
    bell_proof.emit()
    import bell_session_scores
    bell_session_scores.emit()
    import ready_scores
    ready_scores.emit()
    import beat_scores
    beat_scores.emit()
    import pulse_scores
    pulse_scores.emit()
    import rest_scores
    rest_scores.emit()
    import rest_keys_scores
    rest_keys_scores.emit()
    import blink_scores
    blink_scores.emit()
    import relay_scores
    relay_scores.emit()
    import checked_scores
    checked_scores.emit()
    import quorum_scores
    quorum_scores.emit()
    import endurance_scores
    endurance_scores.emit()
    import voice_scores
    voice_scores.emit()
    import thread_scores
    thread_scores.emit()
    thread_scores.emit("trail")
    thread_scores.emit("trailline")
    import defer_conversation
    defer_conversation.emit()
    import defer_scores
    defer_scores.emit()
    import six_scores
    six_scores.emit()
    import trail_scores
    trail_scores.emit()
    import postmark_scores
    postmark_scores.emit()
    import leaf_scores
    leaf_scores.emit()
    import clause_scores
    clause_scores.emit()
    import virtual_scores
    virtual_scores.emit()
    import atlas_scores
    atlas_scores.emit()
    import atlas_bounds
    atlas_bounds.emit()
    import contour_scores
    contour_scores.emit()
    import outline_scores
    outline_scores.emit()
    import ribbon_scores
    ribbon_scores.emit()
    import ocular_scores
    ocular_scores.emit()
    import switch_scores
    switch_scores.emit()
    import orbit_scores
    orbit_scores.emit()
    import lamp_scores
    lamp_scores.emit()
    import mark_scores
    mark_scores.emit()
    import pitch_scores
    pitch_scores.emit()
    import mark_near_scores
    mark_near_scores.emit()
    import turnkey_scores
    turnkey_scores.emit()
    import relax_scores
    relax_scores.emit()
    import sway_scores
    sway_scores.emit()
    import inflect_scores
    inflect_scores.emit()
    import prism_tap_scores
    prism_tap_scores.emit()
    import lucid_scores
    lucid_scores.emit()
    import beacon_scores
    beacon_scores.emit()
    import beaconr_scores
    beaconr_scores.emit()

    pages=pad_evidence=None
    if (DATA/"v2books/release_floor.json").exists():
        import book_scores
        book_scores.emit()
        if (DATA/"v2books/duty.json").exists():
            import duty_scores
            duty_scores.emit()
        import request_scores
        request_scores.emit()
        import typeset_scores
        typeset_scores.emit()
        import leaf_note_scores
        leaf_note_scores.emit()
        import expiry_scores,fold_scores,pad_scores,witness_scores
        witness_scores.emit()
        import spell_scores
        spell_scores.emit()
        expiry_scores.emit()
        fold_scores.emit()
        pad_evidence=pad_scores.emit()
        import bookmark_scores
        bookmark_scores.emit()
        import roomlight_scores
        roomlight_scores.emit()
        import scope_scores
        scope_scores.emit()
        import quarto_scores
        quarto_scores.emit()
        import north_scores
        north_scores.emit()
        import north_prob_scores
        north_prob_scores.emit()
        import bind_scores
        bind_scores.emit()
        import twinwire_scores
        twinwire_scores.emit()
        import fireside_scores
        fireside_scores.emit()
        import margin_scores
        margin_scores.emit()
        import facing_scores
        facing_scores.emit()
        import inlay_scores
        inlay_scores.emit()
        import vellum_scores
        vellum_scores.emit()
        import plot_scores
        plot_scores.emit()
        import ballad_scores
        ballad_scores.emit()
        import afterword_scores
        afterword_scores.emit()
        import voicework_scores
        voicework_scores.emit()
        import scrap_scores
        pages=scrap_scores.emit()
        import pagetext_scores
        pagetext_scores.emit()
        import crossbar_scores
        crossbar_scores.emit()
        import marathon_scores
        marathon_scores.emit()
        import breath_scores
        breath_scores.emit()
        import cord_scores
        cord_scores.emit()
        import rival_scores
        rival_scores.emit()
        import lantern_scores
        lantern_scores.emit()
        import spine_scores
        spine_scores.emit()
        import candid_scores
        candid_scores.emit()
        import candidbranch_scores
        candidbranch_scores.emit()
        import keel_scores
        keel_scores.emit()
        import moor_scores
        moor_scores.emit()
        import cast_scores
        cast_scores.emit()
        import overlap_scores
        overlap_scores.emit()
        import vellum_overlap
        vellum_overlap.emit()
    import spectra_scores
    spectra_scores.emit()
    import bifocal_scores
    bifocal_scores.emit()
    import band_scores
    band_scores.emit()
    import signet_scores
    signet_scores.emit()
    import folio_scores
    folio_scores.emit()
    import folio_boundary_scores
    folio_boundary_scores.emit()
    import shadow_scores
    shadow_scores.emit()
    import one_view_scores
    one_view_scores.emit()
    import doubt_scores
    doubt_scores.emit()
    import tether_scores
    tether_scores.emit()
    import shunt_scores
    shunt_scores.emit()
    import penpal_scores
    penpal_scores.emit()
    import reprise_scores
    reprise_scores.emit()
    import fibre_scores
    fibre_scores.emit()
    import restate_scores
    restate_scores.emit()
    import wire_scores
    wire_scores.emit()
    import glance_scores
    glance_scores.emit()
    import glance_visit_scores
    glance_visit_scores.emit()
    import letter_scores
    letter_scores.emit()
    import touch_scores
    touch_scores.emit()
    import five_scores
    five_scores.emit()
    import interval_scores
    interval_scores.emit()

    import land_scores
    land_scores.emit()

    import mail_scores
    mail_scores.emit()

    import dial_scores
    dial_scores.emit()
    import manuscript_scores
    writing=manuscript_scores.emit()
    import pageclock_scores
    pageclock_scores.emit(pad_evidence,pages,writing)
    import turnabout_scores
    turnabout_scores.emit()
    import porthole_scores
    porthole_scores.emit()
    import keypost_scores
    keypost_scores.emit()
    import waitkey_scores
    waitkey_scores.emit()
    import parcel_scores
    parcel_scores.emit()
    import route_scores
    route_scores.emit()
    import coil_scores
    coil_scores.emit()
    import envelope_scores
    envelope_scores.emit()
    import hold_scores
    hold_scores.emit()
    import stay_scores
    stay_scores.emit()
    import diode_scores
    diode_scores.emit()
    import dioder_scores
    dioder_scores.emit()
    import even_scores,keyway_scores
    even_scores.emit()
    keyway_scores.emit()
    import keywayr_scores
    keywayr_scores.emit()
    import galley_scores
    galley_scores.emit()
    import galleyr_scores
    galleyr_scores.emit()
    import waymark_scores
    waymark_scores.emit()
    import jot_scores
    jot_scores.emit()
    import jotlex_scores
    jotlex_scores.emit()
    import jotr_scores,jotrlex_scores
    jotr_scores.emit()
    jotrlex_scores.emit()
    import refrain_scores
    refrain_scores.emit()
    import imprint_scores
    imprint_scores.emit()
    import tableau_scores
    tableau_scores.emit()
    import tableau_scope,tableaur_scores,abacus_scores
    tableau_scope.emit()
    tableaur_scores.emit()
    abacus_scores.emit()
    import nickname_scores
    nickname_scores.emit()
    import patience_scores
    import spindle_scores
    import satchel_scores
    patience_scores.emit()
    spindle_scores.emit()
    satchel_scores.emit()
    import keeper_scores
    keeper_scores.emit()
    import secondask_scores
    secondask_scores.emit()
    import daybook_scores
    daybook_scores.emit()
    import loft_scores
    loft_scores.emit()
    import typecase_scores
    typecase_scores.emit()
    import district_scores
    district_scores.emit()
    import pressrun_scores
    pressrun_scores.emit()
    import place_scores
    import rollcall_scores
    import freshink_scores
    import quarters_scores,quarterss_scores,districtr_scores,tidemark_scores,weft_scores,swatch_scores,weftr_scores,doorway_scores,shutter_scores,doorwayr_scores,orchard_scores,tapestry_scores,bookplate_scores,interline_scores,bookplater_scores,penname_scores,orchard_stop_scores,aside_scores,motive_scores,orchard_echo_scores,orchard_restarts_scores,canopy_scores,parlance_scores,motiver_scores,stationery_scores,hinge_scores,liftoff_scores,stationeryr_scores,awning_scores,residue_scores,frieze_scores
    for study in (place_scores,rollcall_scores,freshink_scores,quarters_scores,quarterss_scores,districtr_scores,tidemark_scores,weft_scores,swatch_scores,weftr_scores,doorway_scores,shutter_scores,doorwayr_scores,orchard_scores,tapestry_scores,bookplate_scores,interline_scores,bookplater_scores,penname_scores,orchard_stop_scores,aside_scores,motive_scores,orchard_echo_scores,orchard_restarts_scores,canopy_scores,parlance_scores,motiver_scores,stationery_scores,hinge_scores,liftoff_scores,stationeryr_scores,awning_scores,residue_scores,frieze_scores):
        study.emit()
    import spacebar_scores
    spacebar_scores.emit()
    import carry_scores
    carry_scores.emit()
    import letterprint
    letterprint.emit()
    import ribbon_history
    ribbon_history.emit()
    import ribbon_repeat
    ribbon_repeat.emit()
    import ribbon_page_scores
    ribbon_page_scores.emit()
    import lasttap_scores
    lasttap_scores.emit()
    import junction_scores
    junction_scores.emit()

    import break_scores
    break_scores.emit()
    FILES.update(recall_scores.report.FILES)
    clockwork()
    drawings("tint")
    spectrum()
    drawings()
    preferences()
    bending()
    paper_results()
    reading_checks()
    pilots()
    continuous()
    vision()
    retention()
    buttons()
    devices()
    visual_pages()
    interventions()
    live_lessons()
    incidents()
    instructions()
    controls={}
    for name in ("v2m0a","v2m0ra","v2m0rb","v2tiny"):
        r=read(name+"/summary.json")
        controls[name]=subset(r,"from_step through training_seconds training_ticks ticks_per_sec max_replay checkpoint")
        for k in ("first","last"):
            controls[name][k]=subset(r[k],"step loss active grad eye_grad mix_grad head_grad")
    for name in ("v2m0b","v2m0rb"):
        controls[name+"_restart"]=read(name+"/replay.json")
    for file in ("quiet_probe.json","quiet_probe10000.json","v2qr_all.json"):
        controls[file]=[subset(r,"seed ticks columns correct") for r in read(file)]
    for p in sorted(DATA.glob("v2*/timing.json")):
        controls[p.parent.name]=read(p.relative_to(DATA).as_posix())
    output("controls.json",controls)
    import by_checkpoint
    by_checkpoint.emit()
    import candidate_table
    candidate_table.emit()
    manifest()
    print("Reviewed aggregates from",len(FILES),"local measurement files.")


if __name__=="__main__":
    report()
