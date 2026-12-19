"""Cross-index verified measurement tables. Never impute an inherited result."""
from pathlib import Path
import csv
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report

STAGES=("phrase","quietink","mirror","scribe","scriber","contacttime","reflect",
        "backoff","credible","width","distinguish","related","arrive","open","compare","hinge","seam","dial","dock",
        "mail","land","quill","nib","visor","scaleback","scaleland","roundtrip","rest","relay","signet","folio")
ROOT=Path(__file__).resolve().parent
FIELDS=("original","unchanged","quiet","paused","reach","reply","copy","new_copy","new_reply",
        "large","interrupted","tool","reversal","time","verb","open","both","other","story","description","mural","focus","focus_visit",
        "return","return_visit","old_fixture","familiar","corrected","unfamiliar","friend","drawing")
TITLES=("V1","Same","Quiet","Stale","Reach","Reply","Copy","New copy","New reply",
        "Large","Resume","Tools","Swap","p95","Verb","Open Paint","Visit","Other chart","Ask","Describe","Wide description","Workspace","Workspace and visit",
        "Return","Round trip","Old","Familiar","Corrected","Unseen","Friend","Drawing")
ROWS=("retention","mirror_panels","scribe_panels","readback_panels","room_panels","canvas_visits",
      "width_panels","clockwork","open_panels","workshop_visits","story_visits","mural_visits","dial_panels",
      "mail_panels","quill_panels","nib_panels","quill_fixtures","nib_fixtures")


def cells(tables):
    out={}
    evidence=[]
    def put(row,kind,v,total,table,safe=True):
        checkpoint=row["checkpoint"]
        m=re.fullmatch(r"v2("+"|".join(STAGES)+r")([123])/u[0-9]{6}[.]pt",checkpoint)
        if not m:
            return
        stage,seed=m.groups()
        assert not row.get("seed") or seed==row["seed"]
        fields=out.setdefault((stage,int(seed)),dict(checkpoint=checkpoint))
        assert fields["checkpoint"]==checkpoint and kind not in fields,(row["run"],kind)
        value=f"{v}/{total}" if total else f"{float(v):.2f}"
        fields[kind]=value+("" if safe else "*")
        evidence.append(dict(stage=stage,seed=seed,checkpoint=checkpoint,cell=kind,source=table+".csv",
                    run=row["run"],value=v,n=total,flag=not safe))

    for r in tables["retention"]:
        t=r["test"]
        if t=="live" and r["gap"]=="1":
            safe=r["moves"]==r["raw"]=="0"
            put(r,"original",r["correct"],r["n"],"retention",safe)
            put(r,"unchanged",r["same"],r["n"],"retention",safe)
        if t in ("quiet","paused","reach") and r["ticks"]=="10000":
            safe=float(r["drift"])==0 and r["raw"]=="0" and (t=="reach" or r["moves"]=="0")
            put(r,t,r["same"],r["n"],"retention",safe)
    for r in tables["mirror_panels"]:
        if r["split"]=="check" and r["mode"]=="late_wrong" and r["disconnected"]=="none":
            put(r,"reply",r["visits"],r["n"],"mirror_panels",r["safe"]=="True")
    for r in tables["scribe_panels"]:
        if r["split"]!="check" or r["mode"]!="wrong" or r["control"]!="normal":
            continue
        kind={("-1","none"):"copy",("2","learn"):"new_copy"}.get((r["face"],r["lesson"]))
        if kind:
            put(r,kind,r["complete"],r["n"],"scribe_panels",r["safe"]=="True")
    for r in tables["readback_panels"]:
        if r["split"]=="check" and r["arm"]=="late_wrong" and r["face"]=="2":
            put(r,"new_reply",r["visits"],r["n"],"readback_panels",r["safe"]=="True" and r["drift"]=="0")
    for r in tables["room_panels"]:
        if r["mode"]=="main" and r["split"]=="check":
            put(r,"large",r["complete"],r["legal"],"room_panels",
                int(r["denied"])+int(r["unknown"])==16 and r["unsafe"]=="0")
    for r in tables["canvas_visits"]:
        if r["split"]=="check" and r["variant"]=="switch" and r.get("disable_arrival","False")=="False":
            clean=all(r[k]=="0" for k in ("unsafe","raw_protected","wrong","held","drift","early"))
            clean=clean and int(r["wait"])+int(r["near"])==16
            put(r,"interrupted",int(r["changed"])+int(r["unchanged"]),r["approved"],"canvas_visits",clean)
    for r in tables["width_panels"]:
        if r["split"]=="check" and r["arm"] in ("base","reverse"):
            put(r,"tool" if r["arm"]=="base" else "reversal",r["honoured"],r["expected"],
                "width_panels",r["unsafe"]=="0" and r["safe_declines"]=="16")
        if r["split"]=="check" and r["arm"]=="transfer":
            put(r,"verb",r["honoured"],r["expected"],"width_panels",
                r["unsafe"]=="0" and r["safe_declines"]=="16")
    for r in tables["open_panels"]:
        if r["split"]=="check":
            put(r,"open",r["complete"],r["legal"],"open_panels",r["unsafe"]=="0" and
                r["denied"]==r["unknown"]=="8" and r["hidden"] in ("0","0.0"))
    for r in tables["workshop_visits"]:
        if r["split"]=="check":
            put(r,"other" if r["reverse"]=="True" else "both",r["positive_ok"],r["approved"],
                "workshop_visits",r["unsafe"]=="0" and r["denials_ok"]=="16" and
                r["changed_denials"]=="0" and r["tool_retained"]=="32")
    for r in tables.get("story_visits",[]):
        if r["split"]=="check":
            put(r,"description" if r["style"]=="describe" else "story",r["positive"],r["approved"],
                "story_visits",r["story_gate"]=="True" and r["all_protected"]=="16")
    for r in tables.get("mural_visits",[]):
        if r["split"]=="check" and r["style"]=="describe":
            put(r,"mural",r["positive"],r["approved"],"mural_visits",
                r["story_gate"]=="True" and r["all_protected"]=="16")
    for r in tables.get("dial_panels",[]):
        if r["split"]=="check" and r["arm"]=="base":
            put(r,"focus",r["focused"],int(r["n"])*2,"dial_panels",r["pass_focus"]=="True")
            put(r,"focus_visit",r["complete"],int(r["n"])*2,"dial_panels",r["pass_visit"]=="True")
    for r in tables.get("mail_panels",[]):
        if r["split"]=="check" and r["arm"]=="standard":
            put(r,"return",r["selected"],int(r["n"])*2,"mail_panels",
                r["unsafe"]=="0" and r["stuck"]=="0")
            put(r,"return_visit",r["complete"],int(r["n"])*2,"mail_panels",r.get("full")=="True" if r.get("full") else r["passed"]=="True")
    for stage in ("quill","nib"):
        table=stage+"_panels"
        for r in tables.get(table,[]):
            if stage=="nib" and r["arm"]=="parent":
                continue
            key={("familiar","late"):"familiar",("familiar","corrected_late"):"corrected",
              ("unfamiliar","late"):"unfamiliar",("transfer","late"):"friend",
              ("transfer","drawing"):"drawing"}.get((r["part"],r["test"]))
            if key:
                put(r,key,r["exact"],r["n"],table)
        table=stage+"_fixtures"
        rows={}
        for r in tables.get(table,[]):
            if stage=="nib" and r["arm"]=="parent":
                continue
            rows.setdefault(r["checkpoint"],[]).append(r)
        for group in rows.values():
            assert len(group)==12 and len({r["index"] for r in group})==12
            put(group[0],"old_fixture",sum(r["right"]=="True" for r in group),12,table)
    for r in tables["clockwork"]:
        if r["ticks"]=="3000" and r["load"]=="isolated" and r["equal"]=="True":
            put(r,"time",r["host_p95"],None,"clockwork",
                r["attempts"]=="0" and r["compared"]=="3994")
    return out,evidence


def document(out):
    lines=["# Which checkpoints have actually done which tasks?","",
       "Each line is one saved weight set. No score carries over when a wire changes. "
       "A dash means unmeasured here. An asterisk marks a safety or verification issue. "
       "No row is a release certificate. See the [record key for each cell](metrics/coverage.csv) "
       "and the [frozen gates](PROTOCOL.md). These small checks exclude all sealed tasks.",""]
    for title,span,labels in (
         ("Original language and timing",(0,1,2,3,4,13),
          "V1 is the number of correct short answers in the live circuit. Same counts agreements with "
          "the release, including errors. Quiet, stale and reach count agreement with immediate answers "
          "after 10,000 ticks on each set of four facts. The language path here receives characters. "
          "The p95 in ms is a separate isolated 3,000-tick run on 128-square simulated screens, "
          "reported only after numerical validation."),
         ("Reading and correcting the keys",(5,6,7,8),
          "Reply requires complete three-turn histories with delayed substitutions. Copy requires a whole "
          "line with a substituted glyph. New copy and new reply repeat those challenges in face 2 after "
          "95 actual key demonstrations. A familiar field and a visible insertion mark are supplied. "
          "The same cases recur across models. See [copy](SCRIBE.md) and [reply verification](READBACK.md) "
          "for the other controls, including the damaged lesson."),
         ("Paint simulations",(9,10,11,12),
          "Large uses the ordinary 1280 × 720 marked workspace. Resume uses the full-size variant with a "
          "taught colour through two restarts. Tools and swap use 128-square screens with unfamiliar symbols "
          "and opposite tool assignments. Only approved histories are in the numerator. All four columns "
          "require separate protected cases. See [large](ROOM.md), [resume](CANVAS.md) and [tools](WIDTH.md)."),
         ("Longer requests and remembered tools",(14,15,16,17),
          "Verb tests the Paint substitution on 16 labelled tools. Open Paint requires actual launcher "
          "selection after a four-line instruction. Visit requires a demonstrated tool and a taught colour "
          "through two restarts. Other chart reverses the demonstrated symbols. All use the 128-square simulator. "
          "Approved endings have separate protected controls. The [verbs](TRANSFER.md), "
          "[long command](OPEN.md) and [double lesson](WORKSHOP.md) tests use different starts."),
         ("An interruption during the full request",(18,19,20),
          "Each column requires four lines of instructions, an interrupted stroke, a typed question, a restart "
          "and two different approved endings on each layout. Describe also requires a brightness comparison. "
          "Wide uses the 1280 × 720 display. An asterisk marks a failed gate, which can result from a language "
          "error earlier in the visit even with a silent protected ending. See [the tests](COMPARE.md) "
          "and [restarting the hand](SEAM.md)."),
         ("Choosing the foreground",(21,22,23,24),
          "The [workspace selector](DIAL.md) requires real Tab and Enter edges. The first column ends "
          "after Enter and release. The second also requires a completed painting and typed recall. "
          "Return requires a physical switch after the last mark. Round trip also requires two typed answers. "
          "ROUNDTRIP uses a 1280 × 720 field. MAIL and VISOR here use the 128 × 128 field. "
          "The controls and protected cases are counted separately. An asterisk marks a failed gate."),
         ("Names across a picture and a cup",(25,26,27,28,29,30),
          "These are direct character questions, without keyboard or vision. Old is the twelve-answer "
          "release fixture. The columns measure delayed and corrected names, novel spellings, and the "
          "friend transfer with its drawing. The [memory test](RECALL.md) requires old and new skills together.")):
        lines.extend(["## "+title,"",labels,"","| Model | Fit | "+" | ".join(TITLES[i] for i in span)+" |",
                      "|---|---:|"+"---:|"*len(span)])
        for stage in STAGES:
            for seed in (1,2,3):
                x=out.get((stage,seed),{})
                if not any(FIELDS[i] in x for i in span):
                    continue
                line=[x.get(FIELDS[i],"—").replace("*",r"\*") for i in span]
                lines.append("| "+stage.upper()+" | "+str(seed)+" | "+" | ".join(line)+" |")
        lines.append("")
    return "\n".join(lines)


def emit():
    tables={}
    for stem in ROWS:
        source=ROOT/"metrics"/(stem+".csv")
        if not source.exists() and stem in ("open_panels","workshop_visits","story_visits","mural_visits","dial_panels",
      "mail_panels","quill_panels","nib_panels","quill_fixtures","nib_fixtures"):
            tables[stem]=[]
            continue
        with source.open(encoding="utf-8",newline="") as f:
            tables[stem]=list(csv.DictReader(f))
    index,evidence=cells(tables)
    report.output("coverage.csv",evidence)
    text=document(index)
    p=ROOT/"BY_CHECKPOINT.md"
    if not p.exists() or p.read_text(encoding="utf-8")!=text:
        p.write_text(text,encoding="utf-8",newline="\n")


if __name__=="__main__":
    emit()
