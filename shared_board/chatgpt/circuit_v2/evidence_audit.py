"""Account for private run records without copying the private tree.

The primary reporting pass identifies the inputs it used. This independent
pass walks the rest of the tree and uses an explicit allowlist for numbers.
It never reads checkpoints, accesses a live worker, or emits a raw message.
Run after report.py. Earlier versions of the manifest remain in Git history.
"""
import argparse
import csv
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
from hashlib import sha256
from io import StringIO
import json
import math
from pathlib import Path
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from report import HERE,DATA

ROOT=DATA.resolve()
MET=HERE/"metrics"
SETTINGS=set(("seed batch n steps target lr rate seed_offset width height length layers hidden "
              "origin epochs epochs_per_stage hz dwell seconds updates tick interval age limit warm "
              "warmup stop decay wd clip norm beta beta1 beta2 dropout freeze scale penalty "
              "training train starts stop_at weight tokens threshold minimum maximum first last "
              "offset padding silent dark polarity classes channels rows bank rank memory share "
              "links leak mutable neurons size count added total pixels delay practice chunk "
              "exposure fit trials streams history replay phases steps_per_chunk delta eps vector "
              "proposals arm os_input guard applied momentum mix gain copies beta base_lr peak "
              "new_lr own_lr layer windows ticks pairs salt seed1 seed2 seed3 dim test split "
              "through from_step precision answers brief budgets samples reset max_ticks repeats "
              "shift allowed corrupt transfer ctrl os_input training speed noise observed "
              "at index gamma batch_size parameters trained tap caps beta stage sim active "
              "copy flatten detach old_weight stable tap rate episodes adaptive updates_per_block "
              "samples_per_tick times sessions horizon distance cooldown attempt trainable folds "
              "sharp coarse gaze vision stopping button contact start seed_train seed_test "
              "layout units warm training_examples original gap rest current shares monitored").split())
METRICS=set(("runs cases count seed n names seen exact matched score different same correct seconds "
             "loss steps dev last initial first loaded held_end exposures progress fit visits titles "
             "reading correct seen exact rejected errors history loss sum total steps elapsed held "
             "rank samples step p95 p99 p50 gap median max mean min error median_hold median_final "
             "seed time start reached press target true false ghost typed live stop trials size "
             "hold proposal proposed allow quiet ready refused approved drift compare retest ready "
             "got through wall correct_paint elapsed presses painted applied skipped raw done accepted "
             "rate panels proof updates rate elements total planned updates last reports verified "
             "passed success max_diff current all_four forbidden proposed actual positive controlled "
             "motion recompute stream_ticks freezes steady complete exact_name exact_colour "
             "permission questions refusals keys buttons loss penalty grad norm mixed forbidden "
             "replay planned steps train delays all phases same_predictions wait blocked wrong "
             "unsafe unsafe_presses wrong_field stalls races ignored exposed overlap lessons "
             "full mismatches recovered valid polarity starts points neutral changes control covers "
             "hits missed latency stalled task changed answer total exact correct_count match "
             "origins rounds fair failure sessions gate fit stale cancelled finish coverage "
             "visits recall familiar yes no previews labels shift tests trained answered "
             "earlier old new refused permission attempts tests marker elapsed timing training "
             "held_out yes intact acks correction remembered touches lines on off max move "
             "distance length jerk bell leap median_arrival mean_overshoot median_hold velocity "
             "temperature kept records prompts visits issue letters drawings known prefix "
             "dialogue exact unknown on_path all within required episode zero raw_actions "
             "any_press all_four permission proof false_signal false_write saved attempted "
             "manual pending forbidden reasons read codeword none cost charge training "
             "recalled ends accepted warm failed singles changed updates replay exact "
             "starts pairs paused rows answers full correct valid exact first "
             "delay use trials n seconds rate branch gain max_gap roles "
             "training_seconds peak_bytes usd bytes documents tokens answer_bytes "
             "case_count pending memory phase final first last correct_actions revision "
             "value combined gain hits held blocked rate shift sizes played absolute "
             "refused wrong early stop_at enrolled dry_seconds visited correct changed checked "
             "shapes blank ignored accepted recall mean_hold positive negative").split())
SECTIONS={"config","configurations","thresholds","training","settings","timing","summary","reference",
          "scores","totals","check","proof","aggregate","metrics","positive","negative","results","plan",
          "teacher","development","safety","hold","learned","fixed","device","legacy","control",
          "original","contacts","counts","evidence","outcome","fresh","handoff","baseline"}
VALUES=set(("cpu cuda bf16 fp32 train practice held blind development dev test fresh prepared dummy "
            "original revised control fixed raw full base old new learned teacher ghost trace idle "
            "normal none clean light dark replay restored quiet noisy small medium large rail "
            "rivet bind pool echocharge parallel crossbar solo duet chorus pagebase mingle "
            "pad cadenza stanza drain continuous resgru gru maximum mixed body vision").split())
CLOUD_PRIVATE={"binding","ready","connection","bill","closed","order","online","identity"}
PREREG=re.compile(r"(?:v2|quiet|sensor|smoke|seed|check|probe|body|cache|plan|letters|practice)[a-z0-9_]+$",re.I)


def sign(b):
    return sha256(b).hexdigest()


def family(path):
    a=path.parts[0]
    if a.startswith("v2workspace"):
        return "worker"
    if a.startswith("v2pack"):
        return "pack"
    if a.startswith("v2books"):
        return "books"
    return "settings" if path.stem=="settings" else "local"


def excluded(path):
    name=path.stem
    if family(path)=="worker":
        if name in CLOUD_PRIVATE:
            return "rental access or account"
        if name.endswith(("dry","final","validated","release")):
            return "storage audit"
        if name.startswith(("lab","edition")) or name in {"longlesson","transporter"}:
            return "transfer receipt"
        if len(path.parts)>2 and "proof" not in name:
            return "checkpoint transport"
    if family(path)=="books":
        if name.startswith(("shelf","novelty")) or name in {"craft","long","alphabet","bytes","shortrequest","writers","modernfiction"}:
            return "text or tokenizer"
    return ""


def key(path):
    # Do not send personal directories, worker names, hidden locations or
    # potentially identifying foreign filenames to the public inventory.
    name=path.parts[0]
    if family(path)=="worker":
        name="worker"
    elif family(path)=="books":
        name="books"
    elif not PREREG.fullmatch(name):
        name="other"
    if not re.fullmatch("[a-zA-Z][a-zA-Z0-9_.-]{0,70}",name):
        name="other"
    leaf=path.stem
    if not re.fullmatch("[a-zA-Z0-9_.-]{1,68}",leaf) or excluded(path):
        leaf="private"
    if name=="other":
        leaf="private"
    return name,leaf,sign(path.as_posix().encode())[:16]


def disposition(path,doc):
    a=family(path)
    name=path.stem
    if name=="settings":
        return "configuration"
    if a=="pack":
        return "reproduction package"
    if name=="manifest":
        return "input fingerprint"
    if a=="books" and type(doc)==dict and "tokens" in doc and "documents" in doc:
        return "practice counts"
    if name.startswith("partial") or type(doc)==dict and doc.get("stopped"):
        return "incomplete fit"
    if type(doc)==dict and "plan" in doc and "progress" in doc:
        return "fit and progress"
    if name in {"steps","progress","history","segment","fit","retry"}:
        return "training trace"
    if name in {"control","gructrl","resctrl"} and a=="worker":
        return "hardware fixture"
    if name.startswith("checks_"):
        return "diagnostic response"
    if name in {"events","examples","traces","ghost","workspace","trajectory","frames","graph","echo"}:
        return "simulator trace"
    if name.startswith(("questions","scope","north","duty","witness","request","prob","vellum",
                        "fireside","spell","afterword","inlay","twin","paths_")):
        return "question or response panel"
    if name in {"practice","lessons","exposure","letters","panel","fixtures","fixture","plan","setup"}:
        return "lesson or test material"
    return "auxiliary record"


def compact(doc,fields=METRICS):
    out={}
    def add(obj,prefix="",depth=0):
        if not isinstance(obj,dict) or depth>3:
            return
        for k in sorted(obj):
            v=obj[k]
            if k in SECTIONS and type(v)==dict:
                add(v,prefix+k+".",depth+1)
            elif k in fields:
                if type(v)==bool or type(v) in (int,float) and math.isfinite(v) and abs(v)<1.e14:
                    out[prefix+k]=v
                elif fields is SETTINGS and type(v)==str and v in VALUES:
                    out[prefix+k]=v
                elif fields is SETTINGS and k in {"shares","steps","thresholds","seeds"} and type(v)==list:
                    if 0<len(v)<=8 and all(type(t) in (float,int) and abs(t)<1.e9 for t in v):
                        out[prefix+k]=v
    add(doc)
    return out


def packet(path):
    group=family(path)
    name,tag,rid=key(path)
    f=DATA/path
    exclude=excluded(path)
    if f.is_symlink() or not f.resolve().is_relative_to(ROOT):
        raise ValueError("link")
    row=dict(group=group,run=name,record=tag,id=rid)
    if exclude:
        return {**row,"role":exclude,"state":"private"},None,None
    try:
        raw=f.read_bytes()
    except (PermissionError,FileNotFoundError):
        return {**row,"role":"in flight","state":"unavailable"},None,None
    size=len(raw)
    row.update(bytes=size,sha256=sign(raw))
    try:
        if path.suffix==".jsonl":
            docs=[json.loads(line) for line in raw.splitlines() if line.strip()]
            doc=docs[-1] if docs else {}
            row["lines"]=len(docs)
        else:
            doc=json.loads(raw)
    except (json.JSONDecodeError,UnicodeDecodeError):
        return {**row,"role":"invalid or incomplete","state":"unscored"},None,None
    role=disposition(path,doc)
    row["role"]=role
    info=compact(doc)
    settings=compact(doc,SETTINGS) if tag in ("settings","plan") else {}
    if isinstance(doc,dict):
        if isinstance(doc.get("plan"),dict):
            settings.update(compact(doc["plan"].get("config"),SETTINGS))
        if type(doc.get("progress"))==list:
            rows=doc["progress"]
            for phase in ("train","held","finished","restart"):
                seq=[m for m in rows if type(m)==dict and m.get("kind")==phase]
                if seq:
                    info.update({phase+"."+k:v for k,v in compact(seq[-1]).items()})
        for k in ("rows","cases","frames","results","ticks","streams","records","examples","tests","answers"):
            if type(doc.get(k)) in (list,dict):
                info["len."+k]=len(doc[k])
    if type(doc)==list:
        info["items"]=len(doc)
    if info and role=="configuration":
        info={k:v for k,v in info.items() if k not in settings}
    row["state"]="numbers" if settings or info else "digest only"
    return row,settings,info


def number_pack(row,v):
    return dict(run=row["run"],record=row["record"],id=row["id"],
                fields=json.dumps(v,sort_keys=True,separators=(",",":"),allow_nan=False))


def verified(source):
    row=source
    p=DATA/row[0]
    if not p.is_file() or p.is_symlink() or not p.resolve().is_relative_to(ROOT):
        return "missing"
    h=sha256()
    with p.open("rb") as f:
        while block:=f.read(2**20):
            h.update(block)
    return "confirmed" if h.hexdigest()==row[1] else "changed"


def indexed():
    catalog=(MET/"measurement_index.json").read_bytes().replace(b"\r\n",b"\n")
    chosen={}
    for name,entry in json.loads(catalog).items():
        assert re.fullmatch(r"source_digests(?:_[0-9]+)?[.]json",name)
        raw=(MET/name).read_bytes().replace(b"\r\n",b"\n")
        assert sign(raw)==entry["sha256"]
        block=json.loads(raw)
        assert len(block)==entry["count"] and not chosen.keys()&block.keys()
        assert all(not Path(k).is_absolute() and ".." not in Path(k).parts for k in block)
        chosen.update(block)
    return chosen,sign(catalog)


def encode(rows):
    f=StringIO(newline="")
    fields=list(dict.fromkeys(k for d in rows for k in d))
    w=csv.DictWriter(f,fieldnames=fields,lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    data=f.getvalue().encode("utf8")
    if len(data)<=875000:
        yield data
    else:
        if len(rows)<2:
            raise ValueError("large row")
        yield from encode(rows[:len(rows)//2])
        yield from encode(rows[len(rows)//2:])


def table_blocks(name,rows):
    # Keep both existing inventory volumes even after promotion moves
    # thousands of readings to primary tables. Refresh both in full.
    if name=="inventory" and len(rows)>1:
        mid=len(rows)//2
        yield from encode(rows[:mid])
        yield from encode(rows[mid:])
    else:
        yield from encode(rows)


def inventory(deep=False):
    measured,marker=indexed()
    paths=sorted(p.relative_to(DATA) for p in DATA.rglob("*.json*")
                 if p.suffix in {".json",".jsonl"} and p.is_file())
    snapshot=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    present={x.as_posix() for x in paths}
    assert len(present)==len(paths)
    # Additional hashed inputs may have a private, non-JSON suffix.
    # Keep the original JSON denominator and distinguish absent JSON.
    outside={k for k in measured if Path(k).suffix not in (".json",".jsonl")}
    unseen=measured.keys()-present-outside
    extra=[p for p in paths if p.as_posix() not in measured]
    print(snapshot,len(paths),"records",len(measured),"primary",len(extra),"extra",flush=True)
    docs=[]
    details=[]
    configs=[]
    used=set(measured.values())
    primary=set(used)
    controls=Counter()
    with ThreadPoolExecutor(max_workers=3) as pool:
        for item,settings,metrics in pool.map(packet,extra):
            sha=item.get("sha256")
            if sha:
                if sha in used:
                    item["state"]="same as primary" if sha in primary else "same as supplemental"
                else:
                    if settings:
                        configs.append(number_pack(item,settings))
                    if metrics:
                        details.append(number_pack(item,metrics))
                used.add(sha)
            docs.append(item)
            controls[(item["group"],item["role"],item["state"])]+=1
        print(len(configs),"settings",len(details),"summaries",Counter(d["state"] for d in docs),flush=True)
        if deep:
            checked=Counter(pool.map(verified,measured.items()))
            print("primary digests",checked,flush=True)
        else:
            checked={"present":len(measured)-len(outside)-len(unseen),"missing":len(unseen),
                     "other_suffix_unchecked":len(outside)}
    assert marker==indexed()[1],"report changed during audit"
    assert len(docs)+len(measured)-len(outside)-len(unseen)==len(paths)
    assert len(set(x["id"] for x in docs))==len(docs)
    summaries=[dict(group=g,role=r,state=s,n=n) for (g,r,s),n in sorted(controls.items())]
    published={}
    for name,rows in [("inventory",docs),("settings",configs),("summaries",details),("categories",summaries)]:
        for no,blob in enumerate(table_blocks(name,rows),1):
            nm="evidence_"+name+("_"+str(no) if no>1 else "")+".csv"
            assert str(Path.home()).lower().encode() not in blob.lower() and b":\\" not in blob
            published[nm]=blob
    manifest=dict(utc=snapshot,files=len(paths),primary=len(measured),supplementary=len(extra),
                  primary_index=marker,primary_check=dict(checked),missing_primary=len(unseen),
                  outside_json=len(outside),
                  groups=dict(Counter(family(p) for p in extra)),dispositions=dict(Counter(x["state"] for x in docs)),
                  tables={k:sign(v) for k,v in published.items()})
    for name,blob in published.items():
        (MET/name).write_bytes(blob)
    (MET/"evidence_manifest.json").write_bytes((json.dumps(manifest,indent=1,sort_keys=True)+"\n").encode())
    return manifest


def verify():
    meta=json.loads((MET/"evidence_manifest.json").read_bytes())
    chosen,marker=indexed()
    assert meta["primary_index"]==marker and meta["primary"]==len(chosen)
    found=set()
    n=0
    refs=[]
    counts=Counter()
    candidates={p.name for p in MET.glob("evidence_*.csv") if
                re.fullmatch(r"evidence_(inventory|settings|summaries|categories)(_\d+)?\.csv",p.name)}
    assert candidates==set(meta["tables"]),"check for leftover audit tables"
    for name,digest in meta["tables"].items():
        assert re.fullmatch(r"evidence_[a-z_0-9]+\.csv",name)
        raw=(MET/name).read_bytes().replace(b"\r\n",b"\n")
        assert sign(raw)==digest
        for row in csv.DictReader(StringIO(raw.decode())):
            if "categories" in name:
                counts[(row["group"],row["role"],row["state"])]+=int(row["n"])
                n+=int(row["n"])
            elif "inventory" in name:
                assert row["id"] not in found
                found.add(row["id"])
                counts[(row["group"],row["role"],row["state"])]-=1
            else:
                refs.append(row["id"])
                json.loads(row["fields"])
    assert n==len(found)==meta["supplementary"]
    outside=sum(Path(k).suffix not in (".json",".jsonl") for k in chosen)
    assert outside==meta.get("outside_json",0)
    assert n+len(chosen)-outside-meta["missing_primary"]==meta["files"]
    assert set(refs)<=found and not any(counts.values())
    print(meta["files"],"records accounted for,",n,"supplemental,",len(refs),"numeric entries")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--build",action="store_true")
    cli.add_argument("--deep",action="store_true")
    options=cli.parse_args()
    if not __debug__:
        raise RuntimeError("enable assertions")
    if options.build:
        inventory(options.deep)
    verify()
