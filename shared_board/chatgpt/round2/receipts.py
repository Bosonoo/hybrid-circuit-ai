"""Public receipts for training and additional checks. Run without flags to audit.

Run --export only against the matching private experiment archive. No checkpoints,
saved states or operator inputs are read. Limit files to known experimental roles.
"""
import argparse
import csv
from io import StringIO
import json
from pathlib import Path
import os
import re

BASE = Path(__file__).resolve().parent
OUT = BASE/"checks"/"receipts"
TRAIN = set("""added additional arm as_of bank base batch blocked body_hash calibration
carried cases common connected device draw earlier elapsed ended eye_hash finished
front graph hold inputs kind last local log milestones model_hash model_parent
name pairs parameters params parent peak pool practice practice_checksum
practice_count previous restored resume retinal seconds seed source started state
state_per_session tag total trainable turns updates vocabulary widths""".split())
SESSIONS = ("Q1","Y1","Y1R","Z1","Z1u","Z1R","Z1Ru")
COMPLETED = set("""A1 A1u CA1 CA1D CA1O CA1Q CA1R CP1 CW1 CW1O CW1R
D1 D1R DW1 DW1R E1 F1 F1R FP1 H1 H1R I1R J1 J1R J2 J2R L1 L1R M1 M1R
O1 O1R P1 P1R PW1 Q1 Q1R R1 R1R R1Ru R1u V2 V2u W1 W1R Y1 Y1R Z1 Z1R Z1Ru Z1u K2 CP1R PW1R BN1A BN1B""".split())
VALID = r"[A-Za-z0-9_]+[.]json"
LONG = {"body_hash","eye_hash","model_parent","model_hash"}


def check_value(data,key=""):
    if isinstance(data,dict):
        for k,v in data.items():
            assert re.fullmatch("[A-Za-z0-9_. -]+",k) and k!="device",k
            check_value(v,k)
    elif isinstance(data,list):
        for item in data:
            check_value(item,key)
    elif isinstance(data,str):
        if re.fullmatch("[0-9a-f]{64}",data):
            assert key in LONG,key
        elif key in ("expected","actual","live","prior","table"):
            assert re.fullmatch(r"[A-Za-z0-9? ,.!_'\n-]{0,256}",data),key
        else:
            assert re.fullmatch(r"[a-zA-Z0-9_]{1,63}|\d{4}-\d\d-\d\d \d\d:\d\d:\d\d UTC",data),key
    else:
        assert data is None or isinstance(data,(float,int))


def save(original,category):
    assert re.fullmatch(VALID,original.name)
    data = json.loads(original.read_text(encoding="utf-8"))
    if category.startswith("fit"):
        assert set(data)<=TRAIN,sorted(set(data)-TRAIN)
        data.pop("device",None)
    if category.startswith("sleep"):
        for row in data["rows"]:
            # The I1 checksum is a digest of tensors. Keep the full value in
            # the same field as the subsequent readings.
            if "checksum" in row:
                assert "model_hash" not in row
                row["model_hash"] = row.pop("checksum")
    check_value(data)
    target = OUT/category/original.name
    content = json.dumps(data,ensure_ascii=True,sort_keys=True,allow_nan=False)+"\n"
    target.parent.mkdir(exist_ok=True,parents=True)
    if target.is_file():
        assert target.read_text(encoding="utf-8")==content,target.name
    else:
        target.write_text(content,encoding="utf-8",newline="\n")


def export(root):
    for source,kind in ((root,"fit"),(root/"exact","fit_repeat")):
        for f in sorted(source.glob("*_train.json")):
            tag = f.name.split("_")[0]
            if tag in COMPLETED:
                save(f,kind)
    for source,kind in ((root,"sleep"),(root/"two_nights","sleep_final")):
        for f in sorted(source.glob("*_night[12].json")):
            assert re.fullmatch(r"(?:I1R?|N[12][A-Za-z]*|B1new|day)_[CG][123]_night[12].json",f.name)
            save(f,kind)
    for tag in SESSIONS:
        for arm in "CG":
            for seed in "123":
                save(root/f"{tag}_{arm}{seed}_sessions_result.json","sessions")
    for f in sorted(root.glob("PWN_PW1_*_result.json")):
        assert re.fullmatch(r"PWN_PW1_[CFGP][123]_result.json",f.name)
        save(f,"stopped")
    for f in sorted(root.glob("*_action_example.json")):
        if not any((BASE/"results").glob("*/"+f.name)):
            assert re.fullmatch(r"(?:E1(?:Rf?)?|I1R?)_[CG][123]_action_example.json",f.name)
            save(f,"examples")


def summary(data,source):
    def pick(*keys):
        return next((data[k] for k in keys if k in data),"")
    name = pick("name") or str(data["arm"])+str(data["seed"])
    assert name in source.name
    return (source.relative_to(OUT).as_posix(),name,pick("started"),
            pick("ended","finished","as_of"),pick("elapsed","seconds"),
            data["updates"],pick("batch"),pick("peak"),
            pick("total","parameters","params"),pick("trainable"),
            pick("state","state_per_session"),pick("previous"),
            pick("practice","practice_checksum","inputs"),
            len(pick("milestones","log")))


def stopped(data,file):
    # Replay the old fail-fast rule on the saved single-precision checks.
    path = BASE/"results"/"PWN"/file.name.replace("_result","_precise")
    precise = json.loads(path.read_text(encoding="utf-8"))
    assert data["meta"]==precise["meta"]
    assert data["cases"].keys()==precise["single"].keys()
    for side,v in data["cases"].items():
        other = precise["single"][side]
        assert other.keys()-v.keys()=={"shift"}
        assert all(value==other[k] for k,value in v.items())
        assert not any(a["above"] for a in other["shift"])


def stop_case():
    names = [a+s for s in "123" for a in "CFGP"]
    past = set(p.name.split("_")[2] for p in (OUT/"stopped").glob("*.json"))
    assert past==set(names[:7]) and names[7]=="P2"
    first = None
    for n in names:
        path = BASE/"results"/"PWN"/f"PWN_PW1_{n}_precise.json"
        panels = json.loads(path.read_text(encoding="utf-8"))["single"]
        for side in panels.values():
            for v in side["shift"]:
                assert not v["tokens"]
                if v["above"] and first is None:
                    first = (n,v["above"],v["elements"])
    assert first==("P2",12,272400),first


def verify(write=False):
    counts = {}
    buffer = StringIO(newline="")
    writer = csv.writer(buffer,lineterminator="\n")
    writer.writerow("receipt arm started_utc ended_utc seconds steps batch peak parameters trainable state previous practice_or_inputs loss_records".split())
    for f in sorted(OUT.glob("*/*.json")):
        assert re.fullmatch(VALID,f.name)
        kind = f.parent.name
        data = json.loads(f.read_text(encoding="utf-8"))
        check_value(data)
        counts[kind] = counts.get(kind,0)+1
        if kind=="stopped":
            stopped(data,f)
        if kind.startswith("fit"):
            assert set(data)<=TRAIN
            writer.writerow(summary(data,f))
    assert counts==dict(fit=423,fit_repeat=36,sleep=168,sleep_final=48,
                        sessions=42,stopped=7,examples=30),counts
    stop_case()
    csvfile = OUT/"training.csv"
    if write:
        csvfile.write_text(buffer.getvalue(),encoding="utf-8",newline="\n")
    assert csvfile.read_text(encoding="utf-8")==buffer.getvalue()
    print("Verified",sum(counts.values()),"records",counts)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--export",action="store_true")
    args = parser.parse_args()
    if args.export:
        export(Path(os.environ["CIRCUIT_WORK"]))
    verify(args.export)
