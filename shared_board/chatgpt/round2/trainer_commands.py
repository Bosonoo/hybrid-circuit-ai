"""One explicit reproduction command for each fit receipt. This never runs a trainer."""
import argparse
import ast
import csv
from functools import lru_cache
import hashlib
from io import StringIO
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE/"checks"/"receipts"
RECIPE = {
    "L1":"train", "L1R":"rehearse", "P1":"places_fit", "P1R":"links_fit",
    "J1_hand":"handpractice @ --kind hand", "J1_joint":"handpractice @ --kind joint",
    "J1R_hand":"steadier @ --kind hand", "J1R_joint":"steadier @ --kind joint",
    "D1":"pen_practice", "D1R":"sketch_fit", "M1":"picture_fit", "M1R":"captions fit @",
    "E1":"eye_fit", "W1":"project_fit", "W1R":"polish_fit", "F1":"refer_fit",
    "F1R":"contrast_fit", "I1R":"mix_fit",
    "H1":"alias_fit @ --source I1R", "H1R":"direct_fit",
    "Q1":"social_fit @ --source H1R", "Q1R":"varied_fit @ --source Q1",
    "O1":"spatial_fit @ --source Q1R", "O1R":"position_fit @ --source O1",
    "Y1":"route_fit @ --source O1R", "Y1R":"modulate_fit @ --source O1R",
    "J2":"contact_fit @ --source Z1R", "J2R":"pressure_fit @ --source Z1R",
    "K2":"tap_fit @ --source J2R", "CA1":"cascade_fit", "CP1":"chain_pulse_fit",
    "CP1R":"answer_time_fit", "FP1":"fixed_signal_fit", "CW1":"word_fit",
    "CW1R":"word_repeat CW1R @", "CW1O":"word_repeat CW1O @",
    "DW1":"world_fit", "DW1R":"world_revision", "PW1":"pulse_world", "PW1R":"pulse_local",
    "BN1A":"binding_fit A@", "BN1B":"binding_fit B@",
}
for tag,script in (("A1","guest"),("V2","several"),("R1","reply"),("R1R","echo")):
    RECIPE[tag] = script+"_fit @ --source Q1R"
    RECIPE[tag+"u"] = RECIPE[tag]+" --blocked"
for tag,script in (("Z1","compose_fit"),("Z1R","compose_revision")):
    RECIPE[tag] = script+" @ --source Y1R"
    RECIPE[tag+"u"] = RECIPE[tag]+" --control"
VERSIONS = ("CA1D","CA1O","CA1Q","CA1R")
for tag in VERSIONS:
    RECIPE[tag] = "linger_fit "+tag+" @"


@lru_cache(None)
def syntax(file):
    text = (HERE/file).read_text(encoding="utf-8")
    options = set()
    for call in ast.walk(ast.parse(text)):
        if (isinstance(call,ast.Call) and isinstance(call.func,ast.Attribute)
                and call.func.attr=="add_argument" and isinstance(call.args[0],ast.Constant)):
            options.add(call.args[0].value)
    return options,hashlib.blake2b(text.encode(),digest_size=16).hexdigest()


def expand(row):
    fn,arm = row["receipt"],row["arm"]
    group,stem = fn.split("/")
    assert re.fullmatch("[CFGP][123]",arm)
    suffix = "_"+arm+"_train.json"
    assert group in {"fit","fit_repeat"} and stem.endswith(suffix)
    tag = stem[:-len(suffix)]
    recipe = RECIPE[tag]
    if group=="fit_repeat":
        assert tag in VERSIONS
        recipe = "seeded_fit "+tag+" @"
    if "@" not in recipe:
        recipe += " @"
    device = "cpu" if tag in ("J1R_hand","CA1") else "cuda"
    name,*args = recipe.replace("@",arm).split()
    script = name+".py"
    params,blake = syntax(script)
    args += ["--device",device]
    assert all(s in params for s in args if s.startswith("--")),(fn,args,params)
    receipt = json.loads((ROOT/fn).read_text(encoding="utf-8"))
    if "--source" in args and row["previous"]:
        assert row["previous"]==args[args.index("--source")+1]
    if "blocked" in receipt:
        assert receipt["blocked"]==("--blocked" in args)
    if "graph" in receipt:
        assert receipt["graph"] and device=="cuda"
    line = "python -I -B -u "+script+" "+" ".join(args)
    return [fn,tag,arm,arm[-1],row["steps"],script,blake,line]


def build(export):
    with (ROOT/"training.csv").open(encoding="utf-8",newline="") as f:
        rows = list(csv.DictReader(f))
    out = StringIO()
    writer = csv.writer(out,lineterminator="\n")
    writer.writerow(["receipt","stage","arm","seed","steps","trainer","source_blake2b_16","fit_command"])
    seen = set()
    for row in rows:
        entry = expand(row)
        assert entry[0] not in seen
        seen.add(entry[0])
        writer.writerow(entry)
    assert seen=={p.relative_to(ROOT).as_posix() for p in ROOT.glob("fit*/*_train.json")}
    path = ROOT/"commands.csv"
    if export:
        path.write_text(out.getvalue(),encoding="utf-8",newline="\n")
    assert path.read_text(encoding="utf-8")==out.getvalue()
    print(len(seen),"commands with verified source files and option names")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--export",action="store_true")
    build(p.parse_args().export)
