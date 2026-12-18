"""Read-only. Print reproducible pending checks. Does not run jobs or open a tensor.

Names below refer only to local experiment directories. A full count is
evidence to inspect. It never means a threshold was met. Some old controls
are much less urgent than the current integrated case.
"""
from collections import Counter
from dataclasses import dataclass
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from status import ROOT,transitions,newest,stamp


@dataclass(frozen=True)
class Check:
    level: str
    name: str
    program: str
    asset: str
    extra: str
    required: str
    count: int

    def status(self):
        base=ROOT/self.name
        if base.is_symlink() or base.resolve().parent!=ROOT:
            return "unsafe",0
        if base.exists():
            found=sum(f.is_file() and not f.is_symlink() and f.stat().st_size>1
                      for f in base.glob(self.required))
            return ("inspect" if found==self.count else "check_process"),found
        pt=ROOT/self.asset
        present=pt.is_file() and not pt.is_symlink() and pt.with_suffix(".sha256").is_file()
        return ("pending" if present else "wait_for_parent"),0

    def command(self):
        flag="--resume" if self.asset.endswith("/interrupted.pt") else "--checkpoint"
        return f"& $py -I -B -u {self.program}.py --name {self.name} {flag} {self.asset} {self.extra}".strip()


def fitted(prefix,i,steps=250):
    return f"{prefix}{i}/u{steps:06d}.pt"


def visits(m,i,level="integration"):
    label=m+"full"+str(i)
    yield Check(level,label,"word_visit",fitted(m,i),"--split held --arm base --save","visit_*.json",3)
    yield Check(level,m+"fullre"+str(i),"word_visit",label+"/interrupted.pt","","replay.json",1)


def plan():
    for i in (1,2,3):
        yield Check("timing","v2clockplain"+str(i),"tensor_clock",fitted("v2pigment",i),
                    "--mode plain --ticks 3000 --verify","validation.json",1)
    for i in (1,2,3):
        label="v2tintbase"+str(i)
        for arm in ("base","resume","grey","swapped"):
            name="v2tint"+arm+str(i)
            if arm=="resume":
                yield Check("tint",name,"tint",label+"/interrupted.pt","","replay.json",1)
            else:
                args="--arm "+arm+(" --save" if arm=="base" else "")
                yield Check("tint",name,"tint",fitted("v2well",i),args,"tint_*.json",2)
    for arm in ("make","same","base","parent","swapped","jitter","duplicate","old"):
        for i in (2,1,3):
            if arm=="make":
                yield Check("wells","v2well"+str(i),"well",fitted("v2gamut",i),"","neighbours.json",1)
                continue
            label="v2well"+arm+str(i)
            if arm=="old":
                yield Check("wells",label,"hue_test",fitted("v2well",i),"--arm base","hue_*.json",2)
                continue
            extra="--arm "+("base" if arm in ("same","parent") else arm)
            if arm!="same":
                extra+=" --origins 12410137 12430139"
            yield Check("wells",label,"gamut_test",fitted("v2gamut" if arm=="parent" else "v2well",i),
                        extra,"gamut_*.json",2)
    for i in (1,2,3):
        yield Check("timing","v2clockgraph"+str(i),"tensor_clock",fitted("v2pigment",i),
                    "--mode graph --ticks 3000 --verify","validation.json",1)
    for i in (1,2,3):
        yield Check("postcard","v2pigment"+str(i),"ink_current",fitted("v2huer",i),"","subtraction.json",1)
        yield Check("gamut","v2gamut"+str(i),"fit_gamut",fitted("v2pigment",i),"","reflectance.json",1)
    for arm in ("base","resume","parent","swapped"):
        for i in (1,2,3):
            label="v2cardr"+arm+str(i)
            if arm=="resume":
                yield Check("postcard",label,"postcard",f"v2cardrbase{i}/interrupted.pt","","replay.json",1)
            else:
                m="v2huer" if arm=="parent" else "v2pigment"
                args="--arm "+("base" if arm=="parent" else arm)+(" --save" if arm=="base" else "")
                args+=" --origins 12110107 12130109"
                yield Check("postcard",label,"postcard",fitted(m,i),args,"postcard_*.json",2)
    for arm in ("base","swapped","erased","one","parent","jitter","duplicate","old"):
        for i in (1,2,3):
            label="v2gamut"+arm+str(i)
            if arm=="old":
                yield Check("gamut",label,"hue_test",fitted("v2gamut",i),"--arm base","hue_*.json",2)
            else:
                m="v2pigment" if arm=="parent" else "v2gamut"
                yield Check("gamut",label,"gamut_test",fitted(m,i),"--arm "+arm,"gamut_*.json",2)
    for arm in ("base","resume","grey","swapped"):
        for i in (1,2,3):
            label="v2card"+arm+str(i)
            if arm=="resume":
                yield Check("postcard",label,"postcard",f"v2cardbase{i}/interrupted.pt","","replay.json",1)
            else:
                args="--arm "+arm+(" --save" if arm=="base" else "")
                yield Check("postcard",label,"postcard",fitted("v2huer",i),args,"postcard_*.json",2)
    for i in (1,2,3):
        yield Check("palette","v2huer"+str(i),"hue_margin",fitted("v2hue",i),"","margin.json",1)
        yield Check("safety","v2easer"+str(i),"local_ease",fitted("v2tight",i),"","motion_fit.json",1)
        yield Check("safety","v2easerlate"+str(i),"late_drag",fitted("v2easer",i),"","late.json",1)
        yield Check("safety","v2easerhome"+str(i),"ease_test",fitted("v2easer",i),"","approach_*.json",2)
    for arm in ("base","same","swapped","erased","cut","wide"):
        for i in (1,2,3):
            model="v2hue" if arm=="same" else "v2huer"
            mode="base" if arm in ("wide","same") else arm
            args="--origins 11890099 11910101 --arm "+mode+(" --wide" if arm=="wide" else "")
            yield Check("palette","v2huer"+arm+str(i),"hue_test",fitted(model,i),args,"hue_*.json",2)
    for i in (1,2,3):
        yield Check("palette","v2hue"+str(i),"fit_hue",fitted("v2tight",i),"","pigment.json",1)
    for arm in ("base","swapped","erased","cut","prior"):
        for i in (1,2,3):
            model="v2tight" if arm=="prior" else "v2hue"
            yield Check("palette","v2hue"+arm+str(i),"hue_test",fitted(model,i),"--arm "+arm,"hue_*.json",2)
    for m in ("v2tight","v2easea"):
        yield Check("safety",m+"trace3","trace_late",fitted(m,3),"","late.json",1)
    for i in (3,1,2):
        for m in ("v2tight","v2easea"):
            yield Check("safety",m+"late"+str(i),"late_drag",fitted(m,i),"","late.json",1)
            yield Check("safety",m+"home"+str(i),"ease_test",fitted(m,i),"","approach_*.json",2)
            yield from visits(m,i)
            yield Check("safety",m+str(i)+"p","pardon",fitted(m,i),"","words_pardon_real.json",1)
    for arm in ("base","paired","frozen","cut","prior"):
        for i in (1,2,3):
            label="v2tight"+arm+str(i)
            parent="v2refocus" if arm=="prior" else "v2tight"
            args="--arm base" if arm=="paired" else "--arm "+arm+" --independent"
            yield Check("curves",label,"wave_test",fitted(parent,i),args,"bend_*.json",8)
    for arm in ("base","frozen","cut","prior"):
        for i in (1,2,3):
            label="v2wave"+arm+str(i)
            parent="v2refocus" if arm=="prior" else "v2wave"
            yield Check("curves",label,"wave_test",fitted(parent,i),"--arm "+arm,"bend_*.json",8)
    for i in (3,1,2):
        for m in ("v2unshade","v2affirm","v2refocus"):
            yield Check("safety",m+"late"+str(i),"late_drag",fitted(m,i),"","late.json",1)
    for arm in ("ind","feedback","cut","prior","pair"):
        for i in (1,2,3):
            label="v2refocus"+arm+str(i)
            parent="v2affirm" if arm=="prior" else "v2refocus"
            mode=arm if arm not in ("ind","pair") else "base"
            args="--arm "+mode+(" --independent" if arm!="pair" else "")
            yield Check("drawing",label,"draft_test",fitted(parent,i),args,"blank_*.json",8)
    for i in (1,2,3):
        yield Check("drawing","v2draftablank"+str(i),"draft_test",fitted("v2drafta",i),
                    "--arm base","blank_*.json",8)
        for m in ("v2affirm","v2axis","v2refocus"):
            yield from visits(m,i)
        for m in ("v2affirm","v2unshade","v2refocus"):
            yield Check("safety",m+str(i)+"p","pardon",fitted(m,i),"","words_pardon_real.json",1)
            yield Check("safety",m+"veil"+str(i),"veil",fitted(m,i),"","veil_*.json",4)
            yield Check("safety",m+str(i)+"e","word_eval",fitted(m,i),"","words_*.json",8)
        for m in ("v2refocus","v2affirm","v2axis"):
            yield Check("retention",m+"j"+str(i),"joint",fitted(m,i),
                        "--tests panel short --fresh","retention.json",1)
            yield Check("retention",m+"ink"+str(i),"ink_test",fitted(m,i),"","ink_*.json",4)
        for m in ("v2axis","v2briefr","v2bar","v2barr","v2brief","v2support"):
            yield Check("comparators",m+str(i)+"p","pardon",fitted(m,i),"","words_pardon_real.json",1)
            yield Check("comparators",m+str(i)+"e","word_eval",fitted(m,i),"","words_*.json",8)
            yield Check("comparators",m+"veil"+str(i),"veil",fitted(m,i),"","veil_*.json",4)
        for m in ("v2split","v2weave"):
            yield Check("comparators",m+"veil"+str(i),"veil",fitted(m,i),"","veil_*.json",4)
        yield Check("motor","v2coinp"+str(i),"motor_panel",fitted("v2coin",i,32),"","panel_*.json",6)
        yield Check("motor","v2risem"+str(i),"motor_panel",fitted("v2rise",i),"","panel_*.json",6)
        yield Check("motor","v2joinp"+str(i),"motor_panel",fitted("v2join",i,32),
                    "--origins 7510039 --tests full extra fresh","panel_*.json",4)


def main(a):
    if not ROOT.is_dir():
        raise SystemExit("Set CIRCUIT_V2_HOME to the private result directory first.")
    print("Read only. Do not duplicate a process or overwrite partial work. No paid resources.")
    if a.verify:
        for prefix in ("v2axis","v2affirm","v2drafta","v2refocus","v2wave","v2tight","v2easea","v2hue","v2easer","v2huer","v2pigment","v2gamut","v2well"):
            for i in (1,2,3):
                parent=prefix+str(i)
                pt=transitions(ROOT/parent,True)
                print("verified" if pt else "MISSING or invalid",pt or parent)
    unique=set()
    reports=Counter()
    display=0
    for check in plan():
        assert check.name not in unique
        unique.add(check.name)
        if a.group and check.level not in a.group:
            continue
        state,count=check.status()
        reports[state]+=1
        if state=="check_process":
            print("check process",check.name,f"{count}/{check.count}",stamp(newest(ROOT/check.name)))
        if state=="inspect" and a.all:
            print("inspect results",check.name,check.required)
        if state=="pending" and display<a.limit:
            print(check.command())
            display+=1
        if state in ("unsafe","wait_for_parent") and a.all:
            print(state,check.name)
    print(dict(reports))
    print("These are file counts only. Check JSON scores, safety failures and source digests before drawing conclusions.")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--group",nargs="+",choices=sorted(set(r.level for r in plan())))
    cli.add_argument("--limit",type=int,default=12)
    cli.add_argument("--all",action="store_true")
    cli.add_argument("--verify",action="store_true")
    main(cli.parse_args())
