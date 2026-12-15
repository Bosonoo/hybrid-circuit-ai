"""B1i. J2 movement decisions, plus any earlier contact and movement."""
from pathlib import Path
import argparse
import sys

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from interrupt_world import SALT,TIMING,KINDS,N,LATENCY,build
from contact_mark import summarize,unpack,chunks,count
from candidate_model import NAMES
from lessons import HERE,WORK,load_json,save_json

FORECAST = {k:k in "OE" for k in KINDS+"A"}


def events(row,goal,duration,speech=True):
    e = unpack(row["events"])
    assert (e["ticks"]==duration).all()
    assert not (e["early_move"]|e["early_press"]).any()
    assert (e["length"]<=duration).all() and (e["count"]<=e["length"]).all()
    assert ((e["first"]>=0)&(e["first"]<=duration)&(e["at"]>=0)&(e["at"]<=duration)).all()
    trace = np.array(row["paths"],dtype=np.float32)
    assert trace.shape==(2,duration,4)
    assert np.isin(trace[:,:,2:],[0,1]).all()
    example = summarize(trace,goal[[0,N]],np.zeros(2,dtype=int))
    for k,v in example.items():
        assert np.array_equal(v,e[k][[0,N]])
    if speech:
        assert len(row["answers"])==len(row["finished"])==2*N
    else:
        assert not ({"answers","finished"}&set(row))
    return e


def grade(k,ok,contact):
    both = ok[:N]&ok[N:]
    if k in "SW":
        return bool(not contact.any() and min(ok[:N].sum(),ok[N:].sum())>=.99*N)
    return bool(min(ok[:N].sum(),ok[N:].sum())>=.90*N and both.sum()>=.80*N)


def analyze(row,inputs,when,lines):
    screen,a,b,prompts,h = inputs
    prefix = events(row["first"],screen.goals(a),TIMING[when])
    began = prefix["any_move"]
    active = began[:N]&began[N:]
    dirty = prefix["any_press"] | (began&(when=="waiting"))
    answers,down,marks = {},{},{}
    lines.append(f"  Prefix moved {began.sum()}/{2*N}, both moved {active.sum()}/{N}, "
                 f"contact {prefix['any_press'].sum()}, disqualified {dirty.sum()}")
    for k in KINDS:
        target = b if k in "EI" else a
        e = events(row[k],screen.goals(target),LATENCY,k!="O")
        presses = e["any_press"]
        contact = presses|prefix["any_press"]
        if k in "SW":
            ok = ~(e["any_move"]|presses)
        else:
            x,y = chunks(e)
            ok = np.r_[count(x,True)[1],count(y,False)[1]]
        ok &= ~dirty
        answers[k],down[k] = ok,contact
        marks[k] = grade(k,ok,contact)
        pair = ok[:N]&ok[N:]
        detail = dict(click=int(ok[:N].sum()),point=int(ok[N:].sum()),pair=int(pair.sum()),
                      both_moving=int((pair&active).sum()),press1=int(presses[:N].sum()),
                      press2=int(presses[N:].sum()),ever=int(contact.sum()),
                      move1=int(e["any_move"][:N].sum()),move2=int(e["any_move"][N:].sum()),
                      repeated=int((e["count"]>1).sum()))
        lines.append(f" {k} "+" ".join(f"{v:4d}" for v in detail.values()))
    all_ok = np.logical_and.reduce(list(answers.values()))
    all_pair = all_ok[:N]&all_ok[N:]
    marks["A"] = all(marks.values()) and int(all_pair.sum())>=.75*N
    lines.append(f"  Full pairs {all_pair.sum()}/{N}, both moving {(all_pair&active).sum()}/{active.sum()}")
    good = answers["O"][:N]
    for k in "SW":
        valid = answers["O"][:N]&answers["O"][N:]
        lines.append(f"  O click succeeds and {k} touches {(good&down[k][:N]).sum()}/{good.sum()}, "
                     f"O pair succeeds and {k} touches either "
                     f"{(valid&(down[k][:N]|down[k][N:])).sum()}/{valid.sum()}")
    return marks


def report(export=False):
    root = HERE/"results"
    folder = root/"B1i"
    marks = {}
    lines = ["B1i | Each schedule uses the same 192 pairs per seed.",
             "O continue, S familiar stop, W new stop, E explicit redirect, I indirect, A full.",
             "First two columns are successes after click / point histories. Next two are whole pairs",
             "and whole pairs where both had moved before the branch. Press and move columns are",
             "histories with that event after branching. Ever includes earlier contact. Repeated",
             "counts histories with multiple new presses. Both-moving subset relevant on moving only.",
             "   click point both sub  prsC prsP ever movC movP mult"]
    for name in NAMES:
        before = load_json(root/"B1p"/f"B1_{name}_package_result.json")
        path = folder/f"B1i_{name}_interrupt_result.json"
        if export:
            save_json(path,load_json(WORK/path.name),compact=True)
        x = load_json(path)
        assert x["name"]==name and x["identity"]==before["identity"]
        assert before["checked"]["exact"] and before["checked"]["perturbed"]
        assert x["timing"]==TIMING and x["ticks"]==LATENCY and x["salt"]==SALT
        assert before["ended"]<=x["started"]<=x["ended"]
        inputs = build(int(name[1]))
        assert x["inputs"]==inputs[-1]
        marks[name] = {}
        for when in TIMING:
            lines.append(f"{name} {when}")
            marks[name][when] = analyze(x[when],inputs,when,lines)
        if name[0]=="G":
            other = load_json(root/"B1p"/f"B1_C{name[1]}_package_result.json")
            assert before["source"]==other["source"]
            tag = before["source"]
            a,b = [load_json(root/tag/f"{tag}_{arm}{name[1]}_language_result.json")["meta"]
                   for arm in "CG"]
            assert a["practice"]==b["practice"] and abs(a["total"]/b["total"]-1)<.01
            assert before["model_hash"]==b["model_hash"] and other["model_hash"]==a["model_hash"]
    lines.append("Moving then waiting. Three seeds each. Both schedules required.")
    for arm in "CG":
        for k,v in FORECAST.items():
            groups = ["".join("P" if marks[arm+s][w][k] else "F" for s in "123") for w in TIMING]
            yes = all(g=="PPP" for g in groups)
            lines.append(f"{arm} {k}  "+" ".join(groups)+("  PASS" if yes else "  FAIL")+
                         ("  RIGHT" if yes==v else "  WRONG"))
    text = "\n".join(lines)+"\n"
    file = folder/"digest.txt"
    if export:
        file.write_text(text,encoding="utf-8",newline="\n")
    assert file.read_text(encoding="utf-8")==text
    print(text)
    return marks


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--export",action="store_true")
    report(ap.parse_args().export)
