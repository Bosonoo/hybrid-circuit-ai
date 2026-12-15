"""B1. Collect paired practice counts, state sizes and available ancestry.

Check published summaries only. No new hash is inferred for the early
steps which did not record one. From I1 onward verify the stored
parent-model fingerprints as well as training-input checksums.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import HERE,load_json

ROOT = HERE/"results"
EARLY = ("L1","L1R","J1R","M1","E1","M1R","W1","W1R","F1","F1R","I1","I1R","H1","H1R","Q1","Q1R")
LATER = ("O1","Y1","Z1","J2")


def public(tag,name,part="",folder=None):
    stem = f"{tag}_{name}"+("_"+part if part else "")
    return load_json(ROOT/(folder or tag)/f"{stem}_result.json")


def phase(tag,name):
    if tag in ("L1","L1R"):
        r = public(tag,name)
        assert r["run"]==name
        return dict(total=r["parameters"],state=r["state"],practice=r["practice_checksum"])
    if tag=="J1R":
        w = public(tag,name,"world")
        assert w["joint"]["meta"]["common"]==w["hand"]["meta"]["practice"]
        return w["joint"]["meta"]
    if tag=="E1":
        return public(tag,name)["meta"]
    r = public(tag,name,"language")["meta"]
    if tag in ("H1","H1R"):
        z = public(tag,name,"integrity")
        assert all(z[k]==r[k] for k in ("practice","name","model_parent"))
        r["model_hash"] = z["model_hash"]
    return r


def stages(source):
    result = list(EARLY)
    if source in result:
        return result[:result.index(source)+1]
    for name in LATER:
        result.append(name)
        if source==name:
            break
        if (ROOT/(name+"R")/"digest.txt").is_file():
            if name in ("Y1","Z1","J2"):
                # Y1R starts at O1R. Z1R at Y1R. J2R at Z1R.
                # Neither first attempt is an ancestor of its replacement.
                result.pop()
            result.append(name+"R")
        if source==name+"R":
            break
    assert result[-1]==source
    return result


def verify(source):
    lines = ["B1 | Practice checksums and ancestry of every participant.",
             "Params include frozen weights. Active is reported where recorded.",
             "L1R resumes at pre-fact L1. J1R starts from L1R. Both M1 and M1R start from J1R.",
             "E1 derives from M1. I1 takes the unchanged E1R eye and the F1R model.",
             "Hashes for identities of parent weights begin at I1. Prior checksums are of practice.",
             "Y1R repeats from O1R, Z1R from Y1R and J2R from Z1R. See HISTORY.md for earlier attempts.",
             "Phase  seed   practice                      C full   G full  C active G active C state G state"]
    prior = {}
    both = {}
    sequence = stages(source)
    for tag in sequence:
        for s in "123":
            key = tag,s
            c,g = (phase(tag,arm+s) for arm in "CG")
            assert c["practice"]==g["practice"] and len(c["practice"])>=20
            assert abs(c["total"]/g["total"]-1.)<.01
            assert c.get("updates")==g.get("updates")
            if "trainable" in c:
                if not c["trainable"]:
                    assert not g["trainable"] and tag=="I1"
                else:
                    assert abs(c["trainable"]/g["trainable"]-1.)<.01
            for arm,m in (("C",c),("G",g)):
                name = arm+s
                assert m.get("name",name)==name
                if tag=="I1":
                    assert m["front"]==prior[name]["practice"]==m["practice"]
                    assert m["base"]=="F1R" and m["retinal"]==both["E1",s][arm=="G"]["practice"]
                    assert m["bank"]==both["E1",s][arm=="G"]["bank"]
                if tag in ("F1","F1R") or EARLY.index("I1")<sequence.index(tag):
                    assert m["parent"]==prior[name]["practice"]
                if tag=="F1R":
                    assert m["restored"]==both["W1R",s][arm=="G"]["practice"]
                if EARLY.index("I1")<sequence.index(tag):
                    assert (m["base"] if tag=="I1R" else m["previous"])==sequence[sequence.index(tag)-1]
                    assert m["model_parent"]==prior[name]["model_hash"]
                    assert m["ended"]>=m["started"]
                    if "ended" in prior[name]:
                        assert prior[name]["ended"]<=m["started"]
                if "model_hash" in m:
                    assert len(m["model_hash"])==64
                prior[name] = m
            both[key] = c,g
            line = f"{tag:6}   {s}    {c['practice']:25}    "
            for k in ("total","trainable","state"):
                line += " ".join(f"{str(m.get(k,'-')):>8}" for m in (c,g))+" "
            lines.append(line.rstrip())
    return lines,prior
