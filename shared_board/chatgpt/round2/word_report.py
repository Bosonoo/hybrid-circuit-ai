"""CW1. Recover text, all individual answers, changes and state exchanges."""
import argparse
import sys
import hashlib
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import HERE,WORK,load_json,save_json
from word_trials import episodes,verify,fingerprints,REPEAT,PANELS
from word_fit import STEPS,NAMES
from word_voltage import ARMS,make
from cascade_fit import PEAK,BATCH,digest


def grade(x,seed,p,plastic,draw=episodes):
    width = 2 if p=="S" else 4
    def decode(text):
        assert len(text)==REPEAT*width and set(text)<=set("0123")
        return np.array(list(text),np.int64).reshape(-1,width)
    r = x[p]
    trials = draw(seed,p)
    h = hashlib.blake2b(digest_size=12)
    for a in trials:
        fingerprints(h,a,p)
    assert h.hexdigest()==r["inputs"]
    gold = np.concatenate([a.y for a in trials])
    assert np.array_equal(decode(r["gold"]),gold)
    y = decode(r["answer"]["full"])
    hits = y==gold
    z = dict(known=int(hits[:,:-1].sum()),unknown=int(hits[:,-1].sum()),
             whole=int(hits.all(1).sum()),changed=None,preserved=None,stale=None)
    if p in ("S","D"):
        return z
    who = np.concatenate([a.changed for a in trials])
    prev = np.concatenate([a.stale for a in trials])
    rows = np.arange(len(y))
    assert (gold[rows,who]!=prev).all()
    z.update(changed=int(hits[rows,who].sum()),stale=int((y[rows,who]==prev).sum()))
    z["preserved"] = z["known"]-z["changed"]
    if p=="U":
        ix = np.concatenate([a.order[:,0] for a in trials])
        first = decode(x["C"]["answer"]["full"])
        assert (first[rows,ix]==y[rows,ix]).all()
    if p in ("C","A"):
        other = x["A" if p=="C" else "C"]
        alternate = decode(other["gold"])
        assert np.all(alternate[:,:3]!=gold[:,:3])
        assert other["answer"]["full"]==r["answer"]["whole"]
        assert ("links" in r["answer"])==plastic
        if not plastic:
            assert r["answer"]["nodes"]==r["answer"]["whole"]
        for k in ("nodes","entire")+(("links",) if plastic else ()):
            q = decode(r["answer"]["whole" if k=="entire" else k])
            z[k] = [int((q[:,:3]==alternate[:,:3]).sum()),int((q[:,:3]==gold[:,:3]).sum()),
                    int((q[:,3]==3).sum())]
    return z


def at(n,rate,multiple=1):
    return 100*n>=rate*REPEAT*multiple


def decision(all_runs,n):
    x = all_runs[n]
    def basic(p):
        r = x[p]
        return at(r["known"],90,1 if p=="S" else 3) and at(r["unknown"],80)
    def continuity(p):
        r = x[p]
        return (basic(p) and at(r["whole"],70) and at(r["changed"],90) and
                at(r["preserved"],90,2) and at(-r["stale"],-5))
    d = dict(S=basic("S"),D=basic("D") and at(x["D"]["whole"],70))
    d.update({p:continuity(p) for p in "CWTU"})
    if n[0] in "CP":
        def transferred(p):
            follow,kept,quiet = x[p]["links"]
            return at(follow,75,3) and at(x[p]["known"]-kept,50,3) and at(quiet,80)
        d["A"] = d["C"] and continuity("A") and transferred("C") and transferred("A")
        d["L"] = d["A"] and at(x["C"]["whole"]-all_runs["F"+n[1]]["C"]["whole"],15)
    d["G"] = all(d[p] for p in "CDWU") and all(
        at(x[p]["whole"]-all_runs[k+n[1]][p]["whole"],10) for p in "CW"
        for k in ARMS if k!=n[0])
    return d


def show(n):
    return "-" if n is None else str(n)


def report(export=False,tag="CW1",factory=make,steps=STEPS,draw=episodes,validate=verify):
    validate()
    folder = HERE/"results"/tag
    by,meta = {},{}
    lines = [tag+" | One word at a time. Three people, plus someone never mentioned.",
             "S one fact. D three. C corrected. W new wording. T silent gap. U consecutive. A rotated.",
             "Known /1152 (/384 on S), unknown /384, all right /384,",
             "changed /384, preserved /768, obsolete /384. Learned and temporary numbers.",
             "Run Test Known  New  All Edit Kept Old   Parameters  State"]
    pairs = ["","Exchange before the question. C > A and A > C. Donor and original /1152, unknown /384.",
             "Run Test    nodes          histories      everything"]
    for n in NAMES:
        path = f"{tag}_{n}_result.json"
        obj = load_json((WORK if export else folder)/path)
        m = meta[n] = obj["meta"]
        seed = int(n[1])
        assert (m["tag"],m["name"],m["updates"],m["batch"],m["peak"])==(tag,n,steps,BATCH,PEAK)
        net = factory(n[0],seed)
        if tag=="CW1":
            from pulse_lock import check as initial
            assert initial(tag)[n]["second"]==m["model_parent"]
        else:
            assert digest(net.state_dict())==m["model_parent"]
        assert m["total"]==sum(v.numel() for v in net.parameters())
        assert m["state"]==sum(v.numel() for v in net.zero(net.answer.weight[:1]) if v is not None)
        by[n] = {}
        for p in PANELS:
            a = grade(obj["panels"],seed,p,n[0] in "CP",draw)
            by[n][p] = a
            lines.append(n+"   "+p+"  "+" ".join("%4s"%show(a[k]) for k in
                    ("known","unknown","whole","changed","preserved","stale"))+
                    "      %6d   %5d"%(m["total"],m["state"]))
            if p in ("C","A"):
                pairs.append(n+"   "+p+"    "+" ".join("%4s %4s %3s"%tuple(a.get(k,["-"]*3))
                                            for k in ("nodes","links","entire")))
        if export:
            save_json(folder/path,obj)
    for s in "123":
        c,f,g,t = [meta[k+s] for k in ARMS]
        assert len({meta[k+s]["inputs"] for k in ARMS})==1
        assert c["model_parent"]==f["model_parent"] and c["state"]==t["state"]
        assert all(abs(meta[k+s]["total"]/c["total"]-1)<.02 for k in ARMS)
        assert len({meta[k+s]["model_hash"] for k in ARMS})==len(ARMS)
    lines.extend(pairs)
    lines.extend(["","A donor follows. L advantage over fixed. G ten-point comparison.",
                  "Known targets, unknown and whole groups required separately."])
    for k in ARMS:
        ds = [decision(by,k+s) for s in "123"]
        for i,d in enumerate(ds,1):
            lines.append(k+str(i)+" "+" ".join(p+("+" if v else "-") for p,v in d.items()))
        lines.append(k+" pass "+(" ".join(p for p in ds[0] if all(d[p] for d in ds)) or "none"))
    content = "\n".join(lines)+"\n"
    out = folder/"digest.txt"
    if export:
        out.write_text(content,encoding="utf-8",newline="\n")
    assert out.read_text(encoding="utf-8")==content
    print(content)
    return by


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--export",action="store_true")
    report(p.parse_args().export)
