"""F1. Whole replies, tied histories, memory and previous skills."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import HERE,WORK,load_json,save_json
import project_report as project
from joint_report import pct

PRED = dict(C=dict(P=True,B=False,D=False,V=True,S=True,L=False,T=True,R=False),
            G=dict(P=True,B=False,D=True,V=False,S=True,L=False,T=True,R=False))


def paired(x):
    return (min(pct(x,k) for k in ("correction","repeat"))>=85 and
            min(pct(x,k) for k in ("changed","other"))>=90 and
            200*x["pairs"]/x["n"]>=70)


def short(x):
    return (min(x[f"held{j}"]["score"] for j in range(3))>=85 and
            min(x[f"made{j}"]["score"] for j in range(3))>=60 and x["newest"]["score"]>=90 and
            x["newest"]["prior"]<=5 and x["kept"]["score"]>=90 and x["unknown"]["score"]>=80 and
            x["unknown"]["invented"]<=10 and x["erase"]["score"]<=5)


def long(x):
    return (x["known"]>=85 and x["newest"]>=90 and x["stale"]<=5 and x["kept"]>=90
            and x["unknown"]>=80 and x["all8"]>=64)


def cuts(a,b):
    return [a[k]-b[k] for k in ("M2","M2_paired","T1")]


def flags(f,q,s,t,prior,retained):
    z = {k:paired(f[k]) for k in "PBD"}
    z["V"] = z["P"] and pct(f["V"],"both")>=70 and pct(f["P"],"both")-pct(f["V"],"original")>=50
    z["S"] = short(q["short"])
    z["L"] = long(s["familiar"]) and long(q["fresh"])
    chat = s["chat"]
    z["T"] = (min(cuts(chat,prior))>=-3 and
              all(chat[k]>=max(50,3*chat[k+"_ctrl"]) for k in ("M2","T1")))
    z["R"] = retained and min(t)>=-5
    return z


def report(export=False,prefix="F1",expected=PRED,steps=4800,base="W1R",parent=None):
    # Reuse the exact old W1 measurements for retention. No old predictions in this file.
    project.verify(export,prefix,{},steps)
    folder = HERE/"results"/prefix
    def get(name,stage,source=prefix):
        f = f"{source}_{name}_{stage}_result.json"
        if source==prefix and export:
            save_json(folder/f,load_json(WORK/f))
        return load_json(folder.parent/source/f)
    lines = [prefix+" | Which item should an unnamed correction change? Exact sentences, including punctuation.",
             "224 pairs per panel per seed. 448 histories differ only in the question just before the correction.",
             "P familiar. B held forms. D 24 interruptions. V swaps just the main feedback state before the correction.",
             "V answers scored on donor after the swap. Transfer decision uses only the immediate two answers.",
             "Pairs need acknowledgement, repeat and both later answers correct in both histories.",
             "Complete7 includes both initial acknowledgements and the question setting up the correction."]
    data,decision = {},{}
    for name in project.ORDER:
        f,m,s,w,b,r = [get(name,k) for k in ("follow","memory","language","sessions","pictures","retention")]
        old = get(name,"language",base)
        past = get(name,"sessions",base)
        o = load_json(folder.parent/"L1R"/f"L1R_{name}_result.json")["talk"]
        source = get(name,"language",parent) if parent else old
        assert f["meta"]["parent"]==source["meta"]["practice"]
        assert old["meta"]==past["meta"] and past["panels"]==w["panels"]
        assert f["meta"]==m["meta"]==s["meta"] and f["name"]==m["name"]==name
        for k in "PBDV":
            v = f[k]
            assert v["n"]==448 and 0<=v["pairs"]*2<=v["last4"]<=v["both"]<=448
        assert all(v["n"]==512 for v in m["short"].values())
        speech = s["speech"]
        assert all(q["n"]==128 for q in (speech["familiar"],speech["blind"],m["old_both"],m["fresh"]))
        assert name[0]=="C" or f["panels"]==data["C"+name[1]][0]["panels"]
        e = folder/f"{name}_follow_first.json"
        if export:
            save_json(e,load_json(WORK/f"{prefix}_{name}_follow_examples.json"))
        first = load_json(e)
        for k in "PBDV":
            aa,bb = first[k]
            assert len(aa)==len(bb)==7 and [i for i,(x,y) in enumerate(zip(aa,bb)) if x[0]!=y[0]]==[2]
        assert all(a[:3]==b[:3] for a,b in zip(first["P"],first["V"]))
        pw = [pct(w[k],"both")-pct(past[k],"both") for k in ("D","C_yes","C_no")]
        delta = project.retain(folder,name,r["earlier"],speech,b)
        kept = project.grade(w,speech,b,delta)["R"]
        before = old["speech"]["chat"]
        decision[name] = flags(f,m,speech,pw,before,kept)
        data[name] = (f,m,speech,pw,before,o)
    lines.append("\nRun   panel   anchor   ack   repeat   changed   other   both   all4   pairs   complete7   no_ink   V_original")
    for name,(f,*_) in data.items():
        for k in "PBDV":
            x = f[k]
            orig = str(x.get("original",""))
            lines.append(f"{name}      {k}       {x['anchor']:4d}  {x['correction']:4d}    {x['repeat']:4d}      "
                         f"{x['changed']:4d}    {x['other']:4d}   {x['both']:4d}   {x['last4']:4d}    "
                         f"{x['pairs']:4d}        {x['complete7']:4d}     {x['no_ink']:4d}      {orig}".rstrip())
    lines.append("\nShort facts. 512 each, in %. Held 0 1 2 6 12 gaps, invented 0 1 2, latest stale kept decline invented-in-error erase")
    for name,(_,m,*_) in data.items():
        x = m["short"]
        items = [x["held"+str(t)]["score"] for t in (0,1,2,6,12)]
        items += [x["made"+str(t)]["score"] for t in (0,1,2)]
        items += [x["newest"]["score"],x["newest"]["prior"],x["kept"]["score"],
                  x["unknown"]["score"],x["unknown"]["invented"],x["erase"]["score"]]
        lines.append(name+"  "+" ".join(f"{v:6.2f}" for v in items))
    lines.append("\nLong sessions. Prior Q = old held questions. Prior both = old changed statements and questions. Fresh changes both.")
    lines.append("Run         panel   all8 exact8 /128   known  newest stale    kept decline  exact (%)")
    for name,(_,m,s,*_) in data.items():
        for tag,x in [("familiar",s["familiar"]),("prior Q",s["blind"]),("prior both",m["old_both"]),("fresh",m["fresh"])]:
            lines.append(f"{name}     {tag:>10s}    {x['all8']:3d}    {x['exact8']:3d}       "+
                         " ".join(f"{x[k]:6.2f}" for k in ("known","newest","stale","kept","unknown","exact")))
    lines.append("\nEarlier talk. M2, T1, T1 control, exact reference M2 (%), T1 exact references and changes in points.")
    lines.append(f"Run   M2     T1    ctrl  exactM  exactT     change M2 paired T1 vs {base}    vs pre-facts talk    W1 both D C-yes C-no")
    for name,(_,m,s,pw,before,initial) in data.items():
        x = s["chat"]
        exact = m["exact_follow"]["new pairing"]
        nums = " ".join(f"{x[k]:6.2f}" for k in ("M2","T1","T1_ctrl","exact_reference"))
        vals = lambda u:" ".join(f"{v:+6.2f}" for v in u)
        lines.append(f"{name}  {nums}  {exact['same']:3d}/{exact['n']}      {vals(cuts(x,before))}     "
                     f"{vals(cuts(x,initial))}      {vals(pw)}")
    for arm,targets in expected.items():
        for k,v in targets.items():
            ok = [decision[arm+a][k] for a in "123"]
            lines.append(f"{arm} {k}   "+''.join("P" if b else "F" for b in ok)+
                         (" PASS" if all(ok) else " FAIL")+(" RIGHT" if v==all(ok) else " WRONG"))
    text = "\n".join(lines)+"\n"
    file = folder/"dialogue.txt"
    if export:
        file.write_text(text,encoding="utf-8",newline="\n")
    else:
        assert file.read_text(encoding="utf-8")==text
    print(text)
    return decision


if __name__=="__main__":
    report("--export" in sys.argv)
