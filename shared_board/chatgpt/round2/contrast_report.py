"""Vetoes for new phrasings and before/after F1R comparisons."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import HERE,WORK,load_json,save_json
from joint_report import pct
import refer_report as previous
from project_report import ORDER

EXPECT = {a:dict(P=True,B=False,D=a=="G",V=True,S=True,L=True,T=True,R=False,gain=True)
          for a in "CG"}


def extra(export,prefix,decisions,compare=False,expect=None):
    folder = HERE/"results"/prefix
    lines = [prefix+" | Additional unseen phrasings, new values and repeated trials.",
             "Every mark must hold on both samples. One seed cannot rescue another.",
             "224 pairs. Each side's last four answers must be exact. Counts out of 448 histories.",
             "V gives the donor's answer and both immediate responses against the original.",
             "Run   panel   anchor   ack   repeat   changed   other   both   all4   pairs   complete7   no_ink   V_original"]
    def read(name,k,source=prefix):
        file = f"{source}_{name}_{k}_result.json"
        return load_json(folder.parent/source/file)

    def fresh(name,k):
        f = f"{prefix}f_{name}_{k}_result.json"
        if export:
            save_json(folder/f,load_json(WORK/f))
        y = load_json(folder/f)
        assert y["name"]==name and y["stage"]==k
        return y

    info = {}
    for name in ORDER:
        f,m = fresh(name,"follow"),fresh(name,"memory")
        path = folder/f"{name}_follow_second.json"
        if export:
            save_json(path,load_json(WORK/f"{prefix}f_{name}_follow_examples.json"))
        ab = load_json(path)
        old = read(name,"follow")
        short = read(name,"memory")
        assert old["meta"]==f["meta"]==m["meta"]==short["meta"]
        assert m["short"]==short["short"] and m["old_both"]==short["old_both"]
        assert m["exact_follow"]==short["exact_follow"]
        assert old["panels"]!=f["panels"] and f["P"]["n"]==old["P"]["n"]==448
        if name[0]=="G":
            assert info["C"+name[1]][0]["panels"]==f["panels"]
        for k in "PBDV":
            x = f[k]
            assert 0<=x["pairs"]*2<=x["last4"]<=x["both"]<=x["n"]==448
            assert x["both"]<=min(x["correction"],x["repeat"]) and x["complete7"]<=x["last4"]
            assert len(ab[k])==2 and all(len(y)==7 for y in ab[k])
            assert [j for j,(a,b) in enumerate(zip(*ab[k])) if a[0]!=b[0]]==[2]
            orig = str(x.get("original",""))
            lines.append(f"{name}      {k}       {x['anchor']:4d}  {x['correction']:4d}    {x['repeat']:4d}      "
                         f"{x['changed']:4d}    {x['other']:4d}   {x['both']:4d}   {x['last4']:4d}    "
                         f"{x['pairs']:4d}        {x['complete7']:4d}     {x['no_ink']:4d}      {orig}".rstrip())
        assert all(a[:3]==b[:3] for a,b in zip(ab["P"],ab["V"]))
        assert m["fresh"]["n"]==128
        speech = read(name,"language")["speech"]
        new = previous.flags(f,m,speech,[0.],speech["chat"],True)
        full = decisions[name].copy()
        for k in "PBDVL":
            full[k] &= new[k]
        if compare:
            orig = read(name,"follow","F1")
            assert old["panels"]==orig["panels"]
            assert old["meta"]["restored"]==orig["meta"]["parent"]
            p,q = orig["P"]["pairs"],old["P"]["pairs"]
            full["gain"] = 2*(224-q)<=224-p or (q>=.95*224 and q>=p)
        info[name] = f,m["fresh"],new,full
    lines.append("\nLong, both phrasings changed again. 128 sessions. 8/8 and exact counts, other figures are percentages.")
    lines.append("Run  all8 exact8  known newest stale   kept decline exact")
    for name,(_,x,_,_) in info.items():
        vals = " ".join(f"{x[k]:6.2f}" for k in ("known","newest","stale","kept","unknown","exact"))
        lines.append(f"{name}    {x['all8']:3d}   {x['exact8']:3d}    {vals}")
    if compare:
        lines.append("\nOriginal P gain and changes from F1. W1R is still the retention baseline in dialogue.txt.")
        lines.append("Run   P before now   delta M2 paired T1   W1 direct yes no   spot naming /384 before now")
        for name in ORDER:
            def track(tag):
                return (read(name,"follow",tag)["P"]["pairs"],read(name,"language",tag)["speech"]["chat"],
                        read(name,"sessions",tag),read(name,"retention",tag)["earlier"]["colour"]["exact"])
            p,chat,w,n = track(prefix)
            b,prior,v,i = track("F1")
            delta = previous.cuts(chat,prior)+[pct(w[k],"both")-pct(v[k],"both") for k in ("D","C_yes","C_no")]
            lines.append(f"{name}     {b:3d} {p:3d}     "+" ".join(f"{a:+6.2f}" for a in delta)+f"           {i:3d}  {n:3d}")
    lines.append("\nP B D V L  first and second. P passes. F fails.")
    show = lambda x:"".join("P" if x[k] else "F" for k in "PBDVL")
    for name,(_,_,v,_) in info.items():
        lines.append(f"{name}   {show(decisions[name])}   {show(v)}")
    if expect:
        for arm,pred in expect.items():
            for k,v in pred.items():
                scores = [info[arm+s][3][k] for s in "123"]
                lines.append(f"{arm} {k:5s} "+''.join("P" if b else "F" for b in scores)+
                             (" PASS" if all(scores) else " FAIL")+(" RIGHT" if v==all(scores) else " WRONG"))
    text = "\n".join(lines)+"\n"
    file = folder/"additional.txt"
    if export:
        file.write_text(text,encoding="utf-8",newline="\n")
    else:
        assert text==file.read_text(encoding="utf-8")
    print(text)
    return {name:v[3] for name,v in info.items()}


def ordinary_examples(export,prefix="F1R",sources=("F1","F1R")):
    """Publish the entire existing eight-line small talk panel. No new score."""
    dest = HERE/"results"/prefix/"greetings.json"
    if export:
        rows = {src:{name:load_json(WORK/f"{src}_{name}_language_examples.json")["small"]
                     for name in ORDER} for src in sources}
        save_json(dest,rows)
    rows = load_json(dest)
    assert set(rows)==set(sources)
    qs = [q for q,_ in rows[sources[0]]["C1"]]
    assert len(set(qs))==len(qs)==8
    for src in sources:
        assert set(rows[src])==set(ORDER)
        assert all([q for q,_ in x]==qs for x in rows[src].values())


def report(export=False):
    first = previous.report(export,"F1R",{},8000,"W1R","F1")
    ordinary_examples(export)
    return extra(export,"F1R",first,True,EXPECT)


if __name__=="__main__":
    report("--export" in sys.argv)
