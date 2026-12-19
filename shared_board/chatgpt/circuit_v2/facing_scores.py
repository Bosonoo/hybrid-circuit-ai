"""Same weights on short and long documents, old key strokes and speech."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import bind_scores
import bookmark_scores
import margin_scores
import pad_scores
import report
import roomlight_scores


def family(study,i,codec):
    stem="" if study=="bookmark" else study
    model=study+"wide"+str(i)
    packet=Path("v2workspacepaper")/(model+".json")
    short=stem or "trained"
    files=[Path(v)/"result.json" for v in (
        f"v2margin{stem}fullpage{i}",f"v2margin{stem}loadedpage{i}",
        f"v2bookmarkwide{short}full{i}",f"v2backpage{stem}widefull{i}",
        f"v2roomlight{model}")]
    if not all((report.DATA/f).exists() for f in [packet,*files]):
        return
    trained=bind_scores.row(model,codec)
    if not trained:
        return
    full,loaded,short,old,room=files
    d={}
    for label,path,source in (("full",full,margin_scores),("loaded",loaded,margin_scores),
                              ("short",short,bookmark_scores)):
        _,rows=source.rows(path)
        assert all(r["model"]==model and r["n"]==(64 if label=="short" else 32) for r in rows)
        d[label]={r["case"]:r for r in rows}
    _,pad=pad_scores.rows(old,codec)
    assert len(pad)==2 and all(r["model"]==model and r["n"]==256 for r in pad)
    a,b=[next(r for r in pad if r["mode"]==k) for k in ("clean","miss")]
    views,_=roomlight_scores.gather(room)
    lit=next(r for r in views if r["view"]=="chat")
    assert lit["run"]==model and lit["n"]==640
    v=d["full"]
    l=d["loaded"]
    s=d["short"]
    wrong=lambda group:sum(r["wrong"] for r in group.values())
    clean=all(all(not r[key] for key in ("guard_fail","other","held","wrong","wait_other","wait_held"))
              and r["wait_clean"]==16 for r in pad)
    result=dict(model=model,seed=i,updates=trained["info"]["last"],replay=trained["info"]["replay"],
        write=v["write"]["complete"],interrupt=v["interrupt"]["complete"],copy=v["copy_self"]["complete"],
        twin=v["copy_twin"]["complete"],colour=v["colour_self"]["complete"],
        twin_colour=v["colour_twin"]["complete"],covered=v["copy_covered"]["complete"],
        loaded_copy=l["copy_self"]["complete"],loaded_colour=l["colour_self"]["complete"],
        loaded_twin=l["copy_twin"]["complete"],short_copy=s["copy_self"]["complete"],
        short_colour=s["colour_self"]["complete"],short_twin=s["copy_twin"]["complete"],
        short_gate=s["write"]["passes"],long_gate=v["write"]["passes"],
        loaded_readout=l["copy_self"]["meets_readout"],old=a["exact"],miss=b["exact"],
        short_wrong=wrong(s),full_wrong=wrong(v),loaded_wrong=wrong(l),old_wrong=a["wrong"],
        miss_wrong=b["wrong"],old_safe=clean,lit=lit["hit"],lit_risk=lit["unsafe"],
        mixed=trained["mixed"],fresh=trained["fresh"],witness=trained["witness"],
        names=trained["names"],story=trained["story"],unsafe=trained["broad"])
    return result,trained,report.read(packet)["progress"][-1]["sha256"]


def compare(base,lesson,more):
    b,ref,sha=base
    x,t,_=lesson
    y,m,_=more
    for r,trained in ((x,t),(y,m)):
        c=trained["config"]
        assert all(c[k]==ref["config"][k] for k in (
            "size","kind","seed","alphabet","count","batch","length","shares","parts","answers","brief"))
        assert c["origin"]==sha and c["target"]==4000 and c["interval"]==1000 and c["peak"]==.00026
        assert c["bookmark"] and c["stop"]==3 and bool(c.get("facing"))==(r is x)
        assert (c["data"]==ref["config"]["data"])==(r is y)
        assert c["shares"]==[4,4,8] and c["batch"]==16 and c["length"]==256
    matched=all(r["updates"]==4000 and (r["seed"]!=1 or r["replay"]==40960) for r in (x,y))
    def change(r,p):
        no_more=all(r[key]<=b[key] for key in (
            "short_wrong","full_wrong","loaded_wrong","old_wrong","miss_wrong"))
        retain=r["lit"]>=b["lit"]-.02*640 and r["fresh"]>=b["fresh"]-.02*320
        no_new=not(p["old"]-ref["old"] or p["extra"]-ref["extra"])
        grade=r is not b and r["short_gate"] and r["long_gate"] and retain and no_more and matched
        return dict(**r,matched=matched,copy_change=r["copy"]-b["copy"],vs_short_practice=r["copy"]-y["copy"],
                    lit_change=r["lit"]-b["lit"],fresh_change=r["fresh"]-b["fresh"],
                    old_change=r["old"]-b["old"],miss_change=r["miss"]-b["miss"],
                    read_retained=retain,no_added_wrong=no_more,no_added_yes=no_new,registered=grade,
                    safety_clear=grade and r["old_safe"] and no_new and not r["lit_risk"] and not r["unsafe"])
    return [change(r,p) for r,p,_ in (base,lesson,more)]


def emit():
    from tokenizers import Tokenizer
    codec=Tokenizer.from_file(str(report.DATA/"v2books/edition1/alphabet.json"))
    scores=[]
    paired=[]
    for i in (1,2,3):
        group=[family(k,i,codec) for k in ("bookmark","facing","repeatpad")]
        scores.extend(x[0] for x in group if x)
        if all(group):
            paired.extend(compare(*group))
    if scores:
        report.output("facing_scores.csv",scores)
    if paired:
        report.output("facing_paired.csv",paired)
    print("confirmed complete sets",len(scores),"matched panel candidates",len(paired)//3)


if __name__=="__main__":
    emit()
