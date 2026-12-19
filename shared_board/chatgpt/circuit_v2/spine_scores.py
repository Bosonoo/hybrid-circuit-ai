"""Compare loss timing without giving a release or story-quality verdict."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import plot_scores
import prop_scores
import report
from lantern_scores import record,HAZARDS
from book_spine import MARK


WIDTHS={"mixed":640,"unfamiliar":320,"scope":384}


def contrast(prior,now):
    a,b=prior["config"],now["config"]
    assert a.get("spine","glint") in ("glint","fleck") and b["spine"]=="spine"
    assert b["marks"]==MARK and (not a.get("spine") or a["marks"]==MARK)
    fields=set(a)|set(b)
    for k in fields-{"code","spine","marks"}:
        assert a[k]==b[k],k
    if a.get("spine"):
        assert a["code"]==b["code"]
    assert prior["first"]==now["first"]
    matched=now["last"]==prior["last"] and now["replay"] and prior["replay"]
    harm={k+"_added":len(now[k]-prior[k]) for k in HAZARDS}
    gain={k:now[k]-prior[k] for k in (*WIDTHS,"subject_pairs","long_both","paired","full_pairs")}
    retain=all(gain[k]>=-.02*v for k,v in WIDTHS.items()) and gain["paired"]>=-1 and not any(harm.values())
    change=gain["subject_pairs"]>=2 and gain["long_both"]>=2
    return dict(run=now["run"],control=prior["run"],seed=a["seed"],**gain,**harm,
                same=matched,retain=retain,improved=change,passed=matched and retain and change)


def emit():
    from tokenizers import Tokenizer
    packet=prop_scores.emit()
    codec=Tokenizer.from_file(str(report.DATA/"v2books/edition1/alphabet.json"))
    out=[]
    comparisons=[]
    for seed in (1,2,3):
        group={}
        for k in ("glint","fleck","spine"):
            tag=k+"wide"+str(seed)
            if tag not in packet:
                continue
            row=record(codec,k,seed)
            if not row:
                continue
            src,=report.DATA.glob("v2workspace*/"+tag+".json")
            doc,meta=[report.read(f.relative_to(report.DATA)) for f in
                      (src.with_name("vellum_"+tag+".json"),src)]
            plot=plot_scores.evaluate(tag,doc,meta,codec)[0]
            row["replay"]&=packet[tag]["replay"]
            row.update(subject_pairs=packet[tag]["subject_pairs"],full_pairs=packet[tag]["full_pairs"],
                       long_both=plot["both"],late_both=plot["later_both"])
            group[k]=row
            out.append({name:len(x) if isinstance(x,set) else x for name,x in row.items()
                        if name not in ("config","first")})
        if "spine" in group:
            for k in ("fleck","glint"):
                if k in group:
                    comparisons.append(contrast(group[k],group["spine"]))
    if out:
        report.output("books_spine.csv",out)
    if comparisons:
        for v in comparisons:
            matched=[r for r in comparisons if r["control"][:-1]==v["control"][:-1]]
            v["decision"]=("pending" if len(matched)<3 else
                           "passed" if all(r["passed"] for r in matched) else "failed")
        report.output("books_spine_decisions.csv",comparisons)
    print(len(comparisons),"of 6 SPINE comparisons",len(packet),"PROP packets")


if __name__=="__main__":
    emit()
