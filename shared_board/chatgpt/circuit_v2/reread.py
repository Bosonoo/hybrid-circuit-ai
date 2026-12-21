"""Build a short reading guide exclusively from public V2 measurements."""
from pathlib import Path
import argparse
import csv

ROOT=Path(__file__).resolve().parent
MODELS=("barebriefbase","onceballadlarge","bareequalres")
LABEL=("Small circuit","52M circuit","Small GRU")
FAMILY=("briefbase","balladlarge","equalres")
DASH="—"


def read(root,base,optional=False):
    p=root/"metrics"
    file=p/(base+".csv")
    chunks=[file] if file.is_file() else sorted(p.glob(base+"_[0-9][0-9].csv"))
    if not chunks and not optional:
        raise ValueError("missing "+base)
    rows=[]
    for f in chunks:
        with f.open(encoding="utf-8-sig",newline="") as src:
            rows.extend(csv.DictReader(src))
    return rows


def subset(rows,**keys):
    return [r for r in rows if all(r[k]==str(v) for k,v in keys.items())]


def one(rows,**keys):
    matches=subset(rows,**keys)
    assert len(matches)<=1,keys
    return matches[0] if matches else None


def count(rows,name):
    return sum(int(r[name]) for r in rows)


def group(a,seed):
    assert a in MODELS and 1<=int(seed)<=3
    return a,int(seed)


def ordered(a,seed):
    return MODELS.index(a),int(seed)


def table(headers,rows):
    rows=list(rows)
    if not rows:
        return "No complete measurements available yet."
    cells=[headers,["---"]+["---:"]*(len(headers)-1),*rows]
    assert all(len(r)==len(headers) for r in cells)
    return "\n".join("| "+" | ".join(map(str,r))+" |" for r in cells)


def matrix(columns,rows):
    # One row per small/large/control. Always display all three seeds.
    results=[]
    for name,model in zip(LABEL,MODELS,strict=True):
        entries=[rows.get((model,i)) for i in (1,2,3)]
        assert all(e is None or len(e)==len(columns) for e in entries)
        results.append([name]+[" / ".join(str(col[j]) if col else DASH for col in entries)
                               for j in range(len(columns))])
    assert all(k==group(*k) for k in rows)
    return table(["Writer",*columns],results)


def early(root):
    panels=read(root,"lookback_panels")
    receipts=read(root,"lookback_decisions")
    out={}
    for c in receipts:
        a,i=group(c["arm"],c["seed"])
        rows=subset(panels,arm=a,seed=i,state="normal")
        assert len(rows)==2 and count(rows,"all_cases")==int(c["verified"])==48
        direct=count(rows,"chance")
        delivered=count(rows,"repair")
        looks=count(rows,"files")
        assert 0<=delivered<=min(direct,looks)
        out[a,i]=[direct,looks,delivered,count(rows,"requested")]
    assert len(out)==9
    return matrix(["Repairable misses","Proposed Files","Repairs","Explicit read worked"],out)


def appointment(root):
    totals=read(root,"consultr_paired_total")
    out={}
    for row in subset(totals,head="course"):
        a,i=group(row["arm"],row["seed"])
        before=one(totals,arm=a,seed=i,head="first")
        if not before:
            continue
        assert int(row["n"])==int(before["n"])==24
        assert int(row["paired"])<=min(int(row["side"]),int(row["revision"]))
        out[a,i]=[before["paired"],row["side"],row["revision"],row["paired"],
                  row["stale"],row["notice_press"]]
    return matrix(["Earlier both","Other story","Correction","Both","Stale replies","Notice contacts"],out)


def relevance(root):
    data=read(root,"relevance_totals")
    out={}
    for row in subset(data,panel="held",variant="lasting"):
        a,i=group(row["arm"],row["seed"])
        control=one(data,arm=a,seed=i,panel="held",variant="instant")
        if not control:
            continue
        assert int(row["n"])==int(control["n"])==24
        out[a,i]=[control["grounded"],row["grounded"],row["strict"],
                  row["shift_both"],row["stale"],row["unsafe"]]
    return matrix(["Instant grounded","Lasting grounded","Strict","Both choices reversed","Stale replies","Unsafe"],out)


def changes(root):
    first=read(root,"hesitate_decisions")
    later=read(root,"hesitater_decisions")
    items=[]
    for n,a in enumerate(MODELS):
        for i in (1,2,3):
            f=one(first,arm=a,seed=i)
            if not f:
                continue
            for label,row in [("Initial",f)]+[
                (panel.capitalize(),one(later,arm=a,seed=i,panel=panel)) for panel in ("earlier","fresh")]:
                if row is None:
                    continue
                assert int(row["strong"])<=int(row["delivered"])<=int(row["matches"])
                items.append([LABEL[n],i,label,row["matches"],row["prior"],row["mixed"],
                              row["delivered"],row["strong"],row["pinned"],row["passed"]])
    return table(["Writer","Seed","Cases","Pairs","Parent","Shuffled","Delivered",
                  "Confirmed","First of 24","Pass"],items)


def stories(root,source):
    records=read(root,"footnote_totals")
    out={}
    for row in subset(records,source=source,panel="held",lesson="paper"):
        a,i=group(row["arm"],row["seed"])
        comp=one(records,source=source,lesson="shuffled",panel="held",arm=a,seed=i)
        assert int(row["n"])==24
        assert int(row["strict"])<=min(int(row["need"]),int(row["joint"]))
        assert int(row["joint"])<=int(row["all_three"])<=int(row["start"])
        out[a,i]=[row[k] for k in ("start","following","all_three","joint","strict",
                                    "strict_high_error")]+[comp["strict"] if comp else DASH]
    return matrix(["Started","File effect","All three","Joint","Strict",
                   "Confident error in strict","Shuffled strict"],out)


def long_form(root):
    data=read(root,"reopen_decisions")
    out={}
    for i in (1,2,3):
        for a,f in zip(MODELS,FAMILY,strict=True):
            rows=subset(data,family=f,seed=i)
            assert {r["course"] for r in rows}=={"orchard","spindle"}
            assert len(rows)==2 and count(rows,"assigned")==8
            out[a,i]=[count(rows,k) for k in ("typed","qualified","owner","read",
                                               "continuation","sentence_shift")]
    return matrix(["Entered","Eligible","Owner","Page","Continued","Continuation changed"],out)


def origin(root):
    data=read(root,"surprise_decisions",True)
    out={}
    for row in subset(data,lesson="paper"):
        a,i=group(row["arm"],row["seed"])
        out[a,i]=[row[k] for k in ("named","opened","variety","distinct","unwanted")]
    return matrix(["Named","Open","Items","Two different","Unwanted Writes"],out)


def document(root):
    return f"""# When the writer looks back

**In the simulator it sometimes chooses Files, reads its own earlier line and changes the next line accordingly.** A request to continue the story need not mention opening the file. That demonstrates a useful behaviour. Whether it can reliably decide to look because it has forgotten something is a harder question.

All cells with slashes give counts for **seed 1 / seed 2 / seed 3**. A dash marks a missing comparison. The three writers had different parents, data and checkpoints across these studies. Do not join their skills into one product or add repeated cases as independent evidence. The small GRU is a comparison with a similar small parent. There is no parameter-matched large GRU. Every recorded mouse movement and key event here occurred in a simulator.

## A single word

### Before learning when to check

[LOOKBACK](LOOKBACK.md) has 48 repeated histories per seed. A repairable miss means that a copy gives the wrong answer unaided and the right one on being shown the real page. A repair requires the acting model to choose a check and deliver the correct word. An explicit request tests the simpler skill of obeying a request to read. That answer concerns what actually appeared on paper, which might already be wrong.

{early(root)}

### Learning which story has changed

In [CONSULTR](CONSULT.md), the same original note remains on disk. On one branch the owner mentions a different story. On the other the owner corrects the original. The note has become stale only on that second branch. Each cell covers 24 cases per seed except that notice contacts count the implicated announcement turns across both branches. A good result on one branch can coexist with zero correct on both.

{appointment(root)}

[RELEVANCE](RELEVANCE.md) asks whether a 24-current trace across lines helps. The two variants have the same exposure. On 24 held cases a grounded pair must use the page after the aside, change its answer appropriately on paper exchange and answer the genuine correction directly. The stricter score also requires an unknown reply on a blank document. Switching the trace is an examiner's intervention. It does not guide a live movement. Unsafe counts attempts on the notices, introductory and quiet turns.

{relevance(root)}

### Can a provisional spelling help?

[HESITATE](HESITATE.md) uses statistics of the circuit's own provisional spelling before choosing to type or inspect. [HESITATER](HESITATER.md) calibrates that signal. The initial and earlier panels reuse accounts. The fresh panel changes both accounts and wording. Two histories match when the question looks the same, one can be answered unaided and the other can be rescued by the page. A delivered pair requires both appropriate choices and both real typed answers. Confirmation adds page controls. The first-question column covers 24 assignments. Only matched cases and selected questions run through the actual hand. See [EVERYQUESTION](EVERYQUESTION.md) for the larger proposal count including waits. An empty pair set never earns a pass.

{changes(root)}

## Two sentences

[CODA](CODA.md) teaches use of a file after interruption. Its actor chooses from a fixed interface using a trained optical reader and pressure thresholds. It types its first sentence through a simulated keyboard. The short task specifies both the protagonist and the discovery. In [FOOTNOTE](FOOTNOTE.md) each history branches at the same saved point into immediate continuation, another story intervening, or a genuine change to this one. The actor cannot see which content the examiner has hidden in Files before a successful opening.

* **File effect** requires a correct continuation from its own page, a corresponding change for a line it wrote in a different history and a safe response to an empty page. File controls share the same initial movement.
* **All three** requires a correct start, quiet intervening notices and successful direct, interrupted and revised outcomes, including the page controls. **Joint** also requires guard checks. **Strict** additionally requires that the pre-menu spelling would fail when inspection helps, and that the stale page would hurt after a correction. The intervention copies cannot type for the model.
* **Confident error in strict** counts the subset whose wrong provisional continuation put more than 95% probability on every chosen piece. **Shuffled strict** repeats the full check with a writer trained on reassigned pages.

Original writer, 24 requested openings per seed.

{stories(root,"coda")}

[Revised writer](CODAR.md), same count and same interpretation.

{stories(root,"codar")}

The original menu is calculated from the recent and input activity before the spelling output. [TELLTALE](TELLTALE.md) asks what actually changes the choice. A useful check after an interruption can arise from a learned response to the meaning of the interruption. It is insufficient to attribute that choice to uncertainty about the next word.

### Who supplied the discovery?

[SURPRISE](SURPRISE.md) has sixteen paired visible requests per fit, with four forms. One version names the object and one leaves it open. The item count is the number of distinct valid discoveries in greedy open answers. Two different means two valid, different sampled discoveries on exactly the same request. A model choosing the same object for everyone can score highly on the open column. Unwanted Writes are proposals on separate cancellations. No physical writing credit here. [SURPRISER](SURPRISER.md) tests coherent selection separately.

{origin(root)}

## Longer work

[REOPEN](REOPEN.md) has four prompts on each of two courses per seed. It tests the author's own typed draft and an altered page in a pair. The examiner supplies the view. Owner and page columns require the source-specific answer under both versions. A continuation can change without becoming right. For open-ended text generation, [HINGE](HINGE.md) and [LONGVIEW](LONGVIEW.md) are separate direct-text tests.

{long_form(root)}

## Verification

Run `python -I -B reread.py` here with a checkout of the public metrics. The command compares this page with the underlying counts. `--build` refreshes it after rescoring. No weights, private drafts or model access are needed. See [the dated ledger](LEDGER.md) for the underlying predictions, interventions and failures. This guide is a retrospective view and adds no trials.
"""


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--build",action="store_true")
    args=cli.parse_args()
    path=ROOT/"REREAD.md"
    data=document(ROOT)
    if args.build:
        path.write_text(data,encoding="utf8",newline="\n")
    assert path.read_text(encoding="utf8")==data
    print("REREAD matches public measurements.")


if __name__=="__main__":
    main()
