"""Supplementary statistics restricted to source-absent test names.

Keep the full registered results. This test never filters a score for the
primary decisions. The long request uses the name condition independently of
length. Reuse and originality are different questions.
"""
from collections import defaultdict
import csv
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from overlap_grade import setup
from vocabulary_audit import eligible
from overlap_text import HOME
import report
import json


def records(name):
    with (report.HERE/"metrics"/(name+".csv")).open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def active(run,inventory):
    _,_,info=setup(run)
    sources={s.rpartition("_")[0] for s in info["shards"]}
    for x in inventory:
        if x["source"] in sources:
            label=x["source"]+"_"+str(x["part"]).zfill(3)
            assert inventory.digest[label]==x["input_sha"] and label in info["shards"]
    return eligible(inventory,sources)


class Table(list):
    def __init__(self):
        super().__init__(records("books_name_inventory"))
        self.digest={}
        for x in self:
            label=x["source"]+"_"+str(x["part"]).zfill(3)
            if label not in self.digest:
                self.digest[label]=json.loads((HOME/label/"manifest.json").read_bytes())["input"]


def by_run(name):
    rows=defaultdict(list)
    for r in records(name):
        rows[r["run"]].append(r)
    return rows


def emit():
    inventory=Table()
    source=by_run("vellum_topics")
    history=by_run("books_candid_histories")
    doubt=by_run("books_candidbranch_trials")
    out=[]
    for run in sorted(set(source)|set(history)):
        a,b=active(run,inventory)
        v=[x for x in source[run] if int(x["index"]) in b]
        c=[x for x in history[run] if int(x["index"]) in a]
        d=[x for x in doubt[run] if int(x["index"]) in a]
        assert (not source[run] or len(v)==5*len(b))
        assert (not history[run] or len(c)==2*len(a))
        assert (not doubt[run] or len(d)==12*len(a))
        def tally(rows,condition):
            return sum(condition(x) for x in rows) if rows else ""
        out.append(dict(run=run,vellum_n=len(v)//5,
            exact_name=tally(v,lambda x:x["request"]=="long" and x["person"]=="True"),
            late_name=tally(v,lambda x:x["request"]=="long" and x["late"]=="True"),
            follow=tally(v,lambda x:x["request"]=="follow" and x["ended"]==x["correct_name"]=="True"
                         and any(y["request"]=="long" and y["index"]==x["index"] and y["ended"]=="True" for y in v)),
            candid_n=len(c),first=tally(c,lambda x:x["turn2"]=="True"),
            rename=tally(c,lambda x:x["turn3"]=="True"),late=tally(c,lambda x:x["turn6"]=="True"),
            branch_n=len(d)//6,
            **{k:tally(d,lambda x:x["branch"]==k and x["correct"]=="True")
               for k in ("immediate","detour","neutral","suggest","foil","commit")}))
    report.output("books_unseen_name.csv",out)
    print(len(out),"fit inventories compared")


if __name__=="__main__":
    emit()
