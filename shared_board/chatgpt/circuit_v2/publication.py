"""Index the local ledgers and verify an exact, code-only publication.

Run from this directory. Generation reads project files only. The manifest
reads the staged Git tree. Verification reads the requested commit, so local
work in progress does not affect a check of the published snapshot.
"""
import argparse
import csv
from collections import defaultdict
from hashlib import sha256
from io import StringIO
from pathlib import Path
import re
import subprocess

HERE=Path(__file__).resolve().parent
PREFIX="shared_board/chatgpt/circuit_v2/"
LEDGERS=("LEDGER_17.md","LEDGER_18.md","LEDGER_19.md","LEDGER_20.md","LEDGER_21.md","LEDGER.md")
OUT="PUBLIC_FILES.csv"
ID=re.compile(r"\bV2[A-Z0-9]+\b")


def git(*argv):
    return subprocess.check_output(["git",*argv],cwd=HERE)


def names(tree):
    rows=[]
    for item in git("ls-tree","-r","-l","-z",tree,"--",".").split(b"\0"):
        if not item:
            continue
        fields,text=item.split(b"\t",1)
        mode,kind,oid,size=fields.decode().split()
        assert mode in ("100644","100755") and kind=="blob"
        name=text.decode("utf8")
        if name!=OUT:
            rows.append((name,int(size),oid))
    assert rows
    return rows


def manifest(tree):
    f=StringIO(newline="")
    w=csv.writer(f,lineterminator="\n")
    w.writerow(("path","bytes","git_blob"))
    w.writerows(names(tree))
    return f.getvalue().encode("utf8")


def verify(ref):
    tree=git("rev-parse","--verify",ref+"^{commit}").decode().strip()
    blob=git("show",tree+":"+PREFIX+OUT)
    if manifest(tree)!=blob:
        raise ValueError("published file list differs")
    print(tree,len(blob.splitlines())-1,"blobs excluding the list",sha256(blob).hexdigest())


def sections():
    rows=[]
    for name in LEDGERS:
        lines=(HERE/name).read_text(encoding="utf8").splitlines()
        marks=[i for i,line in enumerate(lines) if line.startswith("## ")]
        if marks and any(ID.search(s) for s in lines[:marks[0]]):
            marks.insert(0,0)
        for i,j in zip(marks,marks[1:]+[len(lines)]):
            title=lines[i].lstrip("# ").replace("|","/").strip()
            text="\n".join(lines[i:j])
            rows.append((name,i+1,j,title,set(ID.findall(text)),set(ID.findall(lines[i]))))
    return rows


def write_csv(path,head,rows):
    f=StringIO(newline="")
    w=csv.writer(f,lineterminator="\n")
    w.writerow(head)
    w.writerows(rows)
    (HERE/path).write_bytes(f.getvalue().encode("utf8"))


def index():
    ledgers=sections()
    files=defaultdict(list)
    appearances=defaultdict(list)
    titles=defaultdict(list)
    reports=[p for p in HERE.glob("*.md") if p.name not in {*LEDGERS,"EXPERIMENTS.md","PUBLICATION.md"}]
    for p in reports:
        for key in set(ID.findall(p.read_text(encoding="utf8"))):
            files[key].append(p.name)
    table=[]
    for name,start,end,title,keys,heads in ledgers:
        for key in sorted(keys):
            occurrences=titles if key in heads else appearances
            occurrences[key].append((name,start))
        table.append((name,start,end,title," ".join(sorted(heads))," ".join(sorted(keys-heads))))
    write_csv("metrics/research_entries.csv",("ledger","start","end","entry","heading_ids","body_ids"),table)
    ids=sorted(set(titles)|set(appearances))
    assert set(ids)==set().union(*(set(ID.findall((HERE/f).read_text(encoding="utf8"))) for f in LEDGERS))
    lines=["# Experiment index","",
           f"{len(ledgers)} ledger entries mention {len(ids)} distinct identifiers. "
           "Identifiers include revisions, aliases, historical controls and referenced runs. "
           "A mention or a registration establishes no pass. The linked entries give the date, "
           "method, pass line, assumptions, controls, predictions or reported outcome. "
           "A result can appear in a later entry under a different heading.",
           "",
           "[All entries in order within each ledger](metrics/research_entries.csv) includes entries "
           "without a V2 identifier. [Publication scope](PUBLICATION.md) explains the evidence "
           "and the private exclusions. [File inventory](PUBLIC_FILES.csv) lists all programs, "
           "tests, settings, reports and score tables by their Git object ID.",
           "",
           "Line links open the source view. Body references include other studies that discuss a result. "
           "The reports column uses literal mentions plus an exact filename match. "
           "Use the main [topic guide](README.md) for work filed under other names.",
           "","| Identifier | Heading lines | Other entries | Reports |","|---|---|---|---|"]
    def links(seq):
        return " ".join(f"[{p[7:9] if p!='LEDGER.md' else 'now'}·{n}]({p}?plain=1#L{n})" for p,n in seq)
    for key in ids:
        docs=set(files[key])|{p.name for p in reports if key[2:]==p.stem and key!="V2DYE"}
        related=" ".join(f"[{p[:-3]}]({p})" for p in sorted(docs))
        lines.append(f"| {key} | {links(titles[key])} | {links(appearances[key])} | {related} |")
    # Link literal short titles separately. A filename match does not rename a study.
    short=defaultdict(list)
    other=[]
    labels={p.stem for p in reports}
    for name,start,end,title,keys,heads in ledgers:
        for term in sorted(set(re.findall(r"\b[A-Z][A-Z0-9_]{2,}\b",title))&labels):
            short[term].append((name,start))
        if not heads:
            other.append((name,start,title))
    lines.extend(["","## Reports under short names","",
        "These are headings containing the exact capitalised name of a report. A heading can refer to "
        "several studies. Names can recur in unrelated experiments. In particular, "
        "[DYE](DYE.md) tests copying a colour into a place answer. The earlier V2DYE tested sight.",
        "","| Report | Heading lines |","|---|---|"])
    for t,where in sorted(short.items()):
        lines.append(f"| [{t}]({t}.md) | {links(where)} |")
    lines.extend(["","## Headings without a full identifier","",
        "Each of these entries is also included in the CSV, with first and last line, IDs and title.",
        "","| Ledger line | Entry |","|---|---|"])
    for name,start,title in other:
        clean=title.replace("[","&#91;").replace("]","&#93;").replace("<","&lt;")
        lines.append(f"| {links([(name,start)])} | {clean} |")
    assert len({(p,n) for p,n,_ in other})==sum(not e[5] for e in ledgers)
    (HERE/"EXPERIMENTS.md").write_bytes(("\n".join(lines)+"\n").encode("utf8"))
    print(len(ids),"identifiers",len(ledgers),"ledger entries",sum(not k[4] for k in ledgers),"no full identifier")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command",choices=["index","inventory","verify"])
    cli.add_argument("--ref",default="HEAD")
    args=cli.parse_args()
    if args.command=="index":
        index()
    elif args.command=="inventory":
        tree=git("write-tree").strip().decode()
        data=manifest(tree)
        (HERE/OUT).write_bytes(data)
        print(len(data.splitlines())-1,sha256(data).hexdigest())
    else:
        verify(args.ref)
