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
LEDGERS=("LEDGER_17.md","LEDGER_18.md","LEDGER_19.md","LEDGER_20.md","LEDGER_21.md","LEDGER_22.md","LEDGER_23.md","LEDGER_24.md","LEDGER_26.md","LEDGER_27.md","LEDGER_28.md","LEDGER_29.md","LEDGER_30.md","LEDGER.md")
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


PART=re.compile(r"metrics/public_files_[0-9]{2}\.csv")
LIMIT=5000


def as_csv(rows):
    f=StringIO(newline="")
    w=csv.writer(f,lineterminator="\n")
    w.writerow(("path","bytes","git_blob"))
    w.writerows(rows)
    return f.getvalue().encode("utf8")


def parts(records):
    """Partition score files. The root lists all other files and the lists themselves."""
    direct=[]
    queue=[]
    for r in records:
        if PART.fullmatch(r[0]):continue
        (queue if r[0].startswith("metrics/")else direct).append(r)
    tables={}
    for j in range(0,len(queue),LIMIT):
        path="metrics/public_files_%02d.csv"%(1+j//LIMIT)
        assert PART.fullmatch(path)
        data=as_csv(queue[j:j+LIMIT])
        oid=subprocess.check_output(["git","hash-object","--stdin"],cwd=HERE,input=data).decode().strip()
        assert re.fullmatch(r"[a-f0-9]{40}",oid)
        direct.append((path,len(data),oid))
        tables[path]=data
    tables[OUT]=as_csv(sorted(direct))
    assert all(len(b)<950000 for b in tables.values())
    return tables


def check(records,read):
    pages={p for p,_,_ in records if PART.fullmatch(p)}
    if pages:
        tables=parts(records)
        if set(tables)!=(pages|{OUT}):
            raise ValueError("unexpected or missing inventory page")
        header=list(csv.reader(StringIO(tables[OUT].decode("utf8"))))[1:]
        if sorted((p,int(n),oid)for p,n,oid in header)!=sorted(r for r in records if not r[0].startswith("metrics/")or r[0]in pages):
            raise ValueError("root does not identify published objects")
        for name,data in tables.items():
            if read(name)!=data:raise ValueError("published list differs "+name)
    elif as_csv(records)!=read(OUT):
        raise ValueError("published file list differs")
    return len(records)-len(pages)


def inventory(tree):
    records=names(tree)
    tables=parts(records)
    if any(PART.fullmatch(t)and t not in tables for t,_,_ in records):
        raise ValueError("obsolete page requires review")
    for name,data in tables.items():
        dest=HERE/name
        assert dest.resolve()==dest and not dest.is_symlink()
        if dest.is_file()and dest.read_bytes()==data:continue
        dest.write_bytes(data)
    print(sum(not PART.fullmatch(r[0])for r in records),"files",len(tables)-1,
           "score lists",sha256(tables[OUT]).hexdigest())


def verify(ref):
    tree=git("rev-parse","--verify",ref+"^{commit}").decode().strip()
    def read(name):return git("show",tree+":"+PREFIX+name)
    count=check(names(tree),read)
    print(tree,count,"blobs excluding the lists",sha256(read(OUT)).hexdigest())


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


def other_reports(lines,headings):
    """List unlinked documents once, preserving filename case and the ledger's IDs."""
    linked=set(re.findall(r"\]\(([^()\n?#/]+\.md)(?:[?#][^()\n]*)?\)","\n".join(lines)))
    missing=sorted(headings.keys()-linked,key=lambda p:(p.casefold(),p))
    result=["","## Other reports and guides","",
            f"These {len(missing)} files are listed by filename and document title. "
            "Several files may cover the same study, including plans and unfinished work.",
            "","| File | Document title |","|---|---|"]
    for name in missing:
        title=headings[name].replace("&","&amp;").replace("<","&lt;").replace("|","&#124;")
        title=title.replace("[","&#91;").replace("]","&#93;")
        result.append(f"| [{name}]({name}) | {title} |")
    return result


def index():
    ledgers=sections()
    files=defaultdict(list)
    appearances=defaultdict(list)
    titles=defaultdict(list)
    reports=[p for p in HERE.glob("*.md") if p.name not in {*LEDGERS,"EXPERIMENTS.md","PUBLICATION.md"}]
    headings={}
    for p in reports:
        text=p.read_text(encoding="utf8")
        heading=re.search(r"^# +(.+)$",text,re.M)
        headings[p.name]=heading[1].strip() if heading else ""
        for key in set(ID.findall(text)):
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
           "tests, settings, reports and the numbered score file lists by their Git object ID. "
           "Open the numbered lists under metrics for the individual score tables.",
           "",
           "Line links open the source view. Body references include other studies that discuss a result. "
           "The reports column uses literal mentions plus an exact filename match. "
           "See [other reports and guides](#other-reports-and-guides) for files absent from "
           "the two report tables, or browse the [topic guide](README.md).",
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
    lines.extend(other_reports(lines,headings))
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
        inventory(tree)
    else:
        verify(args.ref)
