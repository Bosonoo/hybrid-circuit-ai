"""Round three public index, standard library only.

Default checks coverage, headers, syntax, links to the dated log and file
identities. --parse also parses every JSON file and every CSV row. --write
regenerates only TESTS.md and files.csv from this checkout. A trailing
asterisk in the source map explicitly identifies a registered, open test.
"""
from collections import defaultdict
from pathlib import Path
import argparse
import csv
import hashlib
import io
import json
import re
from urllib.parse import quote

ROOT=Path(__file__).resolve().parent
SOURCES=ROOT/"methods.csv"
INDEX=ROOT/"TESTS.md"
FILES=ROOT/"files.csv"
PARENTS={"R3CANVASR":"R3BOUND","R3SCOPER":"R3BOUND","R3PORTB":"R3PORTR"}
PARTS={"R3NRF":"R3NR","R3NRO":"R3NR","R3NRT":"R3NR","R3OF":"R3O"}
CODE=re.compile(r"R3[A-Z]+")
OTHER=("README.md","methods.csv","evidence.py")


def need(test,issue):
    if not test:
        raise ValueError(issue)


def methods():
    found={}
    pending=set()
    topics=defaultdict(list)
    by_file=defaultdict(set)
    for name in OTHER:
        by_file[name].add("index")
    with SOURCES.open(encoding="utf-8-sig",newline="") as f:
        for row in csv.DictReader(f):
            code=row["code"].rstrip("*")
            if row["code"].endswith("*"):
                pending.add(code)
            need(CODE.fullmatch(code) and code not in found,"Duplicate or invalid code "+code)
            paths=row["files"].split("|")
            need(len(set(paths))==len(paths),"Repeated source in "+code)
            for file in paths:
                need(file==Path(file).name and (ROOT/file).is_file(),"Missing source "+file)
                by_file[file].add(code)
            found[code]=paths
            topics[row["topic"]].append(code)
    actual={p.name for p in ROOT.iterdir() if p.is_file() and p not in (INDEX,FILES)}
    need(actual==set(by_file),"Sources outside the index "+repr(actual^set(by_file)))
    return found,topics,by_file,pending


def slug(h):
    return re.sub(r"[^\w\- ]","",h.lower()).replace(" ","-")


def sections(found,pending):
    reports=defaultdict(list)
    dates=defaultdict(list)
    for title in re.findall(r"^## (.+)$",(ROOT/"README.md").read_text("utf-8"),re.M):
        if not CODE.match(title):
            continue
        for code in CODE.findall(title.split("•")[0]):
            need(code in found,"Unlisted report "+code)
            reports[code].append(title)
    log=(ROOT.parent/"LOG.md").read_text("utf-8")
    for title in re.findall(r"^## (.+)$",log,re.M):
        mark=re.match(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d UTC) • (R3[A-Z]+)\b",title)
        if not mark:
            continue
        stamp,code=mark.groups()
        need(code in found,"Unlisted log heading "+code)
        dates[code].append((stamp,title))
    for code in found:
        need(dates[code] and (reports[code] or code in pending),"No report or log for "+code)
        need(not (code in pending and reports[code]),"Remove pending marker for "+code)
        dates[code].sort()
    return reports,dates


def inventory(found,by_file,pending):
    directories=defaultdict(set)
    for p in sorted((ROOT/"results").rglob("*")):
        need(not p.is_symlink(),"Expected an ordinary file or folder")
        if not p.is_file():
            continue
        path=p.relative_to(ROOT)
        top=path.parts[1]
        need(p.suffix in {".csv",".txt",".json"},"Unexpected result type "+path.as_posix())
        prefix=CODE.match(top)
        need(prefix,"Unidentified result "+path.as_posix())
        key=PARTS.get(prefix[0],prefix[0])
        need(key in found,"Unlisted results for "+key)
        directories[key].add("results/"+top)
        by_file[path.as_posix()].add(key)
    missing=set(found)-set(directories)-pending
    need(not missing,"No measurements "+repr(missing))
    return directories


def link(text,destination):
    clean=text.replace("|","&#124;").replace("[","(").replace("]",")")
    return "["+clean+"]("+quote(destination,safe="/#-_")+")"


def locations(directories):
    entries=[]
    for dest in sorted(directories):
        target=ROOT/dest
        if target.is_file():
            entries.append(link(target.name,dest))
            continue
        entries.append(link("raw" if len(directories)==1 else target.name,dest))
        for file,title in (("per_panel.csv","scores"),("differences.csv","differences"),
                           ("controls.csv","controls"),("errors.csv","errors"),
                           ("jepa_circuit_results.csv","recount")):
            if (target/file).is_file():
                entries.append(link(title,dest+"/"+file))
    return " · ".join(entries)


def heading(title):
    words=title.split("•",1)
    return words[-1].strip() if len(words)>1 else title.split(" ",1)[-1].strip()


def date_line(pair):
    stamp,title=pair
    return link(stamp[5:19],"../LOG.md#"+slug(title))


def render(found,topics,by_file,groups,reports,dates,pending):
    count=sum(k.startswith("results/") for k in by_file)
    script=sum(k.endswith((".py",".cmd")) for k in by_file)
    lines=["# Round three experiments and evidence","",
           f"{len(found)} experiments and checks · {script} Python files and launchers · {count:,} result files",
           "","[Start here](../README.md) · [V1 scorecard](../STATUS.md) · [Assumptions](../ASSUMPTIONS.md) · "
           "[Seed scores](../RESULTS.md) · [Costs](../COSTS.md) · [Earlier test index](../TESTS.md)","",
           "Open a result title for the method, limits and findings. The two UTC links go to the earliest plan "
           "and the last report or correction in the [dated log](../LOG.md). Dates are month-day and time in 2026. "
           "Use the experiment code to find any intervening failed attempts. R3CANVASR and R3SCOPER share "
           "the R3BOUND plan. R3PORTB shares the R3PORTR plan. R3HEAR includes a later reproduction note.",
           ""," · ".join(link(topic,"#"+slug(topic)) for topic in topics),"",
           "Run " + chr(96)+"python -I -B shared_board/chatgpt/round3/evidence.py --parse"+chr(96) +
           " at the repository root to check these links, the [source map](methods.csv), source syntax, "
           "the [file fingerprints](files.csv) and the structure of the evidence, without fitting or renting. "
           "The check covers this folder. It cannot reproduce trained weights or establish that a benchmark is valid. "
           "Regrade individual experiments with the commands in each report. Many public report scripts "
           "still import PyTorch and NumPy. [Earlier verification](../round2/RUNS.md) is separate.",""]
    for topic,codes in topics.items():
        lines.extend(["## "+topic,"","| Test | Result | Plan UTC | Last entry UTC | Main files | Evidence |",
                      "|---|---|---|---|---|---|"])
        for code in reversed(codes):
            plan=dates[PARENTS.get(code,code)][0]
            end=dates[code][-1]
            need(plan[0]<end[0] or code in pending,"No separate result entry "+code)
            report=" · ".join(link(heading(h),"README.md#"+slug(h)) for h in reports[code])
            scripts=" · ".join(link(p.removesuffix(".py"),p) for p in found[code])
            row=[code,report or "Registered, exam pending",date_line(plan),date_line(end),
                 scripts,locations(groups[code]) or "Pending"]
            lines.append("| "+" | ".join(row)+" |")
        lines.append("")
    return "\n".join(lines)


def inspect_csv(blob,name,parse):
    stream=io.TextIOWrapper(io.BytesIO(blob),encoding="utf-8-sig",newline="")
    rows=csv.reader(stream,strict=True)
    header=next(rows,None)
    need(header and all(header),"Missing CSV header "+name)
    if parse:
        for i,row in enumerate(rows,2):
            need(len(row)==len(header),f"Column count in {name} row {i}")


def digest(by_file,parse):
    table=io.StringIO(newline="")
    out=csv.writer(table,lineterminator="\n")
    out.writerow(("tests","relative_path","bytes_lf","blake2b_128_lf"))
    for name in sorted(by_file):
        p=ROOT/name
        need(p.is_file() and not p.is_symlink(),"Not a regular file "+name)
        raw=p.read_bytes().replace(b"\r\n",b"\n")
        need(len(raw)>0,"Empty "+name)
        if p.suffix==".csv":
            inspect_csv(raw,name,parse)
        elif p.suffix==".json" and parse:
            json.loads(raw.decode("utf-8-sig"))
        elif p.suffix==".py":
            compile(raw,name,"exec")
        out.writerow(("|".join(sorted(by_file[name])),name,len(raw),
                      hashlib.blake2b(raw,digest_size=16).hexdigest()))
    return table.getvalue()


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write",action="store_true")
    cli.add_argument("--parse",action="store_true")
    args=cli.parse_args()
    csv.field_size_limit(100000000)
    found,topics,files,pending=methods()
    reports,dates=sections(found,pending)
    groups=inventory(found,files,pending)
    index=render(found,topics,files,groups,reports,dates,pending)
    signatures=digest(files,args.parse)
    for path,data in ((INDEX,index),(FILES,signatures)):
        if args.write:
            need(not path.is_symlink(),"Expected a regular output")
            path.write_bytes(data.encode("utf-8"))
        else:
            need(path.read_text("utf-8")==data,"Index mismatch in "+path.name)
    print(len(found),"tests",len(pending),"pending",len(files),"files","written" if args.write else "verified",
          "including record parsing" if args.parse else "by fingerprint")


if __name__=="__main__":
    main()
