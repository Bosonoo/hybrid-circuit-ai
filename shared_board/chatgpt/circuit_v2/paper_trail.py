"""Reconcile every published V2 snapshot from the hand branch to a chosen tip.

Only committed Git objects are read. Does not change or recreate older
inventories in the checkout. Requires the history, not a shallow clone.
Run with -I -B -S, and optionally --json for machine-readable output.
"""
from collections import Counter
import argparse
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import re
import subprocess
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import paper_scope as scope
import publication as current

BASE=scope.REFS["hand"]
PREFIX=scope.PREFIX
ROOT=current.OUT
REPORTS="Research Reports/"
MANIFEST="MANIFEST.csv"


def git(*args,data=None):
    return subprocess.check_output(["git",*args],cwd=HERE,input=data)


def trail(tip):
    assert not git("ls-tree","-rz",BASE,"--",".")
    lines=git("rev-list","--reverse","--parents",BASE+".."+tip).decode().splitlines()
    prior=BASE
    for line in lines:
        now,prev=line.split()
        if prev!=prior:
            raise ValueError("not the expected linear history")
        yield prev,now
        prior=now
    if prior!=tip:
        raise ValueError("missing endpoint")


def changes(old,new):
    raw=git("diff-tree","--raw","--no-abbrev","--no-renames","-r","-z",old,new)
    items=raw.split(b"\0")
    assert items[-1]==b"" and len(items)%2
    for k in range(0,len(items)-1,2):
        m,n,p,q,status=items[k].decode().split()
        name=items[k+1].decode("utf8")
        if name.startswith(PREFIX):
            group,local="study",name[len(PREFIX):]
        elif name.startswith(REPORTS):
            group,local="report",name[len(REPORTS):]
        else:
            raise RuntimeError("unexpected path outside the research directory")
        assert m[1:] in ("100644","100755","000000") and n in ("100644","100755","000000")
        assert status in ("A","M","D")
        yield group,local,p,q,status


def batch(requests,body=False):
    if not requests:
        return {}
    arg="--batch" if body else "--batch-check"
    data=git("cat-file",arg,data="".join(h+"\n"for h in requests).encode("ascii"))
    cursor=0
    out={}
    for h in requests:
        j=data.index(b"\n",cursor)
        ref,kind,size=data[cursor:j].decode().split()
        assert ref==h and kind=="blob"
        cursor=j+1
        size=int(size)
        if body:
            out[h]=data[cursor:cursor+size]
            cursor+=size
            assert data[cursor]==10
            cursor+=1
        else:
            out[h]=size
    assert cursor==len(data)
    return out


def index_table(payload):
    parsed=csv.reader(StringIO(payload.decode("utf8"),newline=""))
    assert next(parsed)==["path","bytes","git_blob"]
    out={}
    for name,length,oid in parsed:
        if name in out or not re.fullmatch("[0-9a-f]{40}",oid):
            raise ValueError("duplicate path or malformed identity")
        out[name]=(int(length),oid)
    return out


def listed(files,cache):
    """Resolve the pages named by the saved root, not today's division rule."""
    h=files[ROOT][1]
    if h not in cache:
        cache[h]=index_table(batch([h],True)[h])
    pages=cache[h]
    needed={v[1] for path,v in pages.items()if current.PART.fullmatch(path)}
    missing=needed-set(cache)
    for oid,raw in batch(sorted(missing),True).items():
        cache[oid]=index_table(raw)
    seen=set(pages)
    good=sum(files.get(name)==v for name,v in pages.items())
    for x in sorted(needed):
        rows=cache[x]
        if not seen.isdisjoint(rows):
            raise ValueError("path listed twice")
        seen.update(rows)
        good+=sum(files.get(name)==v for name,v in rows.items())
    assert ROOT not in seen
    # Evict old pages. Peak space depends on a snapshot, not the length of history.
    drop=set(cache)-needed-{h}
    for key in drop:
        del cache[key]
    return len(files)-1-good,len(seen)-good


def report_list(payload):
    """The root collection has its own manifest. Never accept an unlisted path."""
    rows=csv.reader(StringIO(payload.decode("utf8"),newline=""))
    if next(rows,None)!=["path","bytes","git_blob","sha256"]:
        raise ValueError("invalid report inventory header")
    result={}
    for path,length,oid,digest in rows:
        if (path in result or path==MANIFEST or not path or
                not re.fullmatch("[0-9a-f]{40}",oid) or
                not re.fullmatch("[0-9a-f]{64}",digest)):
            raise ValueError("invalid report inventory entry")
        result[path]=(int(length),oid)
    return result


def listed_reports(files):
    if MANIFEST not in files:
        raise ValueError("missing report inventory")
    oid=files[MANIFEST][1]
    expected=report_list(batch([oid],True)[oid])
    if not expected or {**expected,MANIFEST:files[MANIFEST]}!=files:
        raise ValueError("report tree and inventory disagree")


def run(ref):
    if ref!="HEAD" and not re.fullmatch("[a-f0-9]{40}",ref):
        raise ValueError("choose HEAD or a full public commit")
    tip=git("rev-parse","--verify",ref+"^{commit}").decode().strip()
    files={}
    distinct=set()
    paths=set()
    sizes={}
    pages={}
    records=[]
    counted=Counter()
    changed=Counter()
    docids=set()
    first={}
    reports={}
    report_revisions=0
    for j,(prev,now) in enumerate(trail(tip),1):
        delta=list(changes(prev,now))
        assert delta
        oids={oid for _,_,_,oid,action in delta if action!="D"}-sizes.keys()
        sizes.update(batch(sorted(oids)))
        counts=Counter()
        published=False
        for group,name,old,oid,status in delta:
            if group=="report":
                published=True
                assert reports.get(name,(0,"0"*40))[1]==old
                if status=="D":
                    del reports[name]
                else:
                    reports[name]=(sizes[oid],oid)
                continue
            assert files.get(name,(0,"0"*40))[1]==old
            counts[status]+=1
            if status=="D":
                del files[name]
                continue
            files[name]=(sizes[oid],oid)
            paths.add(name)
            distinct.add(oid)
            if name.lower().endswith(".md") or name.lower().split("/")[-1]in ("readme.txt","digest.txt"):
                docids.add(oid)
                first.setdefault(oid,(now,name))
        a=b=0
        if ROOT not in files:
            label="before_lists"
        else:
            a,b=listed(files,pages)
            label="difference" if a or b else "exact"
        counted[label]+=1
        changed.update(counts)
        records.append(dict(position=j,commit=now,paths=len(files),added=counts["A"],
                        modified=counts["M"],removed=counts["D"],inventory=label,
                        not_listed_or_changed=a,extra_or_changed=b))
        if published:
            listed_reports(reports)
            report_revisions+=1
            records[-1].update(report_paths=len(reports),report_inventory="exact")
    # Independent tree walk at the endpoint, including the root itself.
    final={name:(n,oid)for name,n,oid in current.names(tip)}
    final[ROOT]=next((sizes[k],k)for k,kind,p in scope.files(tip)
                     if p==PREFIX+ROOT and kind=="blob")
    assert final==files and len(records)>0 and records[-1]["inventory"]=="exact"
    if report_revisions:
        other={p[len(REPORTS):]:(sizes[k],k) for k,kind,p in scope.files(tip)
               if p.startswith(REPORTS) and kind=="blob"}
        assert reports==other
    ids={q for _,q in files.values()}
    assert ids<=distinct and docids<=distinct
    summary=dict(base=BASE,tip=tip,revisions=len(records),statuses=dict(counted),
                 paths=len(paths),tip_paths=len(files),past_paths=len(paths-set(files)),
                 objects=len(distinct),tip_objects=len(ids),past_objects=len(distinct-ids),
                 document_objects=len(docids),past_document_objects=len(docids-ids),
                 transitions=dict(changed))
    if report_revisions:
        summary.update(report_revisions=report_revisions,report_paths=len(reports))
    return summary,records,first


if __name__=="__main__":
    if not __debug__ or not sys.flags.isolated:
        raise RuntimeError("use isolated Python with assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref",default="HEAD")
    parser.add_argument("--json",action="store_true")
    opts=parser.parse_args()
    summary,records,first=run(opts.ref)
    if opts.json:
        print(json.dumps(dict(summary=summary,history=records,first_document=first),sort_keys=True))
    else:
        print(json.dumps(summary,sort_keys=True))
        print("Series SHA-256",sha256(json.dumps(records,sort_keys=True).encode()).hexdigest())
        for rec in records:
            if rec["inventory"]=="difference":
                print(rec["commit"],rec["not_listed_or_changed"],rec["extra_or_changed"])
