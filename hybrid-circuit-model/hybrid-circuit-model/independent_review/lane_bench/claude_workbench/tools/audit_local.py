#!/usr/bin/env python3
"""List my working files whose exact content is not in the pushed branch's history.
Usage: audit_local.py OUT.tsv DIR [DIR...]   (file management only; no research numbers)"""
import hashlib, os, sys
def blob_id(p):
    b = open(p, "rb").read()
    return hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest(), len(b)
mine = set(open("/home/claude/scratch/audit/blobs_mine.txt").read().split())
other = set(open("/home/claude/scratch/audit/blobs_other.txt").read().split())
out = open(sys.argv[1], "w")
skip_dirs = {".git", "__pycache__", ".cache", "node_modules", ".claude"}
n = dict(mine=0, other=0, none=0)
for root in sys.argv[2:]:
    for d, ds, fs in os.walk(root):
        ds[:] = [x for x in ds if x not in skip_dirs]
        for f in sorted(fs):
            p = os.path.join(d, f)
            if os.path.islink(p) or not os.path.isfile(p):
                continue
            try:
                h, size = blob_id(p)
            except Exception as e:
                out.write("ERR\t0\t%s\t%s\n" % (p, e)); continue
            where = "mine" if h in mine else "other" if h in other else "none"
            n[where] += 1
            out.write("%s\t%d\t%s\n" % (where, size, p))
print(n)
