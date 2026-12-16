"""Decode a file read through the browser (vast_run_14_dec.sh enc): python3 dec.py <pasted.txt> <out file>"""
import hashlib
import re
import sys

lines = open(sys.argv[1]).read().split("\n")
while lines and lines[-1].strip() == "":
    lines.pop()
sha = lines.pop().strip()
out = "\n".join("" if ln.strip() == "~e~" else re.sub(r"~(\d+)~", lambda m: " " * int(m.group(1)), ln.strip("\r"))
                for ln in lines) + "\n"
got = hashlib.sha256(out.encode()).hexdigest()
print("sha256 expected", sha)
print("sha256 got     ", got, "MATCH" if got == sha else "DIFFERENT")
if got == sha:
    open(sys.argv[2], "w").write(out)
    print("wrote", sys.argv[2], len(out), "bytes")
else:
    sys.exit(1)
