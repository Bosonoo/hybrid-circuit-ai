"""Test the older single inventory and the new inventory of score tables."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import publication as pub


def reject(rows,tables):
    try:pub.check(rows,tables.__getitem__)
    except ValueError:return
    raise AssertionError("unverified change")


def run():
    assert sys.flags.isolated and not sys.flags.optimize
    prior=[("example.py",2,"0"*40)]
    assert pub.check(prior,{pub.OUT:pub.as_csv(prior)}.__getitem__)==1
    old=list(prior)
    old.extend(("metrics/set_%05d.csv"%n,n,"a"*40)for n in range(pub.LIMIT+2))
    pages=pub.parts(old)
    assert len(pages)==3
    refs=[(name,len(b),pub.subprocess.check_output(["git","hash-object","--stdin"],cwd=pub.HERE,input=b).decode().strip())
             for name,b in pages.items()if name!=pub.OUT]
    records=sorted(old+refs)
    assert pub.check(records,pages.__getitem__)==len(old)
    for p in pages:reject(records,{**pages,p:pages[p]+b"\n"})
    reject(sorted(old+refs[:1]),pages)
    reject(records+[("metrics/public_files_42.csv",1,"0"*40)],pages)
    reject(records+[("sample.csv",1,"0"*40)],pages)
    reject(sorted(records+[("metrics/z.csv",1,"0"*40)]),pages)
    reject(old,pages)
    print("exact root, pages and old-format check passed")


if __name__=="__main__":run()
