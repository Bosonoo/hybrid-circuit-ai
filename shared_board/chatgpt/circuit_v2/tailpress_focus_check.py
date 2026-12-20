"""Offline browser verification of the selected TAILPRESS visual visit."""
from pathlib import Path
import sys
import argparse
import json
import os
import shutil
import subprocess

sys.path.insert(0,str(Path(__file__).resolve().parent))
from tailpress_page import template
from quarto_focus_check import TEST

def check(root,name,node,chrome):
    assert name=="tovek_writing"
    file=root/"private_readings"/(name+".html")
    a,b=template().split("__DATA__")
    page=file.read_text(encoding="utf8")
    assert page.startswith(a) and page.endswith(b)
    raw=page[len(a):-len(b)]
    assert not any(ch in raw for ch in ("<",">","&"))
    d=json.loads(raw)
    assert d["scenes"][0]["submitted"] and d["scenes"][0]["lost"]
    assert sum(len(r["checks"]) for r in d["scenes"] if r)==d["info"]["frames"]
    assert d["info"]==json.loads((root/"v2tailpressfocus/result.json").read_bytes())
    assert d["comparison"]==json.loads((root/"v2tailpressfocus/settings.json").read_bytes())["counts"]
    env=dict(os.environ,LOCAL_RESULT=str(file.resolve()),TEST_BIN=str(chrome))
    subprocess.run([node,"-"],env=env,input=TEST.encode(),check=True,timeout=160)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("--name",default="tovek_writing")
    cli.add_argument("--node",default=shutil.which("node"))
    cli.add_argument("--chrome",type=Path,required=True)
    check(**vars(cli.parse_args()))
