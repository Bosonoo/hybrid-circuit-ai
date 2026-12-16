"""Recount both R3O policies on the new panels with no private data."""
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from ink_radial import OLD,CODE,SALTS,TAGS
from ink_report import OUT,report
from ink_fit import save


if __name__=="__main__":
    for tag in TAGS:
        title=tag+"_fit.json"
        original=json.loads((OUT/"R3O"/title).read_text())
        assert original["tag"]==tag
        before=OUT/OLD/title
        if before.exists():
            assert json.loads(before.read_text())==original
        else:
            save(before,original)
    for name in (OLD,CODE):
        report(name,salts=SALTS)
