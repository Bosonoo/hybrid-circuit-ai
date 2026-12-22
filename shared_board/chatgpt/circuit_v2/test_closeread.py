import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from closeread_cases import panel,paths,LETTERS,lock,divergence


def tests():
    line="Jean, will you please pass that blue book to Pat? I saw a little word with him."
    other="Jo and you should never eat the red paint. Ask the dog about Jane."
    a=panel(line,other,6)
    assert set(a)==set(paths("name")) and "other" not in paths("line")
    assert len(a["omit"])==len(line) and a["omit"].startswith("    ,")
    assert "Pat" not in a["eight"] and "paint" in a["tail"] and "Pat" in a["head"]
    for key,n in zip(("one","four","eight","sixteen"),(1,4,8,16)):
        assert len(LETTERS.findall(a[key]))==n
        assert len(a[key])==len(a["own"])
    assert sorted(a["scramble"])==sorted(line) and a==panel(line,other,6)
    assert panel("","B",0)["own"]==""
    assert panel("A long-word","B",0)["eight"]=="A long-word"
    z=lambda x:dict(ids=x,reason="end")
    assert divergence(z([]),z([]))==-1 and divergence(z([8]),z([8,9]))==1
    print("CLOSEREAD",lock())


if __name__=="__main__":
    tests()
