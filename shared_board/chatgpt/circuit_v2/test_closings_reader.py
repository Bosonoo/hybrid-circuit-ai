"""Guard the private reader without needing a trained circuit."""
import json
from pathlib import Path
import sys
import unittest
from html.parser import HTMLParser
sys.path.insert(0,str(Path(__file__).resolve().parent))
from closings_reader import contacts,destination,ROOT,escaped,TOKEN
from longview_cases import scenes


class Capture(HTMLParser):
    def __init__(self):
        super().__init__()
        self.stack=[]
        self.identifiers=set()
        self.tags=[]
        self.last=None

    def handle_starttag(self,name,attrs):
        a=dict(attrs)
        if "id" in a:
            assert a["id"] not in self.identifiers
            self.identifiers.add(a["id"])
        self.tags.append(name)
        assert name not in ("iframe","object","img","embed","form","link","base")
        assert not any(k in a for k in ("href","src","action"))
        if name=="meta" and "content" in a and "http-equiv" in a:
            self.last=a["content"]
        if name not in ("meta","br","hr"):
            self.stack.append(name)

    def handle_endtag(self,name):
        assert self.stack.pop()==name


class Checks(unittest.TestCase):
    def test_script_text(self):
        r={"sample":"</script><button> \\\\ & > \u2028 \u2029"}
        s=escaped(r)
        self.assertFalse(any(k in s for k in "<>&"))
        self.assertEqual(json.loads(s),r)

    def test_unicode_positions(self):
        d=next(iter(scenes()))
        line="\U0001F440 "+d["name"].swapcase()+"'s "+d["obj"]+", "+d["job"]+"."
        n,where=contacts(line,d)
        self.assertEqual(n,3)
        self.assertEqual([a[3] for a in where],[0,1,2])
        buf=line.encode("utf-16-le")
        self.assertEqual([buf[r*2:k*2].decode("utf-16-le") for r,k,_,_ in where],
                         [d["name"].swapcase()+"'s",d["obj"],d["job"]])

    def test_literal_boundaries(self):
        d=next(iter(scenes()))
        total,where=contacts(("x "*900)+d["name"]+" "+d["obj"]+"ish "+d["alt"],d)
        self.assertEqual(total,903)
        self.assertEqual([(t,k) for _,_,t,k in where],[(901,0),(903,4)])

    def test_outside_only(self):
        for bad in ("../x","a/b","x.html","a\\b","case name"):
            with self.assertRaises(ValueError):
                destination(ROOT,bad)
        with self.assertRaises(ValueError):
            destination(ROOT,"study")

    def test_offline_structure(self):
        src=(ROOT/"closings_reader.html").read_text(encoding="utf-8")
        self.assertEqual(src.count(TOKEN),1)
        p=Capture()
        p.feed(src)
        p.close()
        self.assertFalse(p.stack)
        self.assertEqual(p.tags.count("script"),1)
        self.assertIn("default-src 'none'",p.last)
        self.assertTrue({"request","phase","model","draft","answers","probe","receipt"}<=p.identifiers)


if __name__=="__main__":
    unittest.main()
