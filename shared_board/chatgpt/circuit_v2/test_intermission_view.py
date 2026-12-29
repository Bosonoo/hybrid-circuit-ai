"""Verify the private, script-free comparison against every replayed synthetic turn."""
from html.parser import HTMLParser
from pathlib import Path
import hashlib,sys,unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import intermission_view as v


class Inspect(HTMLParser):
    def __init__(self):
        super().__init__()
        self.words=[]
        self.anchors=[]
        self.links=[]
        self.cards=[]
        self.target=None

    def handle_starttag(self,tag,attrs):
        assert tag in ("html head meta title style body main aside h1 h2 h3 p div article b strong "
                       "nav a span section header dl dt dd small details summary table thead tr th "
                       "tbody td footer i").split()
        for k,value in attrs:
            assert k in ("id","class","content","lang","charset","name","http-equiv","aria-label",
                         "href","colspan")
            if k=="id":self.anchors.append(value)
            if k=="href":
                assert value.startswith("#")
                self.links.append(value[1:])
        if tag=="td":self.target=self.words
        if tag=="p"and dict(attrs).get("class")=="story":self.target=self.cards

    def handle_data(self,text):
        if self.target is not None:
            self.target.append(text)
            self.target=None


@unittest.skipUnless(__name__=="__main__"and len(sys.argv)==3,"needs the local paired visit files")
class Check(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root=Path(sys.argv[1])
        cls.seed=int(sys.argv[2])
        cls.data=v.capture(cls.root,cls.seed)

    def test_exact(self):
        contents=v.render(self.seed,self.data)
        sha=hashlib.sha256(contents).hexdigest()
        dest=self.root/v.OUTPUT/f"desk-{self.seed}-{sha[:12]}.html"
        self.assertEqual(contents,dest.read_bytes())
        parser=Inspect()
        parser.feed(contents.decode("utf-8"))
        parser.close()
        self.assertEqual(len(parser.anchors),13)
        self.assertEqual(set(parser.links),set(parser.anchors))
        self.assertEqual(parser.words,[turn[2]or "Silent"for group in self.data
                         for row in zip(*(e["turns"]for e in group),strict=True)for turn in row])
        self.assertEqual(parser.cards,[msg or "Silent"for group in self.data for g in group
                               for k,_,msg,*_ in g["turns"] if k=="story"])
        self.assertEqual(len(parser.cards),36)
        self.assertEqual(len(parser.words),264)

    def test_mismatch(self):
        original=v.file
        def corrupt(*args):
            x=original(*args)
            x["proof"]["turns"][0]["heard"]="Other instruction"
            return x
        with patch.object(v,"file",corrupt),self.assertRaises(AssertionError):
            v.capture(self.root,self.seed)


if __name__=="__main__":
    unittest.main(argv=[sys.argv[0]])
