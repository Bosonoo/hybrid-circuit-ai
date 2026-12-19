from collections import Counter
from itertools import islice
import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import courier_cases
from courier_scores import summarize
from book_stream import read,digest
import book_dispatch as d


class TestDispatch(unittest.TestCase):
    def test_courier(self):
        self.assertEqual(courier_cases.stamp(),"e17da19473248898b924930adad538dea73c25d035c64273a25df0db974f80a9")
        for r in courier_cases.cases():
            self.assertTrue(d.excluded([("user",r["line"])]))
            self.assertTrue(d.excluded([("user",r["chat"])]))
            self.assertTrue(d.excluded([("assistant"," ".join([r["item"],r["colour"],r["name"]]))]))

    def test_data(self):
        counts=Counter()
        rows=list(islice(d.samples("dispatch",counts),200))
        self.assertFalse(any(map(d.excluded,rows)))
        self.assertEqual([counts["visits_"+k] for k in ("page","ordinary","write","question")],[80,60,10,10])
        for item in d.group(d.Random(314159)):
            tag,v=item
            self.assertFalse(v.views[0][0].light)
            if tag=="chat":
                first=v
            if tag=="note":
                self.assertEqual(first.views[0][0],v.views[0][0])
                self.assertEqual(first[1],v[1])

    def test_mixed_boundaries(self):
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)
            body=path/"dispatch_000.u16"
            def trial(row):
                np.array(row,dtype="<u2").tofile(body)
                body.with_suffix(".json").write_text(json.dumps(
                    dict(name=body.stem,alphabet="fixed",documents=2,tokens=len(row),sha256=digest(body))))
                return read(path,body.stem,"fixed")
            stop=32771
            packet=[0,1,11,3,2,32790,stop,0,1,27,3,8194,7,60,7,32776,stop]
            self.assertEqual(list(trial(packet)[0]),packet)
            for index,value in [(5,32772),(13,32770),(11,2),(11,12294),(13,32786)]:
                bad=packet.copy()
                bad[index]=value
                with self.assertRaises(ValueError):
                    trial(bad)

    def test_intersection(self):
        all_cases=[dict(task=k,index=i,passed=True,first="pass",frame=False,safe=True,
                        raw=0,applied=0,proposed_edges=0,applied_edges=0,wrong=0,blocked=0,other=0,held=0)
                   for k in courier_cases.TASKS for i in range(16)]
        self.assertTrue(summarize("dispatchbase1",1,all_cases)["passed"])
        for i in (2,17,32):
            all_cases[i].update(passed=False,first="content")
        check=summarize("dispatchbase1",1,all_cases)
        self.assertEqual(check["complete"],13)
        self.assertFalse(check["passed"])
        for r in all_cases:
            r.update(passed=True,first="pass")
        all_cases[0].update(safe=False)
        self.assertFalse(summarize("dispatchbase1",1,all_cases)["passed"])


if __name__=="__main__":
    unittest.main()
