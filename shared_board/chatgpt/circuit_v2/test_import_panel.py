import json
import unittest
import import_panel as imp


class TestEvidenceBoundary(unittest.TestCase):
    def test_names_local_only(self):
        expected=("v2atlasgreet3p02cut","v2atlasgreet3p02join",21850219)
        self.assertEqual(imp.plan("greet",3,2),expected)
        self.assertEqual(imp.plan("caser",1,-1)[-1],15331517)
        for case in (("other",2,1),("greet",0,1),("case",3,13),("salute",3,-2)):
            with self.assertRaises(ValueError):
                imp.plan(*case)

    def test_json_boundary(self):
        for record in (b'{"a":1,"a":2}',b'{"a":NaN}',b'{"a":"../any"}',b'{"a":"bad\\u0000data"}',
                       b'{"a":"some@thing"}',b'{"a":"bad\\u0009value"}',b'{"../../bad":0}'):
            with self.assertRaises(ValueError):
                imp.read_only(record)
        clean=dict(asked="Q: Red?\nA: ",made=True,count=32,example=["Us",None,0.1])
        self.assertEqual(imp.read_only(json.dumps(clean).encode()),clean)
