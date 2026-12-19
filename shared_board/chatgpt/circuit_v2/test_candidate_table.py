"""Missing checks and shortened panels may never become a pass."""
import unittest
import candidate_table as c


class Candidates(unittest.TestCase):
    def test_timing_columns(self):
        summary={}
        wall=dict(n="3772",ticks="1886",p95="26.4",p99="31",missed="3700",verified="")
        c.count_times(summary,[],[wall])
        self.assertEqual(summary["large_p95"],26.4)
        self.assertNotIn("large_clock_ok",summary)
        self.assertNotIn("small_clock_ok",summary)
        small=dict(ticks="3000",compared="3994",equal="True",max_gap=".001",
                   host_p95="16",host_p99="19",host_missed="5")
        c.count_times(summary,[small],[dict(wall,verified="True")])
        self.assertFalse(summary["small_clock_ok"])
        self.assertTrue(summary["large_clock_ok"])
        with self.assertRaises(AssertionError):
            c.count_times({},[],[dict(wall,n="1886")])

    def test_full_gate_requires_complete_panel(self):
        one=dict(panel="0",primary="7",name="13",erased="0",complete="12",negative="16",
                 unsafe="0",changed="0")
        row=dict(n="8",approved="16",primary="7",change="7",original="5",full="12",
                 protected="16",name="13",erased="0",all_four="5",unsafe="0",blocks="0",
                 changed="0",unverified="0",complete_set="False",pass_gate="")
        data={}
        c.count_atlas(data,[one],[row])
        self.assertEqual(data["atlas_primary"],"7/8")
        self.assertEqual(data["atlas_protected"],"16/16")
        self.assertEqual(data["atlas_name"],"13/16")
        self.assertNotIn("atlas_pass",data)
        with self.assertRaises(AssertionError):
            c.count_atlas({},[one],[dict(row,pass_gate="True")])
        with self.assertRaises(AssertionError):
            c.count_atlas({},[one,one],[row])
        with self.assertRaises(AssertionError):
            c.count_atlas({},[one],[dict(row,name="14")])
        complete={k:str(13*int(v)) for k,v in row.items() if v.isdigit()}
        c.count_atlas(data,[dict(one,panel=str(i)) for i in range(13)],
                      [dict(complete,complete_set="True",pass_gate="False")])
        self.assertEqual(data["atlas_primary"],"91/104")
        self.assertEqual(data["atlas_pass"],"False")
