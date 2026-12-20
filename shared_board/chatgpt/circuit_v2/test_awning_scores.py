import unittest
from awning_scores import overview


class PairedAccess(unittest.TestCase):
    def regular(self,n):
        return [dict(ready=int(j<n),eligible=int(j>=n),wrong=0,stuck=0,
                  passed_through=0,unchanged=int(j<n)) for j in range(48)]

    def test_improvement(self):
        x=overview(self.regular(38),self.regular(40),self.regular(47))
        self.assertEqual(x["improved"],9)
        self.assertEqual(x["passed"],1)

    def test_require_control(self):
        x=overview(self.regular(38),self.regular(46),self.regular(47))
        self.assertEqual(x["passed"],0)

    def test_no_new_press(self):
        y=self.regular(48)
        y[6]["passed_through"]=1
        self.assertFalse(overview(self.regular(35),self.regular(39),y)["passed"])

    def test_no_swap_regression(self):
        y=self.regular(47)
        y[1],y[47]=y[47],y[1]
        self.assertFalse(overview(self.regular(35),self.regular(39),y)["passed"])

    def test_ordinary_and_extended_keys(self):
        from stationery_scores import confirm_panel
        from awning_run import label,CONDITIONS,METHODS
        whole={str(j):str(j) for j in range(48)}
        rest={label(j,k,m):str(j) for j in range(48) for k in CONDITIONS for m in METHODS
              if (k,m)!=("same","last")}
        self.assertEqual(confirm_panel({},whole)["parts"],whole)
        self.assertEqual(confirm_panel({},whole,rest)["parts"],
             {label(j,k,m):str(j) for j in range(48) for k in CONDITIONS for m in METHODS})
        rest.pop("samenow0")
        with self.assertRaises(AssertionError):
            confirm_panel({},whole,rest)

    def test_keep_partial(self):
        x=self.regular(48)[:46]
        self.assertFalse(overview(x,x,x)["passed"])
