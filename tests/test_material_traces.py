import unittest

from research_protocol.material_traces import flow, lex, surfaces, compare, FAMILIES, profile


class MaterialTest(unittest.TestCase):
    def test_form_year_and_locality(self):
        support = {"rivers":3,"поток":6,"river":7}
        data = surfaces(lex("Поток River Поток River RIVERS ０３.2 rivers (Baker, 2004)"),support)
        self.assertEqual(data["repeat"],{"поток","rivers"})
        self.assertEqual(data["number"],{"03","2004"})
        self.assertEqual(data["year"],{"2004"})
        self.assertIn(("baker","2004"),data["name_year"])
        self.assertIn(("поток","03"),data["reference"])
        self.assertNotIn(("river","03"),data["reference"])
        self.assertNotIn(("поток","2004"),surfaces(lex("Поток "+"м "*10+"2004"),support)["reference"])

    def test_exclusion_is_not_a_zero_observation(self):
        lost = flow({1,2},{1},None,[{2}],0)
        empty = flow({1,2},{1},set(),[{2}],14)
        self.assertNotIn("written",lost)
        self.assertEqual(empty["written"],0)
        self.assertEqual(lost["effective"],0)
        self.assertIsNone(empty["unseen"])
        self.assertIsNone(flow(set(),{1},{1},[set()],5)["effective"])
        a,b = [{0:{k:v for k in FAMILIES}} for v in (lost,empty)]
        c = compare([0],a,b)["number"]
        self.assertEqual(c["written"]["n"],0)
        self.assertEqual(c["effective"]["n"],1)
        self.assertEqual(c["brief"]["equal"],1)

    def test_disjoint_origins_and_match_controls(self):
        row = flow({1,2,3,4},{1,2,5},{1,3,5,6},[set(),{4,5},{3,6}],500)
        self.assertEqual((row["brief"],row["written"],row["through"]),(.5,.5,.25))
        self.assertEqual((row["unseen"],row["density"],row["other"]),(.25,8.,.75))

    def test_document_frequency(self):
        d = {i:{"lang":"en" if i<60 else "ru"} for i in range(120)}
        t = {i:["Soil","soil"] if i<6 or i>=60 else ["rain"] for i in d}
        freq,book = profile(d,t)
        self.assertEqual(freq["en"]["soil"],6)
        self.assertEqual(book[0]["repeat"],{"soil"})
        self.assertEqual(book[60]["repeat"],set())
