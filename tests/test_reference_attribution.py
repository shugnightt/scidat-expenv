from itertools import permutations
import unittest

import numpy as np

from research_protocol.reference_attribution import against, contrasts, counts, numeric, STATS


class NegativeReference(unittest.TestCase):
    def test_exact_overlap_count_against_brute_force(self):
        rng=np.random.default_rng(2026121558)
        for k in (1,2,3,5,8,10,20,50):
            for _ in range(10):
                make=lambda: tuple(rng.choice(["a","z","2"],size=32))
                x=make()
                refs=[make(),x,x[4:17],("z",)*32]
                expected=[]
                for seq in refs:
                    touched=set()
                    for i in range(len(x)-k+1):
                        if any(x[i:i+k]==seq[j:j+k] for j in range(len(seq)-k+1)):
                            touched.update(range(i,i+k))
                    expected.append(len(touched))
                self.assertEqual(counts(x,refs,k),expected)

    def test_numbers_are_counted_once_and_exclusions_are_global(self):
        g=("2004","2004","33","7","1978","2x","sample")
        e=[("2004","1978","7","2x"),("33","1978")]
        arr,_=against(g,e,numeric(["33","1978"]))
        np.testing.assert_array_equal(arr[:,STATS.index("numbers")],[1,0])

    def test_complete_reassignment_with_unequal_gaps(self):
        x=np.array([[[1.],[2.],[3.]],[[5.],[4.],[1.]],[[0.],[8.],[9.]]])
        perm=np.array(list(permutations(range(3))))
        actual,other,z=contrasts(x,perm)
        self.assertEqual(actual[0],14)
        self.assertEqual(other[0],9.5)
        self.assertAlmostEqual(z.mean(),0)
        np.testing.assert_allclose(z[0],actual-other)
        for order,score in zip(perm,z):
            a=sum(x[i,j] for i,j in enumerate(order))
            b=sum(x[i,j] for i in range(3) for j in range(3) if j!=order[i])/2
            np.testing.assert_allclose(score,a-b)

    def test_repeated_reference_in_a_draw_fails(self):
        with self.assertRaises(ValueError):
            contrasts(np.zeros((2,2,3)),np.array([[0,0]]))

    def test_empty_reference_fails(self):
        with self.assertRaises(ValueError):
            against(("1",),[("a",),()],set())
