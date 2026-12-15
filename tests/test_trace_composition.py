import math
import unittest

import numpy as np

from research_protocol.trace_composition import centred, overlap


class CompositionChecks(unittest.TestCase):
    def test_exact_cancellation(self):
        parts = centred(.5,{'a':[.1,.4],'b':[.8,.7]})
        self.assertAlmostEqual(parts['a'],.25)
        self.assertAlmostEqual(parts['b'],-.25)
        parts = centred(.25,{'a':[.2],'b':[.8,.5]})
        self.assertAlmostEqual(sum(parts.values()),math.log(.5))

    def test_simpson_effect(self):
        # Within each stratum the human response is smaller, and overall it is larger.
        a = np.array([.8,.8,.2,.9,.3,.3])
        group = [('A',),('A',),('B',),('A',),('B',),('B',)]
        h = np.arange(6)<3
        w = np.array([[1]*6,[1,5,1,1,1,2],[3,2,1,4,2,3]],float)
        x = overlap(a,w,h,~h,group)
        self.assertAlmostEqual(x['mass'],2/3)
        self.assertAlmostEqual(x['raw'],math.log(.6/.5))
        self.assertAlmostEqual(x['adjusted'],math.log(.5/.6))
        self.assertAlmostEqual(x['interval']['q'][1],x['adjusted'])
        self.assertAlmostEqual(x['composition_point'],x['raw']-x['adjusted'])

    def test_no_extrapolation(self):
        h = np.arange(4)<2
        w = np.ones((4,4))
        v = np.array([.05,.15,.25,.35])
        x = overlap(v,w,h,~h,[(k,) for k in 'abcd'])
        self.assertEqual(x['mass'],0)
        self.assertNotIn('adjusted',x)
        x = overlap(v,w,h,~h,[(k,) for k in 'abbc'])
        self.assertAlmostEqual(x['mass'],.5)
        self.assertAlmostEqual(x['adjusted'],math.log(.15/.25))
