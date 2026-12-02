import unittest
from copy import deepcopy
from hw3 import mask, rank2, independent_ndcg, score_candidates

class AblationTests(unittest.TestCase):
    def test_mask_preserves_ages_and_active_features(self):
        source=[{'age_days':8,'bands':[0,2,1,1,0,2,None],'date':'2021-05-24'}]
        original=deepcopy(source); result=mask(source)
        self.assertEqual(source,original)
        self.assertEqual(result[0]['bands'],[0,2,None,None,None,None,None])
        self.assertEqual(result[0]['age_days'],8)
        self.assertEqual(result[0]['date'],source[0]['date'])

    def test_inactive_metrics_cannot_change_ablation_order(self):
        ids=[f'A{i:02}' for i in range(50)]
        profile=[[0.,0.,1.]]*7
        features={a:{'bands':[1]*2+[0]*5} for a in ids}
        baseline=rank2(ids,profile,features)
        features[ids[10]]['bands']=[1]*2+[2]*5
        self.assertEqual(rank2(ids,profile,features),baseline)
        self.assertIn(ids[10],score_candidates(ids,profile,features))
        self.assertNotIn(ids[10],baseline)

    def test_uniform_profile_preserves_prior_both_dimensions(self):
        ids=[f'A{i:02}' for i in range(50)]
        features={a:{'bands':[(i+j)%3 for j in range(7)]} for i,a in enumerate(ids)}
        pp=[[1/3]*3 for _ in range(7)]
        self.assertEqual(rank2(ids,pp,features),ids[:10])
        self.assertEqual(score_candidates(ids,pp,features),ids[:10])

    def test_handworked_ndcg(self):
        self.assertAlmostEqual(independent_ndcg(['a','b','c','d'],{'d'}),1/__import__('math').log2(5))
        self.assertEqual(independent_ndcg(['a'],set()),0.)

    def test_active_metrics_have_fixed_total_weight(self):
        ids=[f'A{i:02}' for i in range(50)]
        pp=[[0,0,1]]*7
        features={a:{'bands':[0]*7} for a in ids}
        features[ids[10]]['bands']=[2]*2+[0]*5
        self.assertIn(ids[10],rank2(ids,pp,features))

if __name__=='__main__':unittest.main()
