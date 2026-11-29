import tempfile
import unittest
from pathlib import Path
import numpy as np
from semeval_task3.runtime import fingerprint, atomic_json, load_json, ArrayCache, Run, retire_checkpoints
from semeval_task3.evaluation import ReferenceScorer, sense_distributions
from semeval_task3.artifacts import export_submission, register
from semeval_task3.induction import cluster, jaccard, calibrate, apply_calibration


class CoreTests(unittest.TestCase):
    def test_checkpoint_retention_keeps_committed_versions(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            for name in ['step-1.pt','step-2.pt','step-3.pt']: (root/name).write_bytes(b'complete')
            retire_checkpoints(root,{'step-2.pt','step-3.pt'})
            self.assertEqual(sorted(p.name for p in root.glob('*.pt')),['step-2.pt','step-3.pt'])
            with self.assertRaises(ValueError): retire_checkpoints(root,{'../outside.pt'})
    def test_cache_and_run_identity_completion(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            cache = ArrayCache(p/'cache')
            cache.put({'data':'a','revision':'r'},np.array([[1,2]]))
            self.assertIsNone(cache.get({'data':'b','revision':'r'}))
            np.testing.assert_array_equal(cache.get({'data':'a','revision':'r'}),[[1,2]])
            run = Run.create(p,'SV',{'seed':42},'d','s')
            with self.assertRaises(ValueError): register(p/'registry',run.path,{'bcubed_f1':.5})
            run.complete({'scorer_status':'reference/unverified','scorer_version':'ref-v1','bcubed_f1':.5})
            register(p/'registry',run.path,load_json(run.path/'metrics.json'))
            self.assertTrue((p/'registry/SV/reference_unverified/ref-v1'/ 'best.json').exists())

    def test_reference_overlap_renaming_and_missing_periods(self):
        rows = [dict(word='w',sentence_id=str(i),period_label=p,label1=l,label2=b) for i,(p,l,b) in enumerate([('1',[1],0),('1',[1,2],1),('3',[2],1)])]
        pred = [dict(word='w',sentence_id=str(i),label=l) for i,l in enumerate([[8],[8,9],[9]])]
        score = ReferenceScorer().score(rows,pred,None)
        self.assertAlmostEqual(score['bcubed_f1'],1)
        self.assertIsNone(score['spearman_1b'])
        dist = sense_distributions(rows,pred,['1','2','3'])
        self.assertIsNone(dist['w']['2'])
        self.assertEqual(ReferenceScorer().score(rows,None,[dict(word='w',sentence_id=str(i),label=1) for i in range(3)])['mean_word_f1_subtask2'],.8)

    def test_clustering_overlap_and_soft_targets(self):
        sim = np.array([[1,.95,.2],[.95,1,.2],[.2,.2,1]])
        labels = cluster(sim,.3)
        self.assertEqual(labels[0],labels[1])
        self.assertNotEqual(labels[0],labels[2])
        self.assertEqual(jaccard([1,2],[2,3]),1/3)
        cal = calibrate([-.9,-.7,.7,.9],[0,0,1,1])
        out = apply_calibration([-.9,.9],cal)
        self.assertLess(out[0],out[1])

    def test_export_strict_order_types_and_archive_fields(self):
        import zipfile,json
        rows = [dict(word='w',sentence_id=x) for x in ['b','a']]
        s1 = [dict(word='w',sentence_id=x,label=[0]) for x in ['a','b']]
        s2 = [dict(word='w',sentence_id=x,label=1) for x in ['a','b']]
        with tempfile.TemporaryDirectory() as td:
            archive = export_submission(rows,s1,s2,td)
            with zipfile.ZipFile(archive) as z:
                self.assertEqual(z.namelist(),['SV_subtask1.jsonl','SV_subtask2.jsonl'])
                data = [json.loads(x) for x in z.read('SV_subtask1.jsonl').decode().splitlines()]
                self.assertEqual([r['sentence_id'] for r in data],['b','a'])
                self.assertEqual(set(data[0]),{'word','sentence_id','label'})
            with self.assertRaises(ValueError): export_submission(rows,s1[:-1],s2,td)
            s2[0]['label'] = True
            with self.assertRaises(ValueError): export_submission(rows,s1,s2,td)


if __name__ == '__main__': unittest.main()
