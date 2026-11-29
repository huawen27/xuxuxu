import tempfile
import unittest
from pathlib import Path
from semeval_task3.runtime import atomic_json,load_json
from semeval_task3.packaging import safe_extract
from semeval_task3.pipeline import summarize_seeds


class SafetyTests(unittest.TestCase):
    def test_zip_cannot_escape_workspace(self):
        import zipfile
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); archive=root/'bad.zip'
            with zipfile.ZipFile(archive,'w') as z: z.writestr('../escape.txt','bad')
            with self.assertRaises(ValueError): safe_extract(archive,root/'out')
            self.assertFalse((root/'escape.txt').exists())

    def test_seed_summary_does_not_hide_low_scoring_seeds(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            for i,(seed,score) in enumerate([(42,.8),(17,.6),(2026,.4)]):
                run=root/'SV'/str(i)
                atomic_json(run/'manifest.json',{'status':'complete','purpose':'oof','language':'SV','split_hash':'s','data_hash':'d','config':{'experiment_id':'S2-01','seed':seed,'active_seeds':[seed]},'run_id':str(i)})
                atomic_json(run/'metrics.json',{'scorer_status':'reference/unverified','scorer_version':'r','mean_word_f1_subtask2':score})
            results=summarize_seeds(root,root/'summary.json')
            self.assertEqual(len(results),1)
            self.assertAlmostEqual(results[0]['metrics']['mean_word_f1_subtask2']['mean'],.6)
            self.assertEqual(results[0]['metrics']['mean_word_f1_subtask2']['n'],3)


if __name__=='__main__': unittest.main()
