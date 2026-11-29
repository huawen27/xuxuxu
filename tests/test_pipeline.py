import tempfile
import unittest
from pathlib import Path
import numpy as np
from semeval_task3.data import Dataset
from semeval_task3.evaluation import ReferenceScorer
from semeval_task3.pipeline import (InductionSelector, ClassifierSelector, prepare, run_experiment,
                                    refit, export_final)
from semeval_task3.runtime import atomic_json,load_json,atomic_write


class PipelineTests(unittest.TestCase):
    def test_frozen_nested_selection_can_predict_unknown_sense_counts(self):
        rows = [dict(word=str(w),sentence_id=str(i),text='x',start=0,end=1,period_label='1',label1=[i//2],label2=i%2) for w in range(10) for i in range(4)]
        ds = Dataset(rows,{str(w):'def' for w in range(10)})
        sim = np.array([[1,.9,.1,.1],[.9,1,.1,.1],[.1,.1,1,.9],[.1,.1,.9,1]])
        selector = InductionSelector(ds,{'lexeme':{w:sim for w in ds.words}},ReferenceScorer(),{'thresholds':[.05,.3,.9],'overlap_thresholds':[.8],'objective':'bcubed_f1'},'S1-01')
        from semeval_task3.splits import inner_folds
        choice = selector.select(ds.select(ds.words[:8]),inner_folds(ds.words[:8]))
        self.assertEqual(choice['threshold'],.3)
        pred = selector.predict(ds.select(ds.words[:8]),ds.select(ds.words[8:]).unlabeled(),choice,0)
        self.assertEqual(pred[0]['label'],pred[1]['label'])
        self.assertNotEqual(pred[0]['label'],pred[2]['label'])
        selector.experiment_id='S1-04'
        with self.assertRaises(ValueError): selector._combine({'w':[sim,sim]}, {'weights':[1,1,1]})

    def test_frozen_fusion_combines_two_signals(self):
        rows = [dict(word='w', sentence_id=str(i), text='x', start=0, end=1,
                     period_label='1', label1=[i//2], label2=i%2) for i in range(4)]
        ds = Dataset(rows, {'w': 'def'})
        first = np.array([[1, .9, 0, 0], [.9, 1, 0, 0], [0, 0, 1, .9], [0, 0, .9, 1.]])
        second = np.array([[1, .8, 0, 0], [.8, 1, 0, 0], [0, 0, 1, .8], [0, 0, .8, 1.]])
        selector = InductionSelector(ds, {'lexeme': {'w': first}, 'durel': {'w': second}},
                                     ReferenceScorer(),
                                     {'fusion_weights': [[1, 0], [0, 1], [.5, .5]],
                                      'thresholds': [.3], 'overlap_thresholds': [None],
                                      'methods': ['average'], 'objective': 'bcubed_f1'},
                                     'S1-06')
        combined = selector._combine({'w': [first, second]}, {'weights': [.5, .5]})
        np.testing.assert_allclose(combined['w'], (first + second) / 2)
        self.assertEqual(len(selector._grid()), 3)

    def test_export_matches_official_evaluator(self):
        import json, subprocess, sys
        project=Path(__file__).resolve().parents[1]
        config=json.loads((project/'configs/sv.yaml').read_text(encoding='utf8'))
        with tempfile.TemporaryDirectory() as td:
            config.update(data_dir=str(project/'dev/SV'), subset_dir=str(project/'input_data_development'),
                          persistent_dir=td, cache_dir=td+'/cache')
            one=run_experiment(config,'S1-00'); two=run_experiment(config,'S2-00')
            final_one=refit(config,selected_run=one); final_two=refit(config,selected_run=two)
            archive=export_final(final_one,final_two,project/'dev/SV',Path(td)/'submission')
            results=Path(td)/'official.json'
            official=project/'third_party/semeval2027_task3_official'
            subprocess.run([sys.executable,'-X','utf8',str(official/'evaluation.py'),str(archive),
                            str(project/'dev'),'-o',str(results)],cwd=official,check=True,
                           capture_output=True,text=True)
            scored=json.loads(results.read_text(encoding='utf-8'))
            self.assertFalse(scored['errors'])
            self.assertAlmostEqual(scored['results']['subtask2']['SV'],
                                   load_json(two/'metrics.json')['mean_word_f1_subtask2'])
            self.assertAlmostEqual(scored['results']['subtask1a']['SV']['fcubed'],
                                   load_json(one/'metrics.json')['bcubed_f1'])

    def test_atomic_failure_preserves_last_complete_value(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)/'pointer.json'; atomic_json(p,{'step':1})
            def fail(f):
                f.write(b'partial'); raise OSError('interrupted')
            with self.assertRaises(OSError): atomic_write(p,fail)
            self.assertEqual(load_json(p),{'step':1})

    def test_real_default_preparation_and_cpu_reference_pipeline(self):
        import json
        project=Path(__file__).resolve().parents[1]
        config=json.loads((project/'configs/sv.yaml').read_text(encoding='utf8'))
        with tempfile.TemporaryDirectory() as td:
            config.update(data_dir=str(project/'dev/SV'),subset_dir=str(project/'input_data_development'),persistent_dir=td,cache_dir=td+'/cache')
            ds,folds,report=prepare(config)
            self.assertEqual(report['sampling_count_file'],'aligned')
            path=run_experiment(config,'S1-00')
            self.assertEqual(load_json(path/'manifest.json')['status'],'complete')
            metrics=load_json(path/'metrics.json')
            self.assertEqual(metrics['scorer_status'],'official/aligned')
            self.assertEqual(metrics['spearman_1b'],0)
            self.assertEqual(len((path/'oof_predictions/all.jsonl').read_text(encoding='utf8').splitlines()),1983)
            from semeval_task3.pipeline import rescore_run
            original=(path/'metrics.json').read_bytes()
            reevaluated=rescore_run(path,config)
            self.assertEqual(original,(path/'metrics.json').read_bytes())
            self.assertEqual(load_json(reevaluated/'metrics.json')['bcubed_f1'],metrics['bcubed_f1'])
            self.assertIn(reevaluated.name,(Path(td)/'reports/SV/results.csv').read_text(encoding='utf8'))


if __name__ == '__main__': unittest.main()
