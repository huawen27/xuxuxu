import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from semeval_task3.data import Dataset
from semeval_task3.runtime import atomic_json, fingerprint, load_json
from semeval_task3.splits import make_folds
from semeval_task3.training import training_identity


SCRIPT = Path(__file__).resolve().parents[1]/'scripts/run_s2_loss_study.py'
SPEC = importlib.util.spec_from_file_location('loss_study', SCRIPT)
STUDY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(STUDY)


class LossStudyTests(unittest.TestCase):
    def test_single_fold_shares_budgets_and_reports_only_held_out_predictions(self):
        words = list('abcdefghij')
        rows = [dict(word=w,sentence_id=f'{w}{g}',label2=g,text=w+' example',start=0,end=1,period_label='example')
                for w in words for g in (0,1)]
        dataset = Dataset(rows,{w:'meaning' for w in words})
        folds = make_folds(words)
        fitting_words = []
        model_calls = []

        def approved(train, directory):
            fitting_words.append(set(train.words))
            return {w:[tuple(dict(r,sentence_id='synthetic-'+r['sentence_id'])
                             for r in train.rows if r['word']==w)[::-1]] for w in train.words}

        class Encoder:
            def __init__(self, spec, config, seed):
                self.spec, self.config = spec, config
                model_calls.append(config['loss'])

            def fit(self, examples, directory, epochs, seed, validation=None, metric=None, keep_model=True):
                if validation:
                    self_validation = validation
                    history = {str(i): {'logits': self.predict(self_validation)} for i in range(1,epochs+1)}
                else:
                    history = {}
                identity = training_identity(examples,self.spec,self.config,epochs,seed,validation)
                atomic_json(directory/'finished.json',{'identity':fingerprint(identity),'step':epochs,
                                                      'optimizer_steps':epochs,'history':history})
                return history

            def predict(self, examples):
                if any('label2' in e['left'] for e in examples):
                    raise AssertionError('Validation examples still contain labels')
                return [-1 if e['left']['sentence_id'].endswith('0') else 1 for e in examples]

            def close(self):
                pass

        config = dict(max_epochs=3,learning_rates=[1e-5,2e-5],lora=True,retry_amp_overflow=True)
        with tempfile.TemporaryDirectory() as tmp, patch.object(STUDY,'CrossEncoder',Encoder), \
                patch.object(STUDY,'reviewed_pairs',side_effect=approved), \
                patch.object(STUDY,'require_colab_gpu',return_value={'packages':{}}):
            study = Path(tmp)
            STUDY.train_study(dataset, folds[:1], study, config, list('ABCD'), fingerprint(folds))
            calls = len(model_calls)
            STUDY.train_study(dataset, folds[:1], study, config, list('ABCD'), fingerprint(folds))
            self.assertEqual(len(model_calls),calls)
            self.assertTrue(all(not set(folds[0]['valid']) & w for w in fitting_words))
            run = study/'runs/fold-0'
            primary, synthetic = [load_json(run/arm/'result.json') for arm in ('A','D')]
            for key in ('learning_rate','epoch'):
                self.assertEqual(primary['selection'][key],synthetic['selection'][key])
            self.assertEqual(primary['outer_steps'],synthetic['outer_steps'])
            self.assertEqual(primary['outer_samples']['repeated_real'],synthetic['outer_samples']['synthetic'])
            STUDY.report_study(dataset,folds[:1],study)
            results = load_json(study/'comparison.json')['arms']
            self.assertEqual(set(results),set('ABCD'))
            self.assertTrue(all(r['metrics']['samples']==4 for r in results.values()))
            with ZipFile(study/'sv-loss-study-analysis.zip') as archive:
                self.assertIn('runs/fold-0/D/scores.jsonl',archive.namelist())


if __name__ == '__main__':
    unittest.main()
