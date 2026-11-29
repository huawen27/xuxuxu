import copy
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from semeval_task3.runtime import atomic_json,load_json,fingerprint
from semeval_task3.training import (training_is_terminal,restore_scaler_state,commit_training_result,completed_history)
from semeval_task3.data import load_dataset
from semeval_task3.pipeline import prepare,run_experiment,refit,predict_final,summarize_seeds


class ReviewRegressions(unittest.TestCase):
    def config(self,root):
        project=Path(__file__).resolve().parents[1]
        cfg=json.loads((project/'configs/sv.yaml').read_text(encoding='utf8'))
        cfg.update(data_dir=str(project/'dev/SV'),subset_dir=str(project/'input_data_development'),persistent_dir=str(root),cache_dir=str(root/'cache'))
        return cfg

    def test_definition_identity_and_weightless_final_on_unseen_words(self):
        from semeval_task3.pipeline import dataset_hash
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); cfg=self.config(root)
            ds,_,_=prepare(cfg); before=dataset_hash(ds)
            ds.definitions['kvinna']='changed target definition'
            self.assertNotEqual(before,dataset_hash(ds))
            source=run_experiment(cfg,'S1-00')
            changed=copy.deepcopy(cfg); changed['induction']['thresholds']=[.999]; changed['classification']['lora']=True
            final=refit(changed,selected_run=source)
            resolved=load_json(final/'resolved_config.json')
            self.assertEqual(resolved['induction']['thresholds'],cfg['induction']['thresholds'])
            self.assertFalse(resolved['classification']['lora'])
            incoming=root/'incoming'; incoming.mkdir()
            (incoming/'usages.jsonl').write_text(json.dumps({'word':'unknown','sentence_id':'new','text':'x','start':0,'end':1,'period_label':'2000'})+'\n',encoding='utf8')
            (incoming/'definitions.jsonl').write_text('{"word":"unknown","definition":"new definition"}\n',encoding='utf8')
            _,pred=predict_final(final,incoming)
            self.assertEqual(pred,[{'word':'unknown','sentence_id':'new','label':[0]}])
            binary_source=run_experiment(cfg,'S2-00')
            binary_final=refit(cfg,selected_run=binary_source)
            _,binary=predict_final(binary_final,incoming)
            self.assertIn(binary[0]['label'],[0,1])

    def test_completed_run_resume_replays_registry(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); cfg=self.config(root)
            run=run_experiment(cfg,'S1-00')
            registry=list((root/'registry').rglob('best.json'))[0]
            registry.unlink()
            run_experiment(cfg,'S1-00',resume_run=run)
            self.assertTrue(registry.exists())

    def test_concurrent_registrations_keep_independent_durable_candidates(self):
        from concurrent.futures import ThreadPoolExecutor
        from semeval_task3.runtime import Run
        from semeval_task3.artifacts import register
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); runs=[]
            for score in [.4,.8]:
                run=Run.create(root/'runs','SV',{'seed':42},'data','splits')
                metrics={'scorer_status':'reference/unverified','scorer_version':'ref-v1','bcubed_f1':score}
                run.complete(metrics); runs.append((run,metrics))
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures=[pool.submit(register,root/'registry',run.path,metrics) for run,metrics in runs]
                paths=[f.result() for f in futures]
            self.assertEqual(len(load_json(paths[0])['candidates']),2)
            self.assertEqual(len(list((paths[0].parent/'candidates').glob('*.json'))),2)

    def test_repeated_seed_is_one_observation_and_launch_flags_do_not_split(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            for i,(seed,score) in enumerate([(42,.8),(42,.8),(17,.6),(2026,.4)]):
                run=root/'SV'/str(i)
                cfg={'experiment_id':'S2-01','seed':seed,'mode':'experiments' if i==0 else 'resume','selected_experiments':['S2-01'] if i==0 else ['S1-00','S2-01'],'run_ensembles':i%2==0}
                atomic_json(run/'manifest.json',{'status':'complete','purpose':'oof','language':'SV','config':cfg,'data_hash':'d','split_hash':'s','run_id':str(i)})
                atomic_json(run/'metrics.json',{'scorer_status':'reference/unverified','scorer_version':'r','mean_word_f1_subtask2':score})
            groups=summarize_seeds(root,root/'summary.json')
            self.assertEqual(len(groups),1)
            self.assertEqual(len(groups[0]['runs']),4)
            self.assertAlmostEqual(groups[0]['metrics']['mean_word_f1_subtask2']['mean'],.6)
            self.assertEqual(groups[0]['metrics']['mean_word_f1_subtask2']['n'],3)

    def test_threshold_selection_uses_injected_official_metric(self):
        from semeval_task3.experiments import choose_threshold
        class AlternativeScorer:
            def score(self,rows,one,two):
                labels=[p['label'] for p in two]
                return {'mean_word_f1_subtask2':1.0 if labels==[0,0] else 0.0}
        rows=[dict(word='w',sentence_id=str(i),label2=i) for i in range(2)]
        self.assertEqual(choose_threshold(rows,[.4,.6],[.3,.5,.7],scorer=AlternativeScorer())[0],.7)

    def test_sense_error_examples_are_word_local_and_id_invariant(self):
        from semeval_task3.evaluation import pair_errors
        rows=[dict(word='w',sentence_id=str(i),text=str(i),label1=g) for i,g in enumerate([[1],[1],[2]])]
        pred=[dict(word='w',sentence_id=str(i),label=p) for i,p in enumerate([[10],[11],[11]])]
        errors=pair_errors(rows,pred)
        self.assertEqual([e['error'] for e in errors],['false_split','false_merge'])
        self.assertEqual(len(pair_errors(rows,pred,limit=1)),1)

    def test_replacement_archive_changes_existing_files_atomically(self):
        import zipfile
        from semeval_task3.packaging import extract_versioned
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); archive=root/'package.zip'; dest=root/'project'
            with zipfile.ZipFile(archive,'w') as z: z.writestr('value.txt','first')
            extract_versioned(archive,dest)
            with zipfile.ZipFile(archive,'w') as z: z.writestr('value.txt','second')
            extract_versioned(archive,dest)
            self.assertEqual((dest/'value.txt').read_text(),'second')
            (dest/'.archive-identity.json').unlink()  # Interrupted/unverified tree must be rebuilt.
            (dest/'value.txt').write_text('partial')
            extract_versioned(archive,dest)
            self.assertEqual((dest/'value.txt').read_text(),'second')

    def test_pair_signal_cache_survives_retirement_of_inner_weights(self):
        from unittest.mock import patch
        from semeval_task3.pipeline import InductionSelector
        from semeval_task3.data import Dataset
        from semeval_task3.evaluation import ReferenceScorer
        rows=[dict(word=w,sentence_id=str(i),text='x',start=0,end=1,period_label='1',label1=[i],label2=i) for w in ['a','b'] for i in range(2)]
        ds=Dataset(rows,{'a':'d','b':'d'})
        class SmallBackend:
            def __init__(self,*a,**kw): pass
            def fit(self,examples,directory,*a,**kw):
                directory.mkdir(parents=True,exist_ok=True)
                (directory/'weights.pt').write_bytes(b'weights')
                commit_training_result(directory,{'history':{},'identity':'test','step':1},True)
            def predict(self,examples): return np.linspace(-.5,.5,len(examples))
            def close(self): pass
        with tempfile.TemporaryDirectory() as td:
            signals={'lexeme':{w:np.array([[1,.2],[.2,1]]) for w in ['a','b']}}
            selector=InductionSelector(ds,signals,ReferenceScorer(),{},'S1-04',td,{'name':'fixture','revision':'fixed'},{},42)
            with patch('semeval_task3.pipeline.CrossEncoder',SmallBackend):
                matrices,meta=selector._matrices(ds.select(['a']),ds.select(['b']).unlabeled(),{'learning_rate':1e-5,'epochs':1},'select-test')
            self.assertFalse((Path(meta['model_path'])/'weights.pt').exists())
            with patch('semeval_task3.pipeline.CrossEncoder',side_effect=RuntimeError('should read committed signals')):
                cached,_=selector._matrices(ds.select(['a']),ds.select(['b']).unlabeled(),{'learning_rate':1e-5,'epochs':1},'select-test')
            np.testing.assert_array_equal(cached['b'],matrices['b'])

    def test_undefined_candidate_does_not_abort_official_1b_search(self):
        from semeval_task3.pipeline import InductionSelector
        from semeval_task3.data import Dataset
        from semeval_task3.splits import inner_folds
        rows=[dict(word=str(w),sentence_id=str(i),text='x',start=0,end=1,period_label='1',label1=[i//2],label2=i%2) for w in range(8) for i in range(4)]
        ds=Dataset(rows,{w:'d' for w in sorted({r['word'] for r in rows})})
        sim=np.array([[1,.9,.1,.1],[.9,1,.1,.1],[.1,.1,1,.9],[.1,.1,.9,1]])
        class Scorer:
            def score(self,rows,pred,other):
                word=rows[0]['word']; count=len({v for r in pred if r['word']==word for v in r['label']})
                return {'spearman_1b':.6 if count==2 else None}
        with tempfile.TemporaryDirectory() as td:
            selector=InductionSelector(ds,{'lexeme':{w:sim for w in ds.words}},Scorer(),{'objective':'spearman_1b','thresholds':[.05,.3]},'S1-01',td)
            self.assertEqual(selector.select(ds,inner_folds(ds.words))['threshold'],.3)

    def test_prediction_does_not_reload_missing_official_scorer(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); cfg=self.config(root); cfg.update(experiment_id='S1-01',seed=42,official_scorer={'adapter':'missing.py'})
            run=root/'final'; atomic_json(run/'manifest.json',{'status':'complete','purpose':'final_refit'})
            atomic_json(run/'resolved_config.json',cfg); atomic_json(run/'final_choice.json',{'threshold':.3})
            incoming=root/'incoming'; incoming.mkdir()
            rows=[{'word':'unknown','sentence_id':str(i),'text':'x','start':0,'end':1,'period_label':'1'} for i in range(2)]
            (incoming/'usages.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf8')
            (incoming/'definitions.jsonl').write_text('{"word":"unknown","definition":"d"}\n',encoding='utf8')
            with patch('semeval_task3.pipeline.require_colab_gpu'),patch('semeval_task3.pipeline._frozen_signals',return_value={'lexeme':{'unknown':np.ones((2,2))}}):
                _,pred=predict_final(run,incoming)
            self.assertEqual([r['label'] for r in pred],[[0],[0]])
    def test_completed_inner_trial_retires_payloads_but_keeps_history(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td); (p/'checkpoints').mkdir()
            (p/'checkpoints/step-1.pt').write_bytes(b'optimizer')
            atomic_json(p/'checkpoints/latest.json',{'file':'step-1.pt'})
            (p/'weights.pt').write_bytes(b'model')
            identity={'data':'d'}
            record={'identity':fingerprint(identity),'history':{'1':{'logits':[.2,.3],'score':.5}},'step':1}
            commit_training_result(p,record,keep_weights=False)
            self.assertFalse((p/'weights.pt').exists())
            self.assertFalse(list((p/'checkpoints').iterdir()))
            self.assertEqual(completed_history(p,identity),record['history'])
            with self.assertRaises(ValueError): completed_history(p,{'data':'changed'})

    def test_terminal_early_stop_and_precision_transition(self):
        self.assertTrue(training_is_terminal({'epoch':3,'stale':2},8,2,True))
        self.assertFalse(training_is_terminal({'epoch':3,'stale':2},8,2,False))
        class Scaler:
            def load_state_dict(self,state):
                if not state: raise ValueError('empty enabled scaler state')
                self.state=state
        scaler=Scaler()
        self.assertFalse(restore_scaler_state(scaler,{},'bf16','fp16'))
        self.assertTrue(restore_scaler_state(scaler,{'scale':1024},'fp16','fp16'))
        self.assertEqual(scaler.state,{'scale':1024})


if __name__=='__main__': unittest.main()
