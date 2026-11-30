"""Colab orchestration: finite searches, inner-only calibration, OOF and refit."""
import copy
from itertools import product
from pathlib import Path
from time import monotonic
import numpy as np
from .data import Dataset,load_dataset,audit,key,read_jsonl
from .splits import make_folds,inner_folds,check_folds,ordered,validate_oof,fold_datasets
from .runtime import (Run,atomic_json,load_json,fingerprint,file_hash,environment,require_colab_gpu)
from .evaluation import ReferenceScorer,OfficialScorer,sense_distributions,adjacent_jsd,pair_errors
from .encoding import frozen_embeddings,pin_model
from .induction import calibrate,apply_calibration,jaccard,split_singletons
from .training import (CrossEncoder,sample_pairs,definition_examples,candidate_edges,
                       completed_history,training_identity,retire_completed_payloads)
from .experiments import (nested_oof,choose_threshold,prediction_rows,induce,by_word_matrices,
                          apply_decision,choose_policy)
from .artifacts import write_jsonl,register,result_table,export_submission
from .s2_metrics import score_diagnostics,score_rows


def source_hash():
    return fingerprint({p.name:file_hash(p) for p in Path(__file__).parent.glob('*.py')})


def dataset_hash(ds):
    return fingerprint({'schema':2,'rows':ds.rows,'definitions':ds.definitions})


def load_init_adapter(model, path):
    """Load a trusted LoRA adapter (same base model) into a fresh CrossEncoder."""
    import torch
    manifest = load_json(Path(path) / 'model_manifest.json')
    if manifest['spec']['name'] != model.spec['name']:
        raise ValueError('Initial adapter uses a different base model')
    model._load_model_state(torch.load(Path(path) / 'weights.pt', map_location='cpu', weights_only=True))


def get_scorer(config):
    official = config.get('official_scorer')
    return OfficialScorer(**official) if official else ReferenceScorer()


def prepare(config):
    ds = load_dataset(config['data_dir'],labels=True)
    subset = load_dataset(config['subset_dir']) if config.get('subset_dir') else None
    output = Path(config['persistent_dir'])
    report = audit(ds,subset)
    count_path=Path(config['data_dir'])/'usages_count.tsv'
    if count_path.exists():
        import csv
        from collections import Counter
        actual=Counter((r['word'],r['period_label']) for r in ds.rows)
        with count_path.open(encoding='utf-8-sig',newline='') as f:
            counts=list(csv.DictReader(f,delimiter='\t'))
        for row in counts:
            for period,count in row.items():
                if period!='word' and int(count)!=actual[row['word'],period]: raise ValueError('usages_count.tsv disagrees with actual usages')
        report['sampling_count_file']='aligned'
    atomic_json(output/'reports'/config['language']/'data_audit.json',report)
    split_path = output/'splits'/config['language']/'word_folds.json'
    identity = dataset_hash(ds.unlabeled())
    if split_path.exists():
        record = load_json(split_path)
        if record['words']!=ds.words or record['seed']!=config.get('split_seed',42) or len(record['folds'])!=config.get('outer_folds',5): raise ValueError('Persisted folds differ from data/config; use a new output root')
        folds = record['folds']
    else:
        folds = make_folds(ds.words,n=config.get('outer_folds',5),seed=config.get('split_seed',42))
        record = {'words':ds.words,'seed':config.get('split_seed',42),'folds':folds}
        atomic_json(split_path,record)
    check_folds(ds.words,folds)
    scorer = get_scorer(config)
    atomic_json(output/'reports'/config['language']/'scorer_manifest.json',{'status':scorer.status,'version':scorer.version,'data_hash':identity,
                'source':'https://www.changeiskey.org/event/2027-semeval/','official_package':config.get('official_scorer'),
                'submission_validator':'not acquired','partial_language_eligibility':'not verified'})
    return ds,folds,report


def _pairs_for_calibration(ds,limit=2000,seed=42):
    return sample_pairs(ds.rows,limit,seed)


def _matrix_samples(ds,matrices,pairs):
    positions = {w:{key(r):i for i,r in enumerate([r for r in ds.rows if r['word']==w])} for w in ds.words}
    return [matrices[p['word']][positions[p['word']][key(p['left'])],positions[p['word']][key(p['right'])]] for p in pairs]


class InductionSelector:
    def __init__(self,ds,signals,scorer,config,experiment_id,directory=None,model_spec=None,training_config=None,seed=42):
        self.ds,self.signals,self.scorer,self.config,self.experiment_id = ds,signals,scorer,config,experiment_id
        self.directory = Path(directory or '.')
        self.model_spec,self.training_config,self.seed = model_spec,training_config,seed

    @property
    def has_pair(self): return self.experiment_id in ('S1-04','S1-05')

    def _signal_names(self):
        if self.experiment_id in ('S1-05', 'S1-06'):
            return ['lexeme', 'durel']
        return ['durel' if self.experiment_id=='S1-02' else 'lexeme']

    def _matrices(self,train,valid,model_choice,tag,restore=False):
        names = self._signal_names()
        pretrained = self.config.get('pair_pretrained')
        if self.experiment_id == 'S1-06':
            return {w: [self.signals[name][w] for name in names] for w in valid.words}, None
        if not self.has_pair:
            return {w:self.signals[names[0]][w] for w in valid.words},None
        directory = self.directory/'pair_models'/tag/fingerprint(model_choice)[:12]
        cache_path=directory/'signals.json'
        cache_identity=fingerprint({'train':dataset_hash(train),'valid':dataset_hash(valid),'choice':model_choice,'spec':self.model_spec,
                                    'config':self.training_config,'seed':self.seed,'packages':environment()['packages'],
                                    'signals':{name:{w:m.tolist() for w,m in values.items() if w in train.words+valid.words} for name,values in self.signals.items()}})
        if cache_path.exists():
            cached=load_json(cache_path)
            if cached['identity']!=cache_identity: raise ValueError('Pair signal cache identity mismatch')
            if tag.startswith('select-') and not pretrained: retire_completed_payloads(directory,keep_weights=False)
            return {w:[np.array(m) for m in components] for w,components in cached['matrices'].items()},cached['metadata']
        pairs = _pairs_for_calibration(train,self.config.get('pair_limit',2000),self.seed)
        cfg = {**self.training_config,'learning_rate':model_choice.get('learning_rate',(self.training_config.get('learning_rates') or [2e-5])[0])}
        if pretrained:
            manifest = load_json(Path(pretrained) / 'model_manifest.json')
            if manifest['spec']['name'] != self.model_spec['name']:
                raise ValueError('Pretrained pair model uses a different base model')
            import torch
            model = CrossEncoder(manifest['spec'], {**cfg, 'lora': True}, self.seed)
            model._load_model_state(torch.load(Path(pretrained) / 'weights.pt',
                                               map_location='cpu', weights_only=True))
        else:
            model = CrossEncoder(self.model_spec,cfg,self.seed,
                                 restore_dir=directory if restore else None)
        try:
            if not restore and not pretrained:
                model.fit(pairs,directory,model_choice['epochs'],self.seed)
            raw = model.predict(pairs)
            targets = [p['target'] for p in pairs]
            pair_cal = calibrate(raw,targets)
            calibrations = {name:calibrate(_matrix_samples(train,self.signals[name],pairs),targets) for name in names}
            matrices = {}
            for word in valid.words:
                base = self.signals[names[0]][word]
                rows = [r for r in valid.rows if r['word']==word]
                edges = candidate_edges(base,self.config.get('neighbors',12),self.config.get('boundary_width',.1),.5,self.config.get('all_pairs',False))
                examples = [{'word':word,'left':rows[i],'right':rows[j],'target':0,'weight':1.} for i,j in edges]
                pair_matrix = apply_calibration(base,calibrations[names[0]])
                values = apply_calibration(model.predict(examples),pair_cal)
                for (i,j),v in zip(edges,values): pair_matrix[i,j]=pair_matrix[j,i]=v
                matrices[word] = [apply_calibration(self.signals[name][word],calibrations[name]) for name in names]+[pair_matrix]
                for m in matrices[word]: np.fill_diagonal(m,1.)
            metadata = {'model_path':str(directory.resolve()),'spec':self.model_spec,'config':cfg,'pair_calibration':pair_cal,'calibrations':calibrations,'names':names}
            atomic_json(directory/'signal_manifest.json',metadata)
            atomic_json(cache_path,{'identity':cache_identity,'metadata':metadata,'matrices':{w:[m.tolist() for m in components] for w,components in matrices.items()}})
            if tag.startswith('select-') and not pretrained: retire_completed_payloads(directory,keep_weights=False)
            return matrices,metadata
        finally: model.close()

    def _grid(self):
        overlaps = [None]+self.config.get('overlap_thresholds',[.7,.8,.9]) if self.experiment_id in ('S1-02','S1-03','S1-05') else [None]
        if self.experiment_id == 'S1-06':
            weights = self.config.get('fusion_weights', [[1,0],[0,1],[.5,.5]])
        elif self.experiment_id == 'S1-04':
            weights = self.config.get('fusion_weights', [[.5,.5]])
        elif self.experiment_id == 'S1-05':
            weights = self.config.get('three_signal_weights', [[1/3]*3])
        else:
            weights = [None]
        bases = [{'threshold':t,'mode':'absolute'} for t in self.config.get('thresholds',[.3])]
        bases += [{'quantile':q,'mode':'quantile_distance'} for q in self.config.get('quantile_thresholds',[])]
        min_clusters = self.config.get('min_clusters')
        choices = []
        for o,w in product(overlaps,weights):
            for method in self.config.get('methods',['average']):
                if method == 'silhouette':
                    choices.append({'threshold':None,'mode':'silhouette','overlap':o,
                                    'weights':w,'method':'silhouette','min_clusters':min_clusters})
                elif method == 'stability':
                    choices.append({'threshold':None,'mode':'stability','overlap':o,
                                    'weights':w,'method':'stability','min_clusters':min_clusters})
                else:
                    choices += [{**base,'overlap':o,'weights':w,'method':method,
                                 'min_clusters':min_clusters} for base in bases]
            choices += [{'threshold':None,'mode':'kclusters','overlap':o,'weights':w,
                         'method':'kclusters','k':int(k),'min_clusters':min_clusters}
                        for k in self.config.get('k_values',[])]
        return choices

    def _combine(self,matrices,choice):
        if self.experiment_id == 'S1-06':
            weights = np.asarray(choice['weights'], float)
            if (np.any(weights < 0) or not np.isfinite(weights).all() or weights.sum() <= 0
                    or any(len(components) != len(weights) for components in matrices.values())):
                raise ValueError('Invalid frozen fusion weights')
            return {w: sum(a * m for a, m in zip(weights / weights.sum(), components))
                    for w, components in matrices.items()}
        if not self.has_pair: return matrices
        weights = np.asarray(choice['weights'],float)
        if np.any(weights<0) or not np.isfinite(weights).all() or weights.sum()<=0 or any(len(components)!=len(weights) for components in matrices.values()): raise ValueError('Invalid similarity fusion weights')
        return {w:sum(a*m for a,m in zip(weights/weights.sum(),components)) for w,components in matrices.items()}

    def select(self,train,folds):
        if self.experiment_id=='S1-00': return {'threshold':None,'method':'average','overlap':None}
        objective = self.config.get('objective','bcubed_f1')
        if objective=='spearman_1b' and isinstance(self.scorer,ReferenceScorer):
            raise ValueError('Reference scorer has no verified 1b objective')
        grid = self._grid()
        models = ([{'epochs':e,'learning_rate':lr} for e,lr in product(self.config.get('pair_epochs',[2,4]),self.config.get('pair_learning_rates',[2e-5]))]
                  if self.has_pair and not self.config.get('pair_pretrained') else [{}])
        best,trace = None,[]
        for model_choice in models:
            all_predictions = [[] for _ in grid]
            for fold in folds:
                tr,va = train.select(fold['train']),train.select(fold['valid'])
                tag='select-'+fingerprint({'train':tr.words,'valid':va.words})[:12]
                matrices,_ = self._matrices(tr,va.unlabeled(),model_choice,tag)
                for i,choice in enumerate(grid):
                    all_predictions[i] += induce(va.unlabeled(),self._combine(matrices,choice),choice)
            for choice,pred in zip(grid,all_predictions):
                metrics = self.scorer.score(train.rows,ordered(train.rows,pred),None)
                if objective == 'combined':
                    bcubed = metrics.get('bcubed_f1'); spearman = metrics.get('spearman_1b')
                    weights = self.config.get('combination_weights', {'bcubed_f1': .5, 'spearman_1b': .5})
                    score = (weights['bcubed_f1'] * bcubed + weights['spearman_1b'] * spearman
                             if bcubed is not None and spearman is not None else None)
                else:
                    score = metrics.get(objective)
                trace.append({'choice':choice,'model_choice':model_choice,'score':score,
                              'bcubed_f1':metrics.get('bcubed_f1'),'spearman_1b':metrics.get('spearman_1b')})
                if score is None or not np.isfinite(score): continue
                if best is None or score>best[0]+1e-12: best=(score,{**choice,'model_choice':model_choice})
        self.directory.mkdir(parents=True,exist_ok=True)
        if best is None:
            atomic_json(self.directory/('selection-'+fingerprint(train.words)[:12]+'.json'),{'train_words':train.words,'trace':trace,'selected':None})
            raise ValueError(f'No scorable candidates for {objective}')
        atomic_json(self.directory/('selection-'+fingerprint(train.words)[:12]+'.json'),{'train_words':train.words,'trace':trace,'selected':best[1]})
        return best[1]

    def predict(self,train,valid,choice,fold):
        if self.experiment_id=='S1-00': return prediction_rows(valid.rows,[[0] for _ in valid.rows])
        matrices,metadata = self._matrices(train,valid,choice.get('model_choice',{}),'refit-'+str(fold))
        if metadata: atomic_json(self.directory/f'refit-{fold}.json',metadata)
        combined = self._combine(matrices,choice)
        predictions = induce(valid,combined,choice)
        if self.config.get('split_singletons'):
            predictions = split_singletons(predictions,combined,2)
        return predictions


class ClassifierSelector:
    def __init__(self,model_specs,config,directory,seed=42,ensemble=False,scorer=None):
        self.models,self.config,self.directory,self.seed,self.ensemble = model_specs,config,Path(directory),seed,ensemble
        self.scorer=scorer or ReferenceScorer()
        self.followup = config.get('score_followup',False)
        self.rule = config.get('decision_rule','calibrated')
        if self.rule not in ('calibrated','raw') or (self.rule=='raw' and not self.followup):
            raise ValueError('Invalid classifier decision rule')
        self.policies = tuple(config.get('decision_policies',['global']))
        if not set(self.policies) <= {'global','quantile','otsu','gmm','zscore'} or not self.policies:
            raise ValueError('Invalid decision policy')
        if self.followup and (ensemble or len(model_specs)!=1):
            raise ValueError('Subtask 2 score diagnostics require a single classifier')

    def _threshold(self, rows, logits, probabilities):
        values, grid = (logits, None) if self.rule=='raw' else (probabilities, self.config['threshold_grid'])
        return choose_threshold(rows,values,grid,scorer=self.scorer)

    def _values(self, logits, probabilities):
        return logits if self.rule=='raw' else probabilities

    def _inner_member(self,train,folds,spec):
        cfg = self.config
        best,trace = None,[]
        for lr,balance in product(cfg['learning_rates'],cfg.get('balancing',['none','word'])):
            setting = {**cfg,'learning_rate':lr,'balance':balance,'selection_scorer':{'status':self.scorer.status,'version':self.scorer.version}}
            histories,valid_rows = [],[]
            for fold in folds:
                tr,va = fold_datasets(train, fold)
                valid_rows += va.rows
                fit_key = {'train':tr.words,'valid':va.words,'spec':spec,'setting':setting}
                if fold.get('unit') == 'sample':
                    fit_key.update(train_keys=list(map(key, tr.rows)), valid_keys=list(map(key, va.rows)))
                directory = self.directory/'inner'/fingerprint(fit_key)[:16]
                examples,validation=definition_examples(tr,balance),definition_examples(va)
                identity=training_identity(examples,spec,setting,cfg.get('max_epochs',8),self.seed,validation)
                history=completed_history(directory,identity)
                if history is not None:
                    retire_completed_payloads(directory,keep_weights=False)
                    histories.append(history)
                    continue
                model = CrossEncoder(spec,setting,self.seed)
                try:
                    if setting.get('init_adapter'):
                        load_init_adapter(model, setting['init_adapter'])
                    history = model.fit(examples,directory,cfg.get('max_epochs',8),self.seed,validation=validation,
                                        metric=lambda z:self._threshold(va.rows,z,1/(1+np.exp(-np.clip(z,-30,30))))[1],keep_model=False)
                    histories.append(history)
                finally: model.close()
            common_epochs = sorted(set.intersection(*(set(h) for h in histories)),key=int)
            for epoch in common_epochs:
                logits = np.concatenate([h[epoch]['logits'] for h in histories])
                calibration = calibrate(logits,[r['label2'] for r in valid_rows])
                probabilities = apply_calibration(logits,calibration)
                values = self._values(logits, probabilities)
                policy = choose_policy(valid_rows, values, self.scorer, self.policies)
                score = policy['inner_score']
                trace.append({'lr':lr,'balance':balance,'epochs':int(epoch),'score':score,'policy':policy})
                if best is None or score>best[0]+1e-12:
                    probabilities = {key(r):float(p) for r,p in zip(valid_rows,probabilities)}
                    raw = {key(r):float(z) for r,z in zip(valid_rows,logits)}
                    best=(score,{'spec':spec,'config':setting,'epochs':int(epoch),'calibration':calibration,
                                 'policy':policy,'threshold':policy.get('threshold'),'inner_score':score},probabilities,raw)
        if best is None: raise RuntimeError('No common inner epochs; inspect training history')
        return best,trace

    def select(self,train,folds):
        members,probabilities,logits,traces = [],[],[],[]
        for spec in self.models:
            result,trace = self._inner_member(train,folds,spec)
            members.append(result[1]); probabilities.append(np.array([result[2][key(r)] for r in train.rows])); traces.append(trace)
            logits.append(np.array([result[3][key(r)] for r in train.rows]))
        size = len(members)
        weights = np.eye(size).tolist()
        if self.ensemble and size>1:
            weights += [[1/size]*size]
            for i in range(size):
                for j in range(i+1,size):
                    w=[0.]*size; w[i]=w[j]=.5; weights.append(w)
        best=None
        for w in weights:
            combined = sum(a*p for a,p in zip(w,probabilities))
            policy = choose_policy(train.rows, self._values(logits[0], combined), self.scorer, self.policies)
            if best is None or policy['inner_score']>best[0]+1e-12:
                best=(policy['inner_score'],w,policy)
        selected = {'members':members,'weights':best[1],'policy':best[2],'decision_rule':self.rule,
                    'threshold':best[2].get('threshold'),'inner_score':best[0]}
        if self.followup:
            rules = {}
            for name, values, grid in (('raw',logits[0],None),('calibrated',probabilities[0],self.config['threshold_grid'])):
                threshold,score = choose_threshold(train.rows,values,grid,scorer=self.scorer)
                rules[name] = {'threshold':threshold,'inner_score':score}
            selected.update(decision_rule=self.rule,alternatives=rules)
        inner_oof = [{'word':r['word'],'sentence_id':r['sentence_id'],'probabilities':[float(p[i]) for p in probabilities]}
                     for i,r in enumerate(train.rows)]
        if self.followup:
            for row,logit in zip(inner_oof,logits[0]): row['raw_logit'] = float(logit)
        self.directory.mkdir(parents=True,exist_ok=True)
        atomic_json(self.directory/('selection-'+fingerprint(train.words)[:12]+'.json'),{'selected':selected,'traces':traces,
                    'inner_oof':inner_oof})
        return selected

    def predict(self,train,valid,choice,fold):
        probability = np.zeros(len(valid.rows))
        paths=[]
        for index,(weight,member) in enumerate(zip(choice['weights'],choice['members'])):
            if weight==0: paths.append(None); continue
            directory = self.directory/f'refit-{fold}'/str(index)
            model = CrossEncoder(member['spec'],member['config'],self.seed)
            try:
                if member['config'].get('init_adapter'):
                    load_init_adapter(model, member['config']['init_adapter'])
                model.fit(definition_examples(train,member['config']['balance']),directory,member['epochs'],self.seed)
                logits = model.predict(definition_examples(valid))
                probability += weight*apply_calibration(logits,member['calibration'])
                paths.append(str(directory.resolve()))
            finally: model.close()
        atomic_json(self.directory/f'refit-{fold}.json',{'choice':choice,'model_paths':paths})
        decision = logits if self.rule=='raw' else probability
        labels = apply_decision(choice, valid.rows, decision)
        if self.followup and fold!='final':
            for name,values in (('raw',logits),('calibrated',probability)):
                alternative = choice.get('alternatives',{}).get(name,{})
                records = score_rows(valid.rows,fold,logits,probability,values,
                                     alternative.get('threshold',choice.get('threshold',0.)))
                if name == self.rule:
                    for record,label in zip(records,labels): record['label']=int(label)
                write_jsonl(self.directory.parent/'continuous_scores'/name/f'fold-{fold}.jsonl',records)
        return prediction_rows(valid.rows,labels)


def _frozen_signals(ds,config,experiment_id):
    names = (['lexeme','durel'] if experiment_id in ('S1-05','S1-06')
             else ['durel'] if experiment_id=='S1-02' else ['lexeme'])
    signals={}
    for name in names:
        vectors = frozen_embeddings(ds.unlabeled().rows,config['models'][name],config['cache_dir'],config['induction'].get('max_length',128),config['induction'].get('batch_size',16))
        signals[name] = by_word_matrices(ds.rows,vectors)
    return signals


def _selector(ds,config,experiment_id,directory,scorer,seed):
    if experiment_id.startswith('S1'):
        signals = {} if experiment_id=='S1-00' else _frozen_signals(ds,config,experiment_id)
        return InductionSelector(ds,signals,scorer,config['induction'],experiment_id,directory,config['models'].get('xlmr_base'),config['classification'],seed)
    model_names = {'S2-01':['xlmr_base'],'S2-02':['xlmr_large'],'S2-03':['kb_bert'],'S2-04':config.get('ensemble_members',['xlmr_base','xlmr_large','kb_bert'])}
    if experiment_id not in model_names: raise ValueError('Unknown experiment ID')
    return ClassifierSelector([config['models'][name] for name in model_names[experiment_id]],config['classification'],directory,seed,ensemble=experiment_id=='S2-04',scorer=scorer)


def _resolve_models(config,experiment_id,run):
    needs = {'S1-00':[],'S1-01':['lexeme'],'S1-02':['durel'],'S1-03':['lexeme'],'S1-04':['lexeme','xlmr_base'],
             'S1-05':['lexeme','durel','xlmr_base'],'S1-06':['lexeme','durel'],'S2-00':[],'S2-01':['xlmr_base'],'S2-02':['xlmr_large'],'S2-03':['kb_bert'],
             'S2-04':config.get('ensemble_members',['xlmr_base','xlmr_large','kb_bert'])}[experiment_id]
    path=run.path/'model_lock.json'; lock=load_json(path) if path.exists() else {}
    result=copy.deepcopy(config)
    for name in needs:
        result['models'][name]=pin_model(config['models'][name],lock)
        atomic_json(path,lock)
    manifest=load_json(run.path/'manifest.json'); manifest['models']={name:result['models'][name] for name in needs}
    atomic_json(run.path/'manifest.json',manifest)
    return result


def _diagnostics(ds,pred,task,run,scorer):
    metrics = scorer.score(ds.rows,pred if task==1 else None,pred if task==2 else None)
    atomic_json(run.path/'metrics.json',metrics)
    import csv
    per_word=metrics.get('per_word',{})
    with (run.path/'per_word_metrics.csv').open('w',encoding='utf8',newline='') as f:
        writer=csv.writer(f); writer.writerow(['word','metric','value'])
        for metric,values in per_word.items():
            for w,v in values.items(): writer.writerow([w,metric,v])
    if task==1:
        dist=sense_distributions(ds.rows,pred)
        atomic_json(run.path/'period_distributions.json',dist)
        atomic_json(run.path/'diagnostic_adjacent_jsd.json',adjacent_jsd(dist))
        atomic_json(run.path/'cluster_summary.json',{w:{'clusters':len({x for r in pred if r['word']==w for x in r['label']}),
                    'multi_ratio':sum(len(r['label'])>1 for r in pred if r['word']==w)/sum(r['word']==w for r in pred)} for w in ds.words})
        write_jsonl(run.path/'errors.jsonl',pair_errors(ds.rows,pred))
    else:
        ordered_pred=ordered(ds.rows,pred)
        write_jsonl(run.path/'errors.jsonl',[{'word':r['word'],'sentence_id':r['sentence_id'],'text':r['text'],'gold':r['label2'],'prediction':p['label']} for r,p in zip(ds.rows,ordered_pred) if r['label2']!=p['label']])
    return metrics


def run_experiment(config,experiment_id,seed=42,resume_run=None):
    ds,folds,_=prepare(config)
    scorer=get_scorer(config)
    cfg={**copy.deepcopy(config),'experiment_id':experiment_id,'seed':seed}
    data_hash,split_hash=dataset_hash(ds),fingerprint(folds)
    run=Run(resume_run) if resume_run else Run.create(Path(config['persistent_dir'])/'runs',config['language'],cfg,data_hash,split_hash)
    manifest=load_json(run.path/'manifest.json')
    if manifest['config_hash']!=fingerprint(cfg) or manifest['data_hash']!=data_hash or manifest['split_hash']!=split_hash:
        raise ValueError('Resume run identity mismatch')
    if manifest['status']=='complete':
        register(Path(config['persistent_dir'])/'registry',run.path,load_json(run.path/'metrics.json'))
        return run.path
    scorer_identity={'status':scorer.status,'version':scorer.version}
    if 'scorer' in manifest and manifest['scorer']!=scorer_identity: raise ValueError('Scorer changed; start a new run or rescore saved predictions')
    manifest['scorer']=scorer_identity
    atomic_json(run.path/'manifest.json',manifest)
    atomic_json(run.path/'source.json',{'sha256':source_hash()}) if not (run.path/'source.json').exists() else None
    if load_json(run.path/'source.json')['sha256']!=source_hash(): raise ValueError('Source changed; start a new run instead of resuming old code')
    task=1 if experiment_id.startswith('S1') else 2
    if experiment_id not in ('S1-00','S2-00'):
        _require_smoke(config,ds)
        cfg=_resolve_models(cfg,experiment_id,run)
    print(f'Experiment {experiment_id}, seed={seed}, outer={len(folds)}, inner=4, output={run.path}',flush=True)
    if experiment_id=='S2-00':
        for constant in (0,1):
            pred=prediction_rows(ds.rows,[constant]*len(ds.rows))
            atomic_json(run.path/f'constant-{constant}-metrics.json',scorer.score(ds.rows,None,pred))
        # Constant chosen inside outer train words; outer holdouts never select it.
        def select(train,inner):
            scores=[scorer.score(train.rows,None,prediction_rows(train.rows,[c]*len(train.rows)))['mean_word_f1_subtask2'] for c in (0,1)]
            return {'constant':int(scores[1]>scores[0])}
        def predict(train,valid,choice,fold): return prediction_rows(valid.rows,[choice['constant']]*len(valid.rows))
    else:
        selector=_selector(ds,cfg,experiment_id,run.path/'models',scorer,seed)
        select,predict=selector.select,selector.predict
    followup = experiment_id in ('S2-01','S2-02','S2-03') and cfg['classification'].get('score_followup',False)
    if followup:
        import torch
        torch.cuda.reset_peak_memory_stats()
        started = monotonic()
    def save_fold(fold,pred,choice):
        write_jsonl(run.path/'oof_predictions'/f'fold-{fold["id"]}.jsonl',pred)
        atomic_json(run.path/'selections'/f'fold-{fold["id"]}.json',choice)
    pred,selections=nested_oof(ds,select,predict,folds,save_fold)
    write_jsonl(run.path/'oof_predictions'/'all.jsonl',pred)
    atomic_json(run.path/'selections.json',selections)
    metrics=_diagnostics(ds,pred,task,run,scorer)
    if followup:
        comparison = {}
        for name in ('raw','calibrated'):
            rows = [row for fold in folds for row in read_jsonl(run.path/'continuous_scores'/name/f'fold-{fold["id"]}.jsonl')]
            comparison[name] = score_diagnostics(ds.rows,rows)
            labels = prediction_rows(rows,[r['label'] for r in rows])
            comparison[name]['scorer_f1'] = scorer.score(ds.rows,None,labels)['mean_word_f1_subtask2']
            comparison[name]['folds'] = {str(f['id']):score_diagnostics(ds.select(f['valid']).rows,
                [r for r in rows if r['fold']==f['id']])['mean_word_f1'] for f in folds}
        atomic_json(run.path/'score_comparison.json',{'decision_rule':selector.rule,'policies':comparison,
                    'elapsed_seconds_this_session':monotonic()-started,'peak_allocated_mib_this_session':torch.cuda.max_memory_allocated()/2**20})
    run.complete(metrics)
    register(Path(config['persistent_dir'])/'registry',run.path,metrics)
    result_table(Path(config['persistent_dir'])/'runs',Path(config['persistent_dir'])/'reports'/config['language']/'results.csv')
    return run.path


def _require_smoke(config,ds):
    env=require_colab_gpu()
    smoke_path=_smoke_report_path(config)
    if not smoke_path.exists() or load_json(smoke_path)['source_hash']!=source_hash() or load_json(smoke_path)['data_hash']!=dataset_hash(ds):
        raise RuntimeError('Run smoke(config) successfully with this source and data before full experiments')
    if load_json(smoke_path)['environment']['packages']!=env['packages']:
        raise RuntimeError('Packages changed since smoke; repeat smoke before full experiments')
    if load_json(smoke_path).get('lora',False)!=config['classification'].get('lora',False): raise RuntimeError('LoRA mode changed; run smoke with this candidate first')
    return env


def _smoke_report_path(config):
    name = 'smoke_success_lora.json' if config['classification'].get('lora', False) else 'smoke_success.json'
    return Path(config['persistent_dir'])/'reports'/config['language']/name


def refit(config,experiment_id=None,seed=None,resume_run=None,selected_run=None):
    """Bind full-data refit to one completed OOF method and immutable model commits."""
    selected_run=selected_run or config.get('selected_oof_run')
    if not selected_run: raise ValueError('Select a complete OOF run with selected_run; an experiment ID alone is insufficient')
    selected_path=Path(selected_run).resolve(); selected=load_json(selected_path/'manifest.json')
    if selected['status']!='complete' or selected['purpose']!='oof': raise ValueError('Selected source must be a complete OOF run')
    if experiment_id and experiment_id!=selected['config']['experiment_id']: raise ValueError('Selected OOF method differs from requested experiment')
    cfg=copy.deepcopy(selected['config'])
    for field in ('data_dir','subset_dir','persistent_dir','cache_dir'):
        if field in config: cfg[field]=config[field]
    cfg['models'].update(selected.get('models',{}))
    cfg['selected_oof_run']=str(selected_path)
    cfg['seed']=selected['config']['seed'] if seed is None else seed
    experiment_id,seed=cfg['experiment_id'],cfg['seed']
    ds,folds,_=prepare(cfg); scorer=get_scorer(cfg)
    if dataset_hash(ds)!=selected['data_hash'] or fingerprint(folds)!=selected['split_hash']: raise ValueError('Selected candidate data/definitions/folds differ')
    selected_metrics=load_json(selected_path/'metrics.json')
    if selected_metrics['scorer_status']!=scorer.status or selected_metrics['scorer_version']!=scorer.version: raise ValueError('Selected candidate scorer changed; align/re-score before refit')
    if (selected_path/'source.json').exists() and load_json(selected_path/'source.json')['sha256']!=source_hash(): raise ValueError('Candidate source changed; repeat OOF before final refit')
    if experiment_id not in ('S1-00','S2-00'): _require_smoke(cfg,ds)
    run=Run(resume_run) if resume_run else Run.create(Path(cfg['persistent_dir'])/'runs',cfg['language'],cfg,dataset_hash(ds),fingerprint(folds),purpose='final_refit')
    manifest=load_json(run.path/'manifest.json')
    if manifest['config_hash']!=fingerprint(cfg) or manifest['data_hash']!=dataset_hash(ds) or manifest['split_hash']!=fingerprint(folds) or manifest['purpose']!='final_refit':
        raise ValueError('Final-refit resume identity mismatch')
    if manifest['status']=='complete': return run.path
    source_path=run.path/'source.json'
    if not source_path.exists(): atomic_json(source_path,{'sha256':source_hash()})
    if load_json(source_path)['sha256']!=source_hash(): raise ValueError('Source changed; start a new final-refit run')
    if experiment_id not in ('S1-00','S2-00'): cfg=_resolve_models(cfg,experiment_id,run)
    atomic_json(run.path/'resolved_config.json',cfg)
    if experiment_id=='S1-00': choice={'threshold':None,'method':'average','overlap':None}
    elif experiment_id=='S2-00':
        scores=[scorer.score(ds.rows,None,prediction_rows(ds.rows,[c]*len(ds.rows)))['mean_word_f1_subtask2'] for c in (0,1)]
        choice={'constant':int(scores[1]>scores[0])}
    else:
        selector=_selector(ds,cfg,experiment_id,run.path/'models',scorer,seed)
        choice=selector.select(ds,folds)
        # Prediction is disposable; models and selected settings persist under refit-final.
        selector.predict(ds,ds.unlabeled(),choice,'final')
    atomic_json(run.path/'final_choice.json',choice)
    run.complete({'scorer_status':scorer.status,'scorer_version':scorer.version,'purpose':'final_refit','note':'No training-set score used as OOF estimate'})
    return run.path


def predict_final(run_path,input_dir):
    run=Run(run_path); manifest=load_json(run.path/'manifest.json')
    if manifest['status']!='complete' or manifest['purpose']!='final_refit': raise ValueError('Require complete final-refit run')
    cfg=load_json(run.path/'resolved_config.json'); experiment_id=cfg['experiment_id']
    incoming=load_dataset(input_dir).unlabeled(); choice=load_json(run.path/'final_choice.json')
    if experiment_id=='S1-00': return incoming,prediction_rows(incoming.rows,[[0] for _ in incoming.rows])
    if experiment_id=='S2-00': return incoming,prediction_rows(incoming.rows,[choice['constant']]*len(incoming.rows))
    require_colab_gpu()
    if experiment_id.startswith('S2'):
        meta=load_json(run.path/'models/refit-final.json'); probs=np.zeros(len(incoming.rows))
        for weight,member,path in zip(choice['weights'],choice['members'],meta['model_paths']):
            if not weight: continue
            model=CrossEncoder(member['spec'],member['config'],cfg['seed'],restore_dir=path)
            try:
                logits=model.predict(definition_examples(incoming))
                probs+=weight*(logits if choice.get('decision_rule','calibrated')=='raw' else apply_calibration(logits,member['calibration']))
            finally: model.close()
        return incoming,prediction_rows(incoming.rows,apply_decision(choice,incoming.rows,probs))
    signals=_frozen_signals(incoming,cfg,experiment_id)
    selector=InductionSelector(incoming,signals,None,cfg['induction'],experiment_id)
    if selector.experiment_id == 'S1-06':
        names = selector._signal_names()
        matrices = {w: [signals[name][w] for name in names] for w in incoming.words}
        matrices = selector._combine(matrices, choice)
    elif not selector.has_pair:
        matrices={w:signals[selector._signal_names()[0]][w] for w in incoming.words}
    else:
        meta=load_json(run.path/'models/refit-final.json')
        model=CrossEncoder(meta['spec'],meta['config'],cfg['seed'],restore_dir=meta['model_path'])
        try:
            matrices={}
            for w in incoming.words:
                names=meta['names']; base=signals[names[0]][w]
                rows=[r for r in incoming.rows if r['word']==w]
                edges=candidate_edges(base,cfg['induction'].get('neighbors',12),cfg['induction'].get('boundary_width',.1),.5,cfg['induction'].get('all_pairs',False))
                pair=apply_calibration(base,meta['calibrations'][names[0]])
                values=apply_calibration(model.predict([{'word':w,'left':rows[i],'right':rows[j],'target':0} for i,j in edges]),meta['pair_calibration'])
                for (i,j),v in zip(edges,values): pair[i,j]=pair[j,i]=v
                components=[apply_calibration(signals[name][w],meta['calibrations'][name]) for name in names]+[pair]
                for m in components: np.fill_diagonal(m,1.)
                matrices[w]=components
            matrices=selector._combine(matrices,choice)
        finally: model.close()
    predictions = induce(incoming,matrices,choice)
    if cfg['induction'].get('split_singletons'):
        predictions = split_singletons(predictions, matrices, 2)
    return incoming,predictions


def export_final(subtask1_run,subtask2_run,input_dir,directory,language='SV'):
    for path,prefix in ((subtask1_run,'S1'),(subtask2_run,'S2')):
        manifest=load_json(Path(path)/'manifest.json')
        if manifest['language']!=language or not manifest['config']['experiment_id'].startswith(prefix): raise ValueError('Wrong language/task for final model')
    one,pred1=predict_final(subtask1_run,input_dir)
    two,pred2=predict_final(subtask2_run,input_dir)
    if one!=two: raise ValueError('Input usages/definitions changed between predictions')
    archive=export_submission(one.rows,pred1,pred2,directory,language)
    atomic_json(Path(directory)/'export_manifest.json',{'subtask1_run':str(subtask1_run),'subtask2_run':str(subtask2_run),
                'input_hash':dataset_hash(one),'records':len(one.rows),'format_status':'internal schema checked; official validator unavailable'})
    return archive


def smoke(config):
    """Actual GPU check; an interrupted run is rebuilt as a fresh training object."""
    env=require_colab_gpu(); ds,folds,_=prepare(config)
    output=Path(config['persistent_dir'])/'smoke'/config['language']
    run=Run.create(output,'checks',{'mode':'smoke','source_hash':source_hash()},dataset_hash(ds),fingerprint(folds),purpose='smoke')
    cfg=_resolve_models(config,'S1-04',run)
    rows=[]
    for w in ds.words[:2]: rows += [r for r in ds.rows if r['word']==w][:8]
    small=Dataset(rows,{w:ds.definitions[w] for w in ds.words[:2]})
    vectors=frozen_embeddings(small.unlabeled().rows,cfg['models']['lexeme'],cfg['cache_dir'],128,2)
    train_cfg={**cfg['classification'],'learning_rate':cfg['classification']['learning_rates'][0],'effective_batch_size':8,'micro_batch_size':2,'balance':'none'}
    directory=run.path/'resume_check'
    examples=definition_examples(small)
    model=CrossEncoder(cfg['models']['xlmr_base'],train_cfg,42)
    try: interrupted=model.fit(examples,directory,epochs=2,seed=42,stop_after_steps=1)
    finally: model.close()
    checkpoint_dir = directory/'checkpoints'
    checkpoint_bytes = (checkpoint_dir/load_json(checkpoint_dir/'latest.json')['file']).stat().st_size
    model=CrossEncoder(cfg['models']['xlmr_base'],train_cfg,42)
    try:
        model.fit(examples,directory,epochs=2,seed=42)
        logits=model.predict(definition_examples(small.unlabeled()))
    finally: model.close()
    finished=load_json(directory/'finished.json')
    model_manifest=load_json(directory/'model_manifest.json')
    if train_cfg.get('lora') and not model_manifest['lora_grad_verified']: raise RuntimeError('LoRA smoke did not verify adapter gradients')
    if interrupted['interrupted_step']!=1 or finished['step']!=4: raise RuntimeError('Smoke resume steps are not continuous')
    weights_bytes = (directory/'weights.pt').stat().st_size
    if train_cfg.get('lora'):
        restored = CrossEncoder(cfg['models']['xlmr_base'], train_cfg, 42, restore_dir=directory)
        try:
            restored_logits = restored.predict(definition_examples(small.unlabeled()))
        finally:
            restored.close()
        np.testing.assert_allclose(restored_logits, logits, rtol=1e-4, atol=1e-4)
    pred1=induce(small.unlabeled(),by_word_matrices(rows,vectors),{'threshold':.4})
    pred2=prediction_rows(rows,(logits>=0).astype(int).tolist())
    archive=export_submission(rows,pred1,pred2,run.path/'submission',config['language'])
    success={'data_hash':dataset_hash(ds),'source_hash':source_hash(),'environment':env,'run_path':str(run.path),'resumed_from_step':1,'final_step':finished['step'],'export':str(archive),
             'lora':train_cfg.get('lora',False),'lora_grad_verified':model_manifest['lora_grad_verified'],
             'checkpoint_bytes':checkpoint_bytes,'weights_bytes':weights_bytes}
    atomic_json(_smoke_report_path(config),success)
    run.complete(success)
    return success


def run_selected(config):
    selected=config.get('selected_experiments',[])
    allowed=[]
    for ident in selected:
        switch = 'run_frozen_baselines' if ident in ('S1-00','S1-01','S1-02','S2-00') else 'run_subtask1_training' if ident in ('S1-03','S1-04') else 'run_subtask2_training' if ident in ('S2-01','S2-02','S2-03') else 'run_ensembles'
        if config.get(switch,False): allowed.append(ident)
    print({'selected':selected,'enabled':allowed,'seeds':config.get('active_seeds',[42]),'persistent_dir':config['persistent_dir']},flush=True)
    paths=[]
    for ident in allowed:
        for seed in config.get('active_seeds',[42]): paths.append(run_experiment(config,ident,seed))
    return paths


def summarize_seeds(root,destination):
    """Keep every run and report distributions; never select the luckiest seed."""
    from .artifacts import METRICS
    groups={}
    for path in sorted(Path(root).glob('*/*/manifest.json')):
        m=load_json(path)
        if m['status']!='complete' or m['purpose']!='oof': continue
        metrics=load_json(path.parent/'metrics.json')
        cfg=m['config']
        method={'experiment_id':cfg['experiment_id'],'ensemble_members':cfg.get('ensemble_members') if cfg['experiment_id']=='S2-04' else None}
        if cfg['experiment_id'].startswith('S1'): method['induction']=cfg.get('induction',{})
        if cfg['experiment_id'].startswith('S2') or cfg['experiment_id'] in ('S1-04','S1-05'): method['classification']=cfg.get('classification',{})
        source=load_json(path.parent/'source.json')['sha256'] if (path.parent/'source.json').exists() else m.get('source_hash','unrecorded')
        protocol = {'method':method,'source':source,'data':m['data_hash'],'splits':m['split_hash'],'status':metrics['scorer_status'],
                    'scorer':metrics['scorer_version'],'models':m.get('models',{})}
        if cfg.get('classification',{}).get('score_followup'): protocol['packages'] = m.get('environment',{}).get('packages',{})
        ident=fingerprint(protocol)
        group=groups.setdefault(ident,{'experiment_id':cfg['experiment_id'],'protocol':ident,'runs':[],'metrics':{}})
        group['runs'].append({'run_id':m['run_id'],'seed':m['config']['seed'],'metrics':{k:metrics.get(k) for k in METRICS}})
    for group in groups.values():
        for metric in METRICS:
            per_seed={}
            for r in group['runs']:
                if r['metrics'][metric] is not None: per_seed.setdefault(str(r['seed']),[]).append(r['metrics'][metric])
            values=[float(np.mean(v)) for v in per_seed.values()]
            if values: group['metrics'][metric]={'n':len(values),'mean':float(np.mean(values)),'std':float(np.std(values)),'min':min(values),'max':max(values)}
            if values: group['metrics'][metric]['by_seed']={k:{'mean':float(np.mean(v)),'replicates':v} for k,v in per_seed.items()}
        group['unique_seeds']=sorted({r['seed'] for r in group['runs']})
    result=list(groups.values()); atomic_json(destination,result)
    return result


def rescore_run(run_path,config):
    """Re-evaluate saved OOF with a new scorer, preserving the original run."""
    old=Run(run_path); manifest=load_json(old.path/'manifest.json')
    if manifest['status']!='complete' or manifest['purpose']!='oof': raise ValueError('Need complete OOF run')
    ds,folds,_=prepare(config)
    if dataset_hash(ds)!=manifest['data_hash'] or fingerprint(folds)!=manifest['split_hash']: raise ValueError('Re-scoring data/definitions/folds changed')
    cfg={**manifest['config'],'official_scorer':config.get('official_scorer'),'rescore_of':str(old.path.resolve())}
    run=Run.create(Path(config['persistent_dir'])/'runs',manifest['language'],cfg,manifest['data_hash'],manifest['split_hash'])
    new_manifest=load_json(run.path/'manifest.json'); new_manifest['models']=manifest.get('models',{}); atomic_json(run.path/'manifest.json',new_manifest)
    if (old.path/'source.json').exists(): atomic_json(run.path/'source.json',load_json(old.path/'source.json'))
    pred=read_jsonl(old.path/'oof_predictions/all.jsonl')
    write_jsonl(run.path/'oof_predictions/all.jsonl',pred)
    metrics=_diagnostics(ds,pred,1 if cfg['experiment_id'].startswith('S1') else 2,run,get_scorer(config))
    run.complete(metrics); register(Path(config['persistent_dir'])/'registry',run.path,metrics)
    result_table(Path(config['persistent_dir'])/'runs',Path(config['persistent_dir'])/'reports'/config['language']/'results.csv')
    summarize_seeds(Path(config['persistent_dir'])/'runs',Path(config['persistent_dir'])/'reports'/config['language']/'seed_summary.json')
    return run.path


def plot_run(run_path):
    """Save static per-word scores and distribution plots, with gaps masked."""
    import matplotlib.pyplot as plt
    run_path=Path(run_path); metrics=load_json(run_path/'metrics.json')
    output=run_path/'figures'; output.mkdir(exist_ok=True)
    for name,values in metrics.get('per_word',{}).items():
        fig,ax=plt.subplots(figsize=(10,4)); ax.bar(list(values),list(values.values())); ax.set_ylim(0,1)
        ax.set_title(name+' ('+metrics['scorer_status']+')'); ax.tick_params(axis='x',rotation=40)
        fig.tight_layout(); fig.savefig(output/(name+'.png'),dpi=150); plt.close(fig)
    dist_path=run_path/'period_distributions.json'
    if dist_path.exists():
        for index,(word,periods) in enumerate(load_json(dist_path).items()):
            first=next((d for d in periods.values() if d is not None),{})
            labels=list(first)
            values=np.array([[float('nan') if d is None else d[l] for d in periods.values()] for l in labels])
            fig,ax=plt.subplots(figsize=(10,4)); image=ax.imshow(np.ma.masked_invalid(values),aspect='auto',vmin=0,vmax=1)
            ax.set_xticks(range(len(periods)),list(periods),rotation=45,ha='right'); ax.set_yticks(range(len(labels)),labels)
            ax.set_title(word+' (blank = no samples)'); fig.colorbar(image,ax=ax); fig.tight_layout()
            fig.savefig(output/f'distributions-{index}.png',dpi=150); plt.close(fig)
    return sorted(output.glob('*.png'))
