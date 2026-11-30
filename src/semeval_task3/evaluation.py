"""Reference semantics are explicit. Official code is a separately pinned adapter."""
import importlib.util
from pathlib import Path
import numpy as np
from .data import key
from .splits import ordered
from .runtime import file_hash,load_json,text_hash


def pair_errors(rows,predictions,limit=50):
    """Bounded false merges/splits, invariant to sense-ID renaming."""
    pred=ordered(rows,predictions); result=[]
    for word in sorted({r['word'] for r in rows}):
        group=[(r,p) for r,p in zip(rows,pred) if r['word']==word]
        for i,(left,a) in enumerate(group):
            for right,b in group[i+1:]:
                gold_related=bool(set(left['label1'])&set(right['label1']))
                pred_related=bool(set(a['label'])&set(b['label']))
                if gold_related!=pred_related:
                    result.append({'word':word,'left_id':left['sentence_id'],'right_id':right['sentence_id'],
                                   'left_text':left.get('text',''),'right_text':right.get('text',''),
                                   'error':'false_split' if gold_related else 'false_merge'})
                    if len(result)>=limit: return result
    return result


def word_f1(rows,predictions):
    pred = ordered(rows,predictions)
    result = {}
    for w in sorted({r['word'] for r in rows}):
        pairs = [(r['label2'],p['label']) for r,p in zip(rows,pred) if r['word']==w]
        tp = sum(g==p==1 for g,p in pairs)
        denom = sum(g+p for g,p in pairs)
        result[w] = 2*tp/denom if denom else 0.0
    return result


def overlap_bcubed(gold,pred):
    def intersections(labels):
        classes = sorted({x for row in labels for x in row})
        incidence = np.array([[x in row for x in classes] for row in labels],dtype=float)
        return incidence@incidence.T
    g,p = intersections(gold),intersections(pred)
    common = np.minimum(g,p)
    precision = np.divide(common,p,out=np.zeros_like(p),where=p>0)
    recall = np.divide(common,g,out=np.zeros_like(g),where=g>0)
    p = float(np.mean(precision.sum(axis=1)/(p>0).sum(axis=1)))
    r = float(np.mean(recall.sum(axis=1)/(g>0).sum(axis=1)))
    return 2*p*r/(p+r) if p+r else 0.


def sense_distributions(rows,predictions,periods=None):
    pred = ordered(rows,predictions)
    periods = periods or sorted({r['period_label'] for r in rows})
    result = {}
    for w in sorted({r['word'] for r in rows}):
        labels = sorted({l for r,p in zip(rows,pred) if r['word']==w for l in p['label']})
        result[w] = {}
        for period in periods:
            here = [p['label'] for r,p in zip(rows,pred) if r['word']==w and r['period_label']==period]
            if not here: result[w][period] = None; continue
            counts = {str(l):0. for l in labels}
            for senses in here:
                for l in senses: counts[str(l)] += 1/len(senses)
            result[w][period] = {l:v/len(here) for l,v in counts.items()}
    return result


def adjacent_jsd(distributions):
    def kl(a,b):
        mask = a>0
        return float(np.sum(a[mask]*np.log2(a[mask]/b[mask])))
    output = {}
    for w,dist in distributions.items():
        periods = list(dist)
        output[w] = {}
        for p,q in zip(periods,periods[1:]):
            if dist[p] is None or dist[q] is None: output[w][p+' → '+q] = None; continue
            a,b = np.array(list(dist[p].values())),np.array(list(dist[q].values()))
            mid = (a+b)/2
            output[w][p+' → '+q] = (kl(a,mid)+kl(b,mid))/2
    return output


class ReferenceScorer:
    status = 'reference/unverified'
    version = 'ref-v1'
    def score(self,rows,pred1=None,pred2=None):
        result = {'scorer_status':self.status,'scorer_version':self.version,'bcubed_f1':None,'spearman_1b':None,'mean_word_f1_subtask2':None,'per_word':{}}
        if pred1 is not None:
            pred1 = ordered(rows,pred1)
            scores = {}
            for w in sorted({r['word'] for r in rows}):
                scores[w] = overlap_bcubed([r['label1'] for r in rows if r['word']==w],[p['label'] for r,p in zip(rows,pred1) if r['word']==w])
            result['bcubed_f1'] = float(np.mean(list(scores.values())))
            result['per_word']['bcubed_f1'] = scores
        if pred2 is not None:
            scores = word_f1(rows,pred2)
            result['mean_word_f1_subtask2'] = float(np.mean(list(scores.values())))
            result['per_word']['subtask2_f1'] = scores
        result['reference_convention'] = 'word-macro extended pair-multiplicity BCubed; binary F1 zero_division=0; fractional multilabel diagnostic counts; 1b unspecified/null'
        return result


class OfficialScorer:
    """A local wrapper must implement score(rows,pred1,pred2) → canonical metric dict.

    alignment.json must bind adapter hash, package hash/version and nonempty boundary
    cases (rows/pred1/pred2/expected). See README. Merely loading code is unverified.
    """
    def __init__(self,adapter,package,version,alignment=None):
        self.adapter_hash,self.package_hash = text_hash(adapter),file_hash(package)
        self.version = version+'-'+self.package_hash[:12]+'-'+self.adapter_hash[:12]
        spec = importlib.util.spec_from_file_location('task3_official_adapter',adapter)
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        self.module = module
        self.status = 'official/adapter-unverified'
        if alignment:
            record = load_json(alignment)
            if record['adapter_sha256']!=self.adapter_hash or record['package_sha256']!=self.package_hash:
                raise ValueError('Scorer alignment hash mismatch')
            required = {'perfect','renamed','overlap','missing_period','constant_positive','constant_negative','ties','zero_positive'}
            if not required <= {c['name'] for c in record['cases']}: raise ValueError('Incomplete scorer boundary alignment')
            for c in record['cases']:
                actual = module.score(c['rows'],c.get('pred1'),c.get('pred2'))
                if not c['expected']: raise ValueError('Missing official expected scores')
                for k,v in c['expected'].items():
                    if v is None:
                        if actual[k] is not None: raise ValueError('Scorer null mismatch')
                    elif not np.isclose(actual[k],v,atol=1e-8): raise ValueError(f'Scorer mismatch: {c["name"]}/{k}')
            self.status = 'official/aligned'

    def score(self,rows,pred1=None,pred2=None):
        if pred1 is not None: ordered(rows,pred1)
        if pred2 is not None: ordered(rows,pred2)
        result = self.module.score(rows,pred1,pred2)
        result.update(scorer_status=self.status,scorer_version=self.version)
        for k in ('bcubed_f1','spearman_1b','mean_word_f1_subtask2'):
            result.setdefault(k,None)
            if result[k] is not None and not np.isfinite(result[k]): result[k] = None
        return result
