"""Cross-encoder training with word balancing and exact progress resume."""
import gc
import math
import random
from collections import Counter,defaultdict
from contextlib import nullcontext
from itertools import combinations
from pathlib import Path
from time import monotonic
import numpy as np
from .data import key
from .encoding import pair_inputs,mask_target,VIEW_VERSION
from .induction import jaccard
from .runtime import (atomic_json,atomic_write,fingerprint,load_json,require_colab_gpu,
                      seed_all,save_checkpoint,load_checkpoint,environment)
from .training_variants import TrainableEMA, xlmr_llrd_groups


def schedule_steps(count,effective_batch,epochs,config):
    return math.ceil(count/effective_batch)*max(epochs,config.get('max_epochs',epochs))


def training_identity(examples,spec,config,epochs,seed,validation=None):
    return {'examples':examples,'spec':spec,'config':config,'epochs':epochs,'seed':seed,'view':VIEW_VERSION,
            'validation':validation,'packages':environment()['packages']}


def training_is_terminal(progress,epochs,patience,has_validation):
    return progress.get('terminal',False) or progress['epoch']>=epochs or (has_validation and progress.get('stale',0)>=patience)


def restore_scaler_state(scaler,state,saved_precision,current_precision):
    if current_precision=='fp16' and saved_precision=='fp16' and state:
        scaler.load_state_dict(state)
        return True
    return False  # A changed AMP mode starts a fresh scaler; optimizer/RNG still resume.


def completed_history(directory,identity):
    path=Path(directory)/'finished.json'
    if not path.exists(): return None
    saved=load_json(path)
    if saved['identity']!=fingerprint(identity): raise ValueError('Completed training identity mismatch')
    return saved['history']


def retire_completed_payloads(directory,keep_weights=True):
    from .runtime import retire_checkpoints
    root=Path(directory).resolve()
    if not (root/'finished.json').exists(): raise ValueError('Cannot retire unfinished training')
    checkpoint=root/'checkpoints'
    if checkpoint.exists():
        if checkpoint.is_symlink() or checkpoint.resolve().parent!=root: raise ValueError('Unsafe checkpoint directory')
        retire_checkpoints(checkpoint,set())
        pointer=checkpoint/'latest.json'
        if pointer.exists(): pointer.unlink()
    weights=root/'weights.pt'
    if not keep_weights and weights.exists():
        if weights.is_symlink(): raise ValueError('Unsafe weights path')
        weights.unlink()


def commit_training_result(directory,record,keep_weights=True):
    atomic_json(Path(directory)/'finished.json',record)
    retire_completed_payloads(directory,keep_weights)


def sample_pairs(rows,max_per_word=2000,seed=42):
    rng = random.Random(seed)
    by_word = defaultdict(list)
    for row in rows: by_word[row['word']].append(row)
    result = []
    for word,group in sorted(by_word.items()):
        strata = defaultdict(list)
        for left,right in combinations(group,2):
            target = jaccard(left['label1'],right['label1'])
            strata[(left['period_label']==right['period_label'],0 if target==0 else 2 if target==1 else 1)].append((left,right,target))
        for items in strata.values(): rng.shuffle(items)
        selected = []
        while len(selected)<max_per_word and any(strata.values()):
            for bucket in sorted(strata):
                if strata[bucket] and len(selected)<max_per_word: selected.append(strata[bucket].pop())
        result += [{'word':word,'left':a,'right':b,'target':t,'weight':1.} for a,b,t in selected]
    return result


def definition_examples(ds,balance='none'):
    counts = Counter(r['word'] for r in ds.rows)
    weights = {}
    if balance in ('word_class', 'word_class_sqrt'):
        class_counts = Counter((r['word'], r.get('label2', 0)) for r in ds.rows)
        alpha = .5 if balance == 'word_class_sqrt' else 1.
        weights = {(word,label): (counts[word]/(2*count))**alpha for (word,label),count in class_counts.items()
                   if balance == 'word_class_sqrt' or (word,1-label) in class_counts}
    elif balance == 'word':
        weights = {(word,label): len(ds.rows)/(len(counts)*count)
                   for word,count in counts.items() for label in (0,1)}
    return [{'word':r['word'],'left':r,'right':ds.definitions[r['word']],'target':r.get('label2',0),
             'weight':weights.get((r['word'],r.get('label2',0)), 1.)} for r in ds.rows]


def epoch_target_features(examples, plain, masked, probability, seed, epoch):
    """Stateless per-epoch dropout, stable across microbatches, OOM and resume."""
    if not math.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError('Target dropout probability must be in [0, 1]')
    if not probability:
        return plain
    if len(examples) != len(plain) or len(plain) != len(masked):
        raise ValueError('Target dropout features are not aligned')
    return [masked[i] if int(fingerprint([seed, epoch, key(e['left'])])[:16], 16)/2**64 < probability
            else plain[i] for i, e in enumerate(examples)]


def make_training_examples(dataset, synthetic_pairs, use_synthetic, seed):
    """Create real training units and replace matched repeat slots for the synthetic arm."""
    rng = random.Random(seed)
    by_word = defaultdict(lambda: {1: [], 0: []})
    for example in definition_examples(dataset):
        by_word[example['word']][example['target']].append(example)

    examples = []
    next_pair_id = 0

    def add_pair(positive, negative, provenance):
        nonlocal next_pair_id
        for example in (positive, negative):
            examples.append({**example, 'pair_id': next_pair_id, 'provenance': provenance})
        next_pair_id += 1

    for word, classes in sorted(by_word.items()):
        positives, negatives = classes[1], classes[0]
        rng.shuffle(positives)
        rng.shuffle(negatives)
        pairs = list(zip(positives, negatives))
        for positive, negative in pairs:
            add_pair(positive, negative, 'real')
        examples.extend({**example, 'provenance': 'real'}
                        for examples_of_class in (positives, negatives) for example in examples_of_class[len(pairs):])
        if not pairs:
            continue
        for positive_row, negative_row in synthetic_pairs.get(word, ()):
            if (positive_row['word'], negative_row['word']) != (word, word) or (
                    positive_row['label2'], negative_row['label2']) != (1, 0):
                raise ValueError(f'Invalid synthetic training pair for {word}')
            index = rng.randrange(len(pairs))
            if use_synthetic:
                positive, negative = ({'word': word, 'left': row, 'right': dataset.definitions[word],
                                       'target': row['label2'], 'weight': 1.} for row in (positive_row, negative_row))
                add_pair(positive, negative, 'synthetic')
            else:
                add_pair(*pairs[index], 'repeated_real')
    return examples


def _training_units(examples):
    units = []
    pairs = {}
    for index, example in enumerate(examples):
        pair_id = example.get('pair_id')
        if pair_id is None:
            units.append([index])
        elif pair_id in pairs:
            pairs[pair_id].append(index)
        else:
            pairs[pair_id] = [index]
            units.append(pairs[pair_id])
    for indices in pairs.values():
        if len(indices) != 2:
            raise ValueError('Training pair must contain two examples')
        indices.sort(key=lambda index: examples[index]['target'], reverse=True)
        positive, negative = (examples[index] for index in indices)
        if ((positive['target'], negative['target']) != (1, 0) or
                positive['word'] != negative['word'] or positive['right'] != negative['right']):
            raise ValueError('Training pair must contain positive and negative examples of the same word and definition')
    return [tuple(unit) for unit in units]


def _pack_units(units, limit):
    batch = []
    size = 0
    for unit in units:
        if len(unit) > limit:
            raise ValueError('Batch size cannot hold a complete training unit')
        if size + len(unit) > limit:
            yield batch
            batch, size = [], 0
        batch.append(unit)
        size += len(unit)
    if batch:
        yield batch


def _epoch_batches(units, effective, seed, epoch):
    order = np.random.default_rng(seed + epoch).permutation(len(units)).tolist()
    return _pack_units((units[index] for index in order), effective)


def _planned_steps(units, effective, epochs, config, seed):
    if all(len(unit) == 1 for unit in units):
        return schedule_steps(len(units), effective, epochs, config)
    return sum(1 for epoch in range(max(epochs, config.get('max_epochs', epochs)))
               for _ in _epoch_batches(units, effective, seed, epoch))


def _classification_loss(logits, target, weights, count, pairs, pair_count, kind, pairwise_weight, focal_gamma):
    import torch
    from torch.nn import functional as F

    logits = logits.float()
    if kind == 'focal':
        point = target * F.softplus(-logits) + (1. - target) * F.softplus(logits)
        if focal_gamma:
            difficulty = -torch.expm1(-point)
            # Avoid a singular derivative at zero for fractional gamma.
            active = difficulty > 0
            factor = torch.where(active, difficulty, 1.).pow(focal_gamma)
            point = torch.where(active, point * factor, 0.)
    else:
        point = F.binary_cross_entropy_with_logits(logits, target, reduction='none')
    loss = (point * weights).sum() / count
    if kind == 'pairwise' and pairs:
        positive, negative = zip(*pairs)
        loss = loss + pairwise_weight * F.softplus(logits[list(negative)] - logits[list(positive)]).sum() / pair_count
    return loss


def strip_labels(examples):
    def clean(row): return {k:v for k,v in row.items() if k not in ('label1','label2','label')}
    return [{**e,'left':clean(e['left']),'right':clean(e['right']) if isinstance(e['right'],dict) else e['right']} for e in examples]


def candidate_edges(similarity,neighbors=12,boundary=.1,threshold=.5,all_pairs=False):
    n = len(similarity); edges = set()
    for i in range(n):
        for j in np.argsort(-similarity[i])[:min(n,neighbors+1)]:
            if i!=j: edges.add(tuple(sorted((i,int(j)))))
        for j in range(i+1,n):
            if all_pairs or abs((1-similarity[i,j])-threshold)<=boundary: edges.add((i,j))
    return sorted(edges)


def _rng_state():
    import torch
    return {'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all()}


def _restore_rng(state):
    import torch
    random.setstate(state['python']); np.random.set_state(state['numpy']); torch.set_rng_state(state['torch'])
    torch.cuda.set_rng_state_all(state['cuda'])


class CrossEncoder:
    def __init__(self,spec,config,seed=42,restore_dir=None):
        env=require_colab_gpu()
        import torch
        from transformers import AutoTokenizer,AutoModelForSequenceClassification
        seed_all(seed)
        self.spec,self.config = spec,config
        self.vram_gb=env['vram_gb']
        self.tokenizer = AutoTokenizer.from_pretrained(spec['name'],revision=spec['revision'],use_fast=True,trust_remote_code=False)
        self.tokenizer.add_special_tokens({'additional_special_tokens':['<t>','</t>']})
        head_options = {} if spec.get('nli') else {'num_labels': 1, 'ignore_mismatched_sizes': True}
        self.model = AutoModelForSequenceClassification.from_pretrained(
            spec['name'], revision=spec['revision'], trust_remote_code=False, **head_options)
        if spec.get('nli'):
            labels = self.model.config.id2label
            entailment = [int(index) for index, label in labels.items() if label.strip().lower() == 'entailment']
            if len(entailment) != 1 or set(map(int, labels)) != set(range(self.model.config.num_labels)) or len(labels) < 2:
                raise ValueError(f"Missing or ambiguous NLI entailment label for {spec['name']}: {labels}")
            self.entailment_id, = entailment
            self.non_entailment_ids = [int(index) for index in labels if int(index) != self.entailment_id]
        self.base_vocab_size = self.model.get_input_embeddings().weight.shape[0]
        self.model.resize_token_embeddings(len(self.tokenizer))
        if config.get('lora',False):
            from peft import LoraConfig,get_peft_model,TaskType
            self.model = get_peft_model(self.model,LoraConfig(task_type=TaskType.SEQ_CLS,r=8,lora_alpha=16,lora_dropout=.05,target_modules=['query','value']))
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        self.model.to('cuda')
        use_bf16 = config.get('amp_precision') != 'fp16' and torch.cuda.is_bf16_supported()
        self.dtype = torch.bfloat16 if use_bf16 else torch.float16
        if restore_dir:
            path = Path(restore_dir)
            saved = load_json(path/'model_manifest.json')
            if saved['spec'] != spec or saved['config'] != config: raise ValueError('Model load identity mismatch')
            if saved['packages']!=environment()['packages']: raise ValueError('Model dependencies changed; restore the recorded environment')
            self._load_model_state(torch.load(path/'weights.pt',map_location='cpu',weights_only=True))

    def _lora_state_names(self, state):
        names = {name for name, param in self.model.named_parameters() if param.requires_grad}
        names.update(name for name, _ in self.model.named_buffers())
        return names.intersection(state)

    def _model_state(self):
        state = self.model.state_dict()
        if not self.config.get('lora', False):
            return state
        tensors = {name: state[name].detach().cpu() for name in self._lora_state_names(state)}
        embedding = self.model.get_input_embeddings().weight.detach()
        # Clone the slice so serialization cannot include its full backing storage.
        tail = embedding[self.base_vocab_size:].cpu().clone()
        return {'format': 'lora-v1', 'tensors': tensors, 'base_vocab_size': self.base_vocab_size,
                'embedding_tail': tail}

    def _load_model_state(self, saved):
        if 'format' not in saved:
            self.model.load_state_dict(saved)
            return
        if saved['format'] != 'lora-v1' or not self.config.get('lora', False):
            raise ValueError('Incompatible model checkpoint format')
        current = self.model.state_dict()
        tensors = saved['tensors']
        if tensors.keys() != self._lora_state_names(current):
            raise ValueError('LoRA checkpoint has missing or unexpected tensors')
        tail = self.model.get_input_embeddings().weight.detach()[self.base_vocab_size:]
        if saved['base_vocab_size'] != self.base_vocab_size or saved['embedding_tail'].shape != tail.shape:
            raise ValueError('LoRA checkpoint vocabulary mismatch')
        self.model.load_state_dict(tensors, strict=False)
        tail.copy_(saved['embedding_tail'])

    def tokenize(self,examples):
        prefix = self.config.get('definition_prefix', '')
        return [pair_inputs(e['left'], prefix + e['right'] if isinstance(e['right'], str) else e['right'],
                            self.tokenizer, self.config.get('max_length', 256),
                            definition_first=self.config.get('definition_first', False)) for e in examples]

    def _match_logits(self, logits):
        if not self.spec.get('nli'):
            return logits.flatten()
        scores = logits.float()
        return scores[:, self.entailment_id] - scores[:, self.non_entailment_ids].logsumexp(dim=-1)

    def _batch(self,features):
        return {k:v.to('cuda') for k,v in self.tokenizer.pad(features,padding=True,return_tensors='pt').items()}

    def predict(self,examples):
        import torch
        if not examples: return np.array([])
        features = self.tokenize(examples)
        batch = self.config.get('micro_batch_size',4)
        self.model.eval()
        for attempt in range(4):
            try:
                output = []
                with torch.inference_mode():
                    for start in range(0,len(features),batch):
                        with torch.autocast('cuda',dtype=self.dtype):
                            logits = self._match_logits(self.model(**self._batch(features[start:start+batch])).logits)
                        output.extend(logits.float().cpu().tolist())
                result=np.asarray(output)
                if not np.isfinite(result).all(): raise RuntimeError('Model produced non-finite logits; predictions were not exported')
                return result
            except torch.cuda.OutOfMemoryError:
                if attempt==3 or batch==1: raise RuntimeError('Prediction OOM after three batch reductions') from None
                batch=max(1,batch//2); gc.collect(); torch.cuda.empty_cache()

    def fit(self,examples,directory,epochs,seed=42,validation=None,metric=None,stop_after_steps=None,keep_model=True):
        import torch
        from transformers import get_linear_schedule_with_warmup
        directory = Path(directory); directory.mkdir(parents=True,exist_ok=True)
        config = self.config
        ema_decay = config.get('ema_decay')
        llrd_decay = config.get('llrd_decay')
        if ema_decay is not None and llrd_decay is not None:
            raise ValueError('Select either EMA or LLRD for a single-variable comparison')
        kind = config.get('loss', 'bce')
        if kind not in ('bce', 'pairwise', 'focal'):
            raise ValueError(f'Unknown cross-encoder loss: {kind}')
        pairwise_weight = config.get('pairwise_weight', .2)
        focal_gamma = config.get('focal_gamma', 2.)
        if not all(math.isfinite(value) and value >= 0 for value in (pairwise_weight, focal_gamma)):
            raise ValueError('Pairwise loss weight and focal gamma must be finite and nonnegative')
        identity = training_identity(examples,self.spec,config,epochs,seed,validation)
        identity_hash = fingerprint(identity)
        if (directory/'finished.json').exists():
            saved = load_json(directory/'finished.json')
            if saved['identity']!=identity_hash: raise ValueError('Completed training identity mismatch')
            if keep_model: self._load_model_state(torch.load(directory/'weights.pt',map_location='cpu',weights_only=True))
            retire_completed_payloads(directory,keep_model)
            return saved['history']
        track_resources = config.get('record_fit_resources', False)
        started = monotonic()
        if track_resources:
            torch.cuda.reset_peak_memory_stats()
        resources = {'fit_seconds': 0., 'peak_allocated_bytes': 0, 'checkpoint_peak_bytes': 0}
        units = _training_units(examples)
        min_micro = max(map(len, units), default=1)
        effective = config.get('effective_batch_size',16)
        if effective < min_micro:
            raise ValueError('Effective batch size cannot hold a complete training unit')
        micro = max(min_micro, min(config.get('micro_batch_size', 4), effective,
                                  2 if self.vram_gb < 20 else 4 if self.vram_gb < 40 else 8))
        total_steps = _planned_steps(units, effective, epochs, config, seed)
        if not total_steps: raise ValueError('No training examples')
        features = self.tokenize(examples)
        dropout = config.get('target_dropout', 0.)
        if not math.isfinite(dropout) or not 0 <= dropout <= 1:
            raise ValueError('Target dropout probability must be in [0, 1]')
        masked_features = []
        if dropout:
            token = self.tokenizer.mask_token
            if not token or any(not isinstance(e['right'], str) for e in examples):
                raise ValueError('Target dropout requires definition pairs and a tokenizer mask token')
            masked_features = self.tokenize([{**e, 'left': mask_target(e['left'], token)} for e in examples])
        learning_rate = config['learning_rate']
        params = (self.model.parameters() if llrd_decay is None else
                  xlmr_llrd_groups(self.model, learning_rate, llrd_decay))
        optimizer = torch.optim.AdamW(params, lr=learning_rate, weight_decay=config.get('weight_decay', .01))
        scheduler = get_linear_schedule_with_warmup(optimizer,max(1,int(.1*total_steps)),total_steps)
        scaler = torch.amp.GradScaler('cuda',enabled=self.dtype==torch.float16)
        ema = TrainableEMA(self.model, ema_decay) if ema_decay is not None else None
        precision='fp16' if self.dtype==torch.float16 else 'bf16'
        progress = {'epoch':0,'index':0,'step':0,'history':{},'best':-float('inf'),'stale':0,'terminal':False,'lora_grad_verified':False,'precision_transitions':[]}
        if 'loss' in config or min_micro == 2:
            progress['optimizer_steps'] = 0
        if (directory/'checkpoints/latest.json').exists():
            saved = load_checkpoint(directory/'checkpoints',identity)
            self._load_model_state(saved['model']); optimizer.load_state_dict(saved['optimizer'])
            if ema is not None:
                ema.load_state_dict(saved['ema'])
            scheduler.load_state_dict(saved['scheduler'])
            restore_scaler_state(scaler,saved['scaler'],saved['precision'],precision)
            progress=saved['progress']; micro=saved['micro']; _restore_rng(saved['rng'])
            if saved['precision']!=precision: progress['precision_transitions'].append({'step':progress['step'],'from':saved['precision'],'to':precision})
            if track_resources:
                resources.update(progress['resources'])
                latest = load_json(directory/'checkpoints/latest.json')['file']
                resources['checkpoint_peak_bytes'] = max(resources['checkpoint_peak_bytes'],
                                                         (directory/'checkpoints'/latest).stat().st_size)
        resumed_seconds = resources['fit_seconds']

        def measure_resources():
            resources['fit_seconds'] = resumed_seconds + monotonic() - started
            resources['peak_allocated_bytes'] = max(resources['peak_allocated_bytes'], torch.cuda.max_memory_allocated())

        def checkpoint():
            if track_resources:
                measure_resources()
                progress['resources'] = resources.copy()
            payload = {'step':progress['step'],'model':self._model_state(),'optimizer':optimizer.state_dict(),
                       'scheduler':scheduler.state_dict(),'scaler':scaler.state_dict(),'precision':precision,
                       'progress':progress.copy(),'micro':micro,'rng':_rng_state()}
            if ema is not None:
                payload['ema'] = ema.state_dict()
            path = save_checkpoint(directory/'checkpoints', payload, identity)
            if track_resources:
                resources['checkpoint_peak_bytes'] = max(resources['checkpoint_peak_bytes'], path.stat().st_size)

        def verify_gradients():
            if config.get('lora') and not progress['lora_grad_verified']:
                grads = [p.grad for name,p in self.model.named_parameters() if p.requires_grad and 'lora_' in name and p.grad is not None]
                if not any(torch.isfinite(g).all() and g.detach().abs().sum().item()>0 for g in grads):
                    raise RuntimeError('LoRA adapter gradients are zero/non-finite; stop instead of training only the classifier head')
                progress['lora_grad_verified'] = True
            if config.get('verify_classifier_grad') and not progress.get('classifier_grad_verified'):
                grads = [p.grad for name,p in self.model.named_parameters() if p.requires_grad and p.grad is not None
                         and ('.classifier.' in name or '.score.' in name)]
                if not any(torch.isfinite(g).all() and torch.count_nonzero(g).item() for g in grads):
                    raise RuntimeError('The classifier head received no finite nonzero gradient')
                progress['classifier_grad_verified'] = True

        retry_overflow = config.get('retry_amp_overflow', False)
        while not training_is_terminal(progress,epochs,config.get('early_stopping_patience',2),bool(validation)):
            epoch = progress['epoch']
            epoch_features = epoch_target_features(examples, features, masked_features, dropout, seed, epoch)
            seen = 0
            for step_units in _epoch_batches(units, effective, seed, epoch):
                count = sum(map(len, step_units))
                start = seen
                seen += count
                if seen <= progress['index']:
                    continue
                if start != progress['index']:
                    raise ValueError('Checkpoint falls inside an effective batch')
                pair_count = sum(len(unit) == 2 for unit in step_units)
                step_floor = 2 if pair_count else 1
                step_micro = micro
                rng = _rng_state()
                oom_retries = amp_retries = 0
                while True:
                    try:
                        optimizer.zero_grad(set_to_none=True); self.model.train()
                        for micro_units in _pack_units(step_units, step_micro):
                            chosen, pairs = [], []
                            for unit in micro_units:
                                if len(unit) == 2:
                                    pairs.append((len(chosen), len(chosen) + 1))
                                chosen.extend(unit)
                            batch = self._batch([epoch_features[i] for i in chosen])
                            with torch.autocast('cuda',dtype=self.dtype):
                                logits = self._match_logits(self.model(**batch).logits)
                                target = torch.tensor([examples[i]['target'] for i in chosen],device=logits.device,dtype=torch.float32)
                                weights = torch.tensor([examples[i].get('weight',1.) for i in chosen],device=logits.device)
                                loss = _classification_loss(logits, target, weights, count, pairs,
                                                            pair_count, kind, pairwise_weight, focal_gamma)
                            scaler.scale(loss).backward()
                        if not retry_overflow:
                            verify_gradients()
                    except torch.cuda.OutOfMemoryError:
                        optimizer.zero_grad(set_to_none=True)
                        batch=target=weights=logits=loss=None
                        if oom_retries == 3 or step_micro == step_floor:
                            if pair_count:
                                raise RuntimeError('Training OOM with atomic positive/negative pairs; reduce max_length or use a larger Colab GPU') from None
                            raise RuntimeError('Training OOM after bounded retries; lower max_length, enable LoRA as separate candidate, or select larger Colab GPU') from None
                        oom_retries += 1
                        step_micro = max(step_floor, step_micro // 2)
                        gc.collect(); torch.cuda.empty_cache(); _restore_rng(rng)
                        continue
                    try:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(),1.)
                        old_scale = scaler.get_scale()
                        scaler.step(optimizer)
                        scaler.update()
                    except torch.cuda.OutOfMemoryError:
                        # The optimizer may already be partially mutated.
                        raise RuntimeError('Optimizer-state OOM: resume last complete checkpoint on a larger Colab GPU, or start a separate LoRA candidate') from None
                    if scaler.get_scale() >= old_scale:
                        if retry_overflow:
                            verify_gradients()
                        if ema is not None:
                            ema.update()
                        scheduler.step()
                        if 'optimizer_steps' in progress:
                            progress['optimizer_steps'] += 1
                        break
                    if not retry_overflow:
                        break
                    if amp_retries >= 8:
                        raise RuntimeError('Repeated FP16 overflow on the same batch prevented a matched optimizer update')
                    amp_retries += 1
                    _restore_rng(rng)
                micro = max(min_micro, step_micro)
                progress['index']=seen; progress['step']+=1
                if progress['step']%config.get('checkpoint_steps',50)==0:
                    checkpoint(); print(f'{directory.name}: epoch={epoch+1}/{epochs}, step={progress["step"]}, samples={progress["index"]}/{len(examples)}, micro={micro}',flush=True)
                if stop_after_steps and progress['step']>=stop_after_steps:
                    checkpoint()
                    return {'interrupted_step':progress['step']}
            if validation:
                with (ema.evaluation_weights() if ema is not None else nullcontext()):
                    logits = self.predict(validation)
                score = float(metric(logits)) if metric else -float(np.mean((1/(1+np.exp(-logits))-np.array([e['target'] for e in validation]))**2))
                progress['history'][str(epoch+1)] = {'logits':logits.tolist(),'score':score}
                if score>progress['best']+1e-8: progress['best']=score; progress['stale']=0
                else: progress['stale']+=1
            progress['epoch']+=1; progress['index']=0
            progress['terminal']=training_is_terminal(progress,epochs,config.get('early_stopping_patience',2),bool(validation))
            checkpoint()
            print(f'{directory.name}: completed epoch={progress["epoch"]}, step={progress["step"]}',flush=True)
            if validation and progress['stale']>=config.get('early_stopping_patience',2): break
        if ema is not None:
            ema.copy_to_model()
        if keep_model:
            atomic_write(directory/'weights.pt',lambda f:torch.save(self._model_state(),f))
            self.tokenizer.save_pretrained(directory/'tokenizer')
        atomic_json(directory/'model_manifest.json',{'spec':self.spec,'config':config,'view':VIEW_VERSION,'identity':identity_hash,'progress':progress['step'],'packages':environment()['packages'],
                    'classifier_grad_verified':progress.get('classifier_grad_verified',False),
                    'precision':precision,'precision_transitions':progress['precision_transitions'],'lora_grad_verified':progress['lora_grad_verified']})
        result = {'identity':identity_hash,'history':progress['history'],'step':progress['step']}
        if track_resources:
            measure_resources()
            result['resources'] = {**resources, 'weights_bytes': (directory/'weights.pt').stat().st_size if keep_model else 0}
        if 'optimizer_steps' in progress:
            result['optimizer_steps'] = progress['optimizer_steps']
        commit_training_result(directory,result,keep_weights=keep_model)
        return progress['history']

    def close(self):
        import torch
        del self.model; gc.collect(); torch.cuda.empty_cache()
