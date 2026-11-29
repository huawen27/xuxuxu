import importlib.util
import math
import sys
import tempfile
import unittest
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from semeval_task3 import training
from semeval_task3.data import Dataset


def usage(word, sentence_id, label):
    return {'word': word, 'sentence_id': sentence_id, 'label2': label,
            'text': f'{word} {sentence_id}', 'start': 0, 'end': len(word),
            'period_label': '1'}


class TrainingExampleTests(unittest.TestCase):
    def setUp(self):
        rows = [usage('bank', sentence_id, target) for sentence_id, target in
                [('bank_1', 0), ('bank_2', 1), ('bank_3', 0), ('bank_4', 1), ('bank_5', 0)]]
        rows.append(usage('bok', 'bok_1', 1))
        self.dataset = Dataset(rows, {'bank': 'financial institution', 'bok': 'volume'})
        self.synthetic = {'bank': [(usage('bank', 's1', 1), usage('bank', 's2', 0)),
                                   (usage('bank', 's3', 1), usage('bank', 's4', 0)),
                                   (usage('bank', 's5', 1), usage('bank', 's6', 0))],
                          'held': [(usage('held', 'x1', 1), usage('held', 'x2', 0))],
                          'bok': [(usage('bok', 'b1', 1), usage('bok', 'b2', 0))]}

    def test_all_real_rows_are_covered_by_unique_pairs_or_singletons(self):
        self.assertTrue(hasattr(training, 'make_training_examples'))
        examples = training.make_training_examples(self.dataset, {}, False, 42)
        self.assertEqual(Counter(e['left']['sentence_id'] for e in examples),
                         Counter(row['sentence_id'] for row in self.dataset.rows))
        self.assertEqual(Counter(e['provenance'] for e in examples), {'real': 6})
        groups = training._training_units(examples)
        self.assertEqual(sorted(map(len, groups)), [1, 1, 2, 2])
        for positive, negative in (group for group in groups if len(group) == 2):
            self.assertEqual((examples[positive]['target'], examples[negative]['target']), (1, 0))
            self.assertEqual(examples[positive]['right'], 'financial institution')
            self.assertEqual(examples[negative]['right'], 'financial institution')

    def test_control_repeats_real_rows_at_the_synthetic_positions(self):
        self.assertTrue(hasattr(training, 'make_training_examples'))
        controls = training.make_training_examples(self.dataset, self.synthetic, False, 42)
        augmented = training.make_training_examples(self.dataset, self.synthetic, True, 42)
        self.assertEqual(controls, training.make_training_examples(self.dataset, self.synthetic, False, 42))
        self.assertEqual([(e['word'], e['target'], e.get('pair_id')) for e in controls],
                         [(e['word'], e['target'], e.get('pair_id')) for e in augmented])
        self.assertEqual(Counter(e['provenance'] for e in controls), {'real': 6, 'repeated_real': 6})
        self.assertEqual(Counter(e['provenance'] for e in augmented), {'real': 6, 'synthetic': 6})
        real = {row['sentence_id'] for row in self.dataset.rows}
        self.assertTrue(all(e['left']['sentence_id'] in real for e in controls))
        self.assertEqual([e for e in controls if e['provenance'] == 'real'],
                         [e for e in augmented if e['provenance'] == 'real'])


class TrainingBatchTests(unittest.TestCase):
    def test_optimizer_and_microbatch_limits_keep_pairs_atomic(self):
        self.assertTrue(hasattr(training, '_epoch_batches'))
        units = [(0, 1), (2, 3), (4,), (5, 6), (7,), (8, 9), (10, 11)]
        for epoch in range(3):
            batches = list(training._epoch_batches(units, 3, 42, epoch))
            self.assertEqual(batches, list(training._epoch_batches(units, 3, 42, epoch)))
            self.assertEqual(Counter(u for b in batches for u in b), Counter(units))
            for batch in batches:
                self.assertLessEqual(sum(map(len, batch)), 3)
                micros = list(training._pack_units(batch, 2))
                self.assertEqual([u for m in micros for u in m], batch)
                self.assertTrue(all(sum(map(len, m)) <= 2 for m in micros))
        self.assertEqual(sum(len(list(training._epoch_batches(units, 3, 42, e))) for e in range(3)),
                         training._planned_steps(units, 3, 2, {'max_epochs': 3}, 42))

    def test_invalid_marked_pair_cannot_contribute_to_ranking(self):
        self.assertTrue(hasattr(training, '_training_units'))
        with self.assertRaises(ValueError):
            training._training_units([{'pair_id': 0, 'word': 'bank', 'target': 1, 'right': 'money'},
                                      {'pair_id': 0, 'word': 'bank', 'target': 0, 'right': 'shore'}])


@unittest.skipUnless(importlib.util.find_spec('torch'), 'Numerical loss checks require PyTorch')
class ClassificationLossTests(unittest.TestCase):
    def test_pairwise_uses_effective_denominators_and_both_logits(self):
        import torch

        logits = torch.tensor([1.0, 2.0, -3.0], requires_grad=True)
        target = torch.tensor([1.0, 0.0, 1.0])
        weights = torch.tensor([2.0, 1.0, 1.0])
        loss = training._classification_loss(logits, target, weights, 5, [(0, 1)], 2, 'pairwise', .2, 2.)
        expected = (2 * math.log1p(math.exp(-1)) + math.log1p(math.exp(2)) + math.log1p(math.exp(3))) / 5
        expected += .2 * math.log1p(math.exp(1)) / 2
        self.assertAlmostEqual(loss.item(), expected, places=6)
        loss.backward()
        self.assertAlmostEqual(logits.grad[0].item(), -2 / (5 * (1 + math.e)) - .1 / (1 + math.exp(-1)), places=6)
        self.assertAlmostEqual(logits.grad[1].item(), 1 / (5 * (1 + math.exp(-2))) + .1 / (1 + math.exp(-1)), places=6)

    def test_focal_is_finite_and_downweights_easy_examples(self):
        import torch

        logits = torch.tensor([1000., -1000., 1., -1.], requires_grad=True)
        target = torch.tensor([1., 1., 1., 1.])
        weights = torch.tensor([1., 1., 2., 1.])
        loss = training._classification_loss(logits, target, weights, 4, [], 0, 'focal', .2, 2.)
        easy = math.log1p(math.exp(-1)) / (1 + math.e) ** 2
        hard = math.log1p(math.exp(1)) / (1 + math.exp(-1)) ** 2
        self.assertAlmostEqual(loss.item(), (1000 + 2 * easy + hard) / 4, places=4)
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertLess(abs(logits.grad[2].item()), abs(logits.grad[3].item()))


@unittest.skipUnless(importlib.util.find_spec('torch'), 'CPU training-loop checks require PyTorch')
class CrossEncoderFitTests(unittest.TestCase):
    def setUp(self):
        import torch

        self.torch = torch
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.temp_dir = Path(temporary.name)
        # Use real optimizer/scheduler state without importing or loading a transformer.
        def scheduler(optimizer, warmup, steps):
            return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: max(.1, (steps-step)/steps))

        prior = sys.modules.get('transformers')
        def restore_transformers():
            if prior is None:
                sys.modules.pop('transformers', None)
            else:
                sys.modules['transformers'] = prior
        sys.modules['transformers'] = SimpleNamespace(get_linear_schedule_with_warmup=scheduler)
        self.addCleanup(restore_transformers)
        autocast = patch.object(torch, 'autocast', return_value=nullcontext())
        autocast.start()
        self.addCleanup(autocast.stop)
        self.examples = [{'word': 'bank', 'right': 'money', 'target': 1 - index % 2,
                          'pair_id': index // 2, 'index': index} for index in range(16)]

    def encoder(self, effective, micro, fail_on=None, stochastic=False):
        torch = self.torch

        class ToyClassifier(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.coefficients = torch.nn.Parameter(torch.tensor([.1, -.2]))
                self.forwards = []

            def forward(self, inputs):
                self.forwards.append(tuple(inputs.to(torch.int32).tolist()))
                if len(self.forwards) == fail_on:
                    raise torch.cuda.OutOfMemoryError('simulated GPU allocation failure')
                features = inputs / 8
                if stochastic:
                    features = features + torch.rand_like(features)
                logits = self.coefficients[0] * features + self.coefficients[1]
                return SimpleNamespace(logits=logits)

        model = training.CrossEncoder.__new__(training.CrossEncoder)
        model.spec = {'name': 'toy-classifier'}
        model.config = {'loss': 'pairwise', 'effective_batch_size': effective, 'micro_batch_size': micro,
                        'learning_rate': .02, 'max_epochs': 2}
        model.dtype = torch.bfloat16
        model.vram_gb = 32
        model.model = ToyClassifier()
        model.tokenize = lambda examples: [example['index'] for example in examples]
        model._batch = lambda indices: {'inputs': torch.tensor(indices, dtype=torch.float32)}
        return model

    def test_resume_replays_odd_sized_effective_batches_with_the_same_rng(self):
        examples = self.examples + [{'word': 'bank', 'right': 'money', 'target': 1, 'index': 16}]
        baseline = self.encoder(effective=5, micro=4, stochastic=True)
        interrupted = self.encoder(effective=5, micro=4, stochastic=True)
        resumed = self.encoder(effective=5, micro=4, stochastic=True)
        self.torch.manual_seed(123)
        baseline.fit(examples, self.temp_dir / 'baseline', 2, keep_model=False)
        self.torch.manual_seed(123)
        self.assertEqual(interrupted.fit(examples, self.temp_dir / 'resumed', 2, stop_after_steps=3,
                                         keep_model=False), {'interrupted_step': 3})
        self.torch.manual_seed(456)
        resumed.fit(examples, self.temp_dir / 'resumed', 2, keep_model=False)
        self.assertEqual(baseline.model.forwards, interrupted.model.forwards + resumed.model.forwards)
        self.torch.testing.assert_close(resumed.model.coefficients, baseline.model.coefficients, rtol=0, atol=0)
        record = training.load_json(self.temp_dir / 'resumed' / 'finished.json')
        self.assertEqual(record['optimizer_steps'], record['step'])

    def test_ema_checkpoint_uses_live_weights_and_resumed_validation_uses_ema(self):
        torch = self.torch
        models = [self.encoder(effective=8, micro=2) for _ in range(3)]
        for model in models:
            model.config['ema_decay'] = .5
            model.predict = lambda rows, model=model: model.model.coefficients.detach().clone().numpy()
            model.tokenizer = SimpleNamespace(save_pretrained=lambda _: None)
        uninterrupted, interrupted, resumed = models
        initial = interrupted.model.coefficients.detach().clone()
        baseline = self.temp_dir / 'ema-baseline'
        restorable = self.temp_dir / 'ema-resume'
        validation = [{'target': 0}, {'target': 1}]
        uninterrupted.fit(self.examples, baseline, 2, validation=validation)
        interrupted.fit(self.examples, restorable, 2, validation=validation, stop_after_steps=1)
        identity = training.training_identity(self.examples, interrupted.spec, interrupted.config, 2, 42, validation)
        saved = training.load_checkpoint(restorable/'checkpoints', identity)
        live = interrupted.model.coefficients.detach()
        torch.testing.assert_close(saved['model']['coefficients'], live)
        torch.testing.assert_close(saved['ema']['coefficients'], (initial + live) / 2)
        self.assertFalse(torch.equal(saved['ema']['coefficients'], live))

        history = resumed.fit(self.examples, restorable, 2, validation=validation)
        self.assertEqual(history, training.load_json(baseline/'finished.json')['history'])
        weights = torch.load(restorable/'weights.pt', weights_only=True)['coefficients']
        torch.testing.assert_close(resumed.model.coefficients, weights)
        torch.testing.assert_close(weights, torch.tensor(history['2']['logits']))

    def test_llrd_only_groups_trainable_layers_and_head_in_depth_order(self):
        torch = self.torch
        layer = torch.nn.ModuleList([torch.nn.Linear(2, 2) for _ in range(3)])
        model = torch.nn.Module()
        model.roberta = torch.nn.Module()
        model.roberta.encoder = torch.nn.Module()
        model.roberta.encoder.layer = layer
        model.roberta.embeddings = torch.nn.Embedding(4, 2).requires_grad_(False)
        model.classifier = torch.nn.Linear(2, 1)
        for encoder_layer in layer:
            encoder_layer.bias.requires_grad_(False)
        class PeftLike(torch.nn.Module):
            def __init__(self, base):
                super().__init__()
                self.base = base

            def get_base_model(self):
                return self.base

        groups = training.xlmr_llrd_groups(PeftLike(model), .01, .9)
        for group, expected, parameter in zip(groups, [.0081, .009, .01, .01],
                                              [*(block.weight for block in layer), model.classifier.weight], strict=True):
            self.assertAlmostEqual(group['lr'], expected)
            self.assertIs(group['params'][0], parameter)
        self.assertEqual({id(p) for g in groups for p in g['params']},
                         {id(p) for p in model.parameters() if p.requires_grad})
        base_lrs = [group['lr'] for group in groups]
        optimizer = torch.optim.AdamW(groups)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: .5)
        for got, base_lr in zip(scheduler.get_last_lr(), base_lrs, strict=True):
            self.assertAlmostEqual(got, base_lr / 2)

    def test_oom_retry_discards_partial_gradients_and_keeps_pairs_in_one_forward(self):
        baseline = self.encoder(effective=8, micro=2)
        retry = self.encoder(effective=8, micro=4, fail_on=2)
        baseline.fit(self.examples, self.temp_dir / 'baseline', 2, keep_model=False)
        retry.fit(self.examples, self.temp_dir / 'retry', 2, keep_model=False)
        self.assertEqual(retry.model.forwards[2:], baseline.model.forwards)
        self.assertTrue(all(len(batch) == 2 and batch[1] == batch[0] + 1 for batch in retry.model.forwards[2:]))
        self.torch.testing.assert_close(retry.model.coefficients, baseline.model.coefficients, rtol=0, atol=0)

    def test_fit_resource_summary_keeps_the_peak_from_a_previous_session(self):
        path = self.temp_dir/'resources'
        for limit, peak in ((1, 8192), (None, 4096)):
            encoder = self.encoder(effective=8, micro=2)
            encoder.config['record_fit_resources'] = True
            with patch.object(self.torch.cuda, 'reset_peak_memory_stats'), \
                    patch.object(self.torch.cuda, 'max_memory_allocated', return_value=peak):
                encoder.fit(self.examples, path, 1, stop_after_steps=limit, keep_model=False)
        resources = training.load_json(path/'finished.json')['resources']
        self.assertEqual(resources['peak_allocated_bytes'], 8192)
        self.assertGreater(resources['fit_seconds'], 0)
        self.assertGreater(resources['checkpoint_peak_bytes'], 0)
        self.assertEqual(resources['weights_bytes'], 0)

    def test_pair_oom_at_two_rows_never_falls_back_to_singleton_forwards(self):
        model = self.encoder(effective=8, micro=2, fail_on=1)
        with self.assertRaisesRegex(RuntimeError, 'atomic positive/negative pairs'):
            model.fit(self.examples, self.temp_dir / 'oom', 2, keep_model=False)
        self.assertEqual(list(map(len, model.model.forwards)), [2])

    def test_study_retries_a_skipped_amp_update_before_advancing(self):
        class SkipFirstScaler:
            factor = 2.

            def scale(self, loss):
                return loss

            def unscale_(self, optimizer):
                pass

            def get_scale(self):
                return self.factor

            def step(self, optimizer):
                if self.factor < 2:
                    optimizer.step()

            def update(self):
                self.factor = 1.

            def state_dict(self):
                return {}

        encoder = self.encoder(effective=8, micro=2)
        encoder.config['retry_amp_overflow'] = True
        with patch.object(self.torch.amp, 'GradScaler', return_value=SkipFirstScaler()):
            encoder.fit(self.examples, self.temp_dir/'overflow', 1, keep_model=False)
        self.assertEqual(encoder.model.forwards[:4], encoder.model.forwards[4:8])
        record = training.load_json(self.temp_dir/'overflow/finished.json')
        self.assertEqual(record['step'], 2)
        self.assertEqual(record['optimizer_steps'], record['step'])
