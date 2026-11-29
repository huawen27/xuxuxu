import csv
import json
import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from semeval_task3.data import Dataset


MODEL = 'tests/instruct'
REVISION = 'a' * 40


def usage(word, sentence_id, text, label):
    start = text.index(word)
    return dict(word=word, sentence_id=sentence_id, text=text, label2=label,
                start=start, end=start + len(word), period_label='2006-2007')


def candidate(positive, negative, form='motiv'):
    return {'positive': {'text': positive, 'form': form},
            'negative': {'text': negative, 'form': form}}


def edit_review(path, update):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        columns = reader.fieldnames
    with path.open('w', encoding='utf8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for index, row in enumerate(rows):
            update(index, row)
            writer.writerow(row)


class SyntheticTests(unittest.TestCase):
    def setUp(self):
        from semeval_task3 import s2_synthetic

        self.synth = s2_synthetic
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.cache = Path(directory.name) / 'cache'
        self.csv = Path(directory.name) / 'review.csv'
        self.fit = Dataset([
            usage('motiv', 'art', 'Flera motiv från konsten inspirerade eleverna.', 1),
            usage('motiv', 'crime', 'Polisen sökte ett motiv bakom inbrottet.', 0),
            usage('park', 'garden', 'En park planerades vid hamnen.', 1),
            usage('park', 'compound', 'Kommunens park av fordon kostar alltmer.', 0),
        ], {'motiv': 'Ämne för konstnärlig framställning', 'park': 'Grönområde'})

    def generate(self, dataset, outputs):
        responses = iter(outputs)
        prompts = []

        def generate_text(request, seed):
            prompts.append((request, seed))
            return next(responses, '[]')

        with patch.object(self.synth, '_load_generator', return_value=(generate_text, {'gpu': 'T4'})):
            self.synth.generate_for_training(dataset, self.cache, MODEL, REVISION, 42)
        return prompts

    def test_durable_generation_resumes_without_accessing_other_words(self):
        fit = self.fit.select(['motiv'])
        prompts = self.generate(fit, ['[]'])
        self.assertTrue(prompts)
        self.assertIn('Polisen sökte ett motiv', prompts[0][0])
        self.assertIn('Ämne för konstnärlig framställning', prompts[0][0])
        self.assertNotIn('Grönområde', prompts[0][0])
        self.assertNotIn('Kommunens park', prompts[0][0])
        with patch.object(self.synth, '_load_generator', side_effect=AssertionError('already cached')):
            self.synth.generate_for_training(fit, self.cache, MODEL, REVISION, 42)
        self.assertEqual(len(list((self.cache / 'raw').glob('*.json'))), 1)

    def test_review_round_trip_keeps_explicit_accepts_and_spans(self):
        fit = self.fit.select(['motiv'])
        accepted = candidate('En duk visade ett motiv ur medeltidens sagor.',
                             'Hon avslöjade vilket motiv de hade för strejken.')
        rejected = candidate('På frimärket syns ett motiv med berg och fjäll.',
                             'Tidningens ledare ifrågasatte hans politiska motiv.')
        bad_span = candidate('Två motiv och ännu ett motiv målades i taket.',
                             'Hennes motiv kunde äntligen fastställas i rätten.')
        duplicate = candidate('Flera motiv från konsten inspirerade eleverna!',
                              'Ingen kunde förklara upprorets djupaste motiv.')
        self.generate(fit, [json.dumps([accepted, rejected, bad_span, duplicate])])
        summary = self.synth.export_review_csv(self.cache, self.csv)
        self.assertEqual(summary['candidates'], 2)
        edit_review(self.csv, lambda i, row: row.update(decision='accept' if i == 0 else 'reject'))
        counts = self.synth.import_review_csv(self.cache, self.csv)
        self.assertEqual((counts['accepted'], counts['rejected']), (1, 1))
        result = self.synth.reviewed_pairs(fit, self.cache)
        self.assertEqual(len(result['motiv']), 1)
        positive, negative = result['motiv'][0]
        self.assertEqual((positive['label2'], negative['label2']), (1, 0))
        for row, name in ((positive, 'positive'), (negative, 'negative')):
            self.assertEqual(row['text'], accepted[name]['text'])
            self.assertEqual(row['text'][row['start']:row['end']], 'motiv')
            self.assertEqual(row['period_label'], 'synthetic')

    def test_review_rejects_edits_and_incomplete_decisions(self):
        fit = self.fit.select(['motiv'])
        self.generate(fit, [json.dumps([candidate('Byvägen blev ett motiv i hans album.',
                                                  'Avtalet slöts av ett helt annat motiv.')])])
        self.synth.export_review_csv(self.cache, self.csv)
        with self.assertRaisesRegex(ValueError, 'decision'):
            self.synth.import_review_csv(self.cache, self.csv)
        edit_review(self.csv, lambda i, row: row.update(positive_text='Changed text.', decision='accept'))
        with self.assertRaisesRegex(ValueError, 'immutable'):
            self.synth.import_review_csv(self.cache, self.csv)
        with self.assertRaisesRegex(ValueError, 'review'):
            self.synth.reviewed_pairs(fit, self.cache)

    def test_refill_preserves_accepted_rows_and_resumes_with_new_candidates(self):
        fit = self.fit.select(['motiv'])
        keep = candidate('En duk visade ett motiv ur medeltidens sagor.',
                         'Hon avslöjade vilket motiv de hade för strejken.')
        reject = candidate('På frimärket syns ett motiv med berg och fjäll.',
                           'Tidningens ledare ifrågasatte hans politiska motiv.')
        new = candidate('Gatulyktan blev hennes sista motiv i olja.',
                        'Han hittade inget tydligt motiv bakom hotet.')
        self.generate(fit, [json.dumps([keep, reject])])
        self.synth.export_review_csv(self.cache, self.csv)
        edit_review(self.csv, lambda i, row: row.update(decision='accept' if i == 0 else 'reject'))
        before = {path: path.read_bytes() for path in self.cache.rglob('*.json')}
        source = self.synth.refill_source(self.cache, self.csv)
        output = self.cache.parent / 'refill'
        responses = iter([reject, new])

        def generate_text(prompt, seed):
            self.assertIn('exakt ett', prompt)
            proposal = next(responses, None)
            return json.dumps([proposal] if proposal else [])

        with patch.object(self.synth, '_load_generator', return_value=(generate_text, {'gpu': 'T4'})):
            self.synth.generate_for_training(fit, output, MODEL, REVISION, 42, refill=source)
        with patch.object(self.synth, '_load_generator', side_effect=AssertionError('already cached')):
            self.synth.generate_for_training(fit, output, MODEL, REVISION, 42, refill=source)
        self.assertEqual(before, {path: path.read_bytes() for path in self.cache.rglob('*.json')})
        review = self.cache.parent / 'refill-review.csv'
        counts = self.synth.export_review_csv(output, review)
        self.assertEqual((counts['candidates'], counts['accepted'], counts['pending']), (2, 1, 1))
        with review.open(encoding='utf-8-sig', newline='') as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual([(row['positive_text'], row['decision']) for row in rows],
                         [(keep['positive']['text'], 'accept'), (new['positive']['text'], '')])
        edit_review(review, lambda i, row: row.update(decision='accept'))
        self.synth.import_review_csv(output, review)
        self.assertEqual(len(self.synth.reviewed_pairs(fit, output)['motiv']), 2)

    def test_fit_scope_rejects_changed_sources_and_does_not_open_heldout_cache(self):
        self.generate(self.fit, ['[]'])
        self.synth.export_review_csv(self.cache, self.csv)
        self.synth.import_review_csv(self.cache, self.csv)
        fit = self.fit.select(['motiv'])
        for path in self.cache.rglob('*.json'):
            if re.search(r'"word"\s*:\s*"park"', path.read_text(encoding='utf8')):
                path.write_text('invalid JSON', encoding='utf8')
        self.assertEqual(self.synth.reviewed_pairs(fit, self.cache), {'motiv': []})
        fit.rows[0] = {**fit.rows[0], 'sentence_id': 'unknown-source'}
        with self.assertRaisesRegex(ValueError, 'source'):
            self.synth.reviewed_pairs(fit, self.cache)

    def test_reuse_requires_sources_used_for_quality_checks_and_forms(self):
        fit = self.fit.select(['motiv'])
        fit.rows.extend(usage('motiv', sentence, f'Dramat uttryckte ett motiv om {sentence}.', 1)
                        for sentence in ('sorg', 'vrede', 'rädsla', 'hopp'))
        prompts = self.generate(fit, ['[]'])
        self.synth.export_review_csv(self.cache, self.csv)
        self.synth.import_review_csv(self.cache, self.csv)
        unused_in_prompt = {row['sentence_id'] for row in fit.rows if row['text'] not in prompts[0][0]}
        self.assertTrue(unused_in_prompt)
        fit.rows = [row for row in fit.rows if row['sentence_id'] not in unused_in_prompt]
        with self.assertRaisesRegex(ValueError, 'source'):
            self.synth.reviewed_pairs(fit, self.cache)

    def test_review_preserves_decisions_and_caps_accepted_pairs(self):
        fit = self.fit.select(['motiv'])
        candidates = [candidate(a, b) for a, b in [
            ('Ett motiv från sjön prydde gobelängen.', 'Avund utgjorde kunskapens enda motiv.'),
            ('Gatulyktan blev hennes sista motiv i olja.', 'Han hittade inget tydligt motiv bakom hotet.'),
            ('Utställningens motiv kretsade kring skördetiden.', 'En tyst rivalitet gav kusinerna ett motiv.'),
            ('Högar av vissna höstlöv bildade ett motiv för fotografen.', 'Sekreterarens verkliga motiv framkom aldrig.'),
            ('I den lilla bron såg Nils ett lockande motiv.', 'Deras gemensamma motiv var att rädda fabriken.'),
            ('En ensam skata blev tavlans huvudsakliga motiv.', 'Trötthet kan vara ett fullgott motiv för att stanna hemma.'),
            ('Konstnären förkastade detta motiv efter att ha sett terrängen.', 'Arvstvisten gav ett tänkbart motiv för förfalskningen.'),
        ]]
        self.generate(fit, [json.dumps(candidates[:4]), json.dumps(candidates[4:])])
        self.synth.export_review_csv(self.cache, self.csv)
        edit_review(self.csv, lambda i, row: row.update(decision='accept'))
        self.synth.import_review_csv(self.cache, self.csv)
        self.synth.export_review_csv(self.cache, self.csv)
        self.assertEqual(self.synth.import_review_csv(self.cache, self.csv)['accepted'], 7)
        self.assertEqual(len(self.synth.reviewed_pairs(fit, self.cache)['motiv']), 6)
