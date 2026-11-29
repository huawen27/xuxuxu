import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from semeval_task3.runtime import file_hash, fingerprint


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(importlib.util.find_spec('IPython'), 'Notebook source-cell checks require IPython')
class ResearchNotebookTests(unittest.TestCase):
    def test_visible_source_cells_restore_the_exact_completed_experiment_code(self):
        from IPython.core.interactiveshell import InteractiveShell

        path = ROOT/'scripts/build_s2_research_notebooks.py'
        spec = importlib.util.spec_from_file_location('research_notebooks', path)
        builder = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(builder)
        for candidate in builder.NOTEBOOKS:
            notebook = builder.make_notebook(candidate)
            with self.subTest(candidate=candidate), tempfile.TemporaryDirectory() as temp:
                project = Path(temp)
                for name in ('src/semeval_task3', 'scripts', 'configs', 'splits/SV'):
                    (project/name).mkdir(parents=True, exist_ok=True)
                shell = InteractiveShell.instance()
                shell.user_ns['project'] = project
                shell.user_ns['TEST_PROJECT'] = project
                config = next(c for c in notebook['cells'] if 'experiment_config' in c['metadata'].get('tags', []))
                setup = next(c for c in notebook['cells'] if 'source_setup' in c['metadata'].get('tags', []))
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertTrue(shell.run_cell(''.join(config['source']), store_history=False).success)
                    setup_source = ''.join(setup['source']).replace(
                        "project = Path('/content')/f'semeval_research_{EXPERIMENT_NAME}'", 'project = TEST_PROJECT')
                    self.assertTrue(shell.run_cell(setup_source, store_history=False).success)
                    for cell in notebook['cells']:
                        if cell['cell_type'] != 'code':
                            continue
                        source = ''.join(cell['source'])
                        compile(shell.input_transformer_manager.transform_cell(source), '<notebook>', 'exec')
                        if 'source_file' in cell['metadata']:
                            self.assertTrue(shell.run_cell(source, store_history=False).success)
                    verification = next(c for c in notebook['cells'] if 'source_integrity' in c['metadata'].get('tags', []))
                    self.assertTrue(shell.run_cell(''.join(verification['source']), store_history=False).success)
                    self.assertEqual(shell.user_ns['changed_files'], [])
                with ZipFile(ROOT/'结果分析'/f'{candidate}-analysis.zip') as archive:
                    protocol = json.loads(archive.read('summary.json'))['protocol']
                source_hash = fingerprint({p.name: file_hash(p) for p in (project/'src/semeval_task3').glob('*.py')})
                self.assertEqual(source_hash, protocol['source_hash'])
                self.assertEqual(file_hash(project/'scripts/run_s2_lora_model.py'), protocol['runner_hash'])
                full_text = '\n'.join(''.join(c['source']) for c in notebook['cells'])
                for visible in ('class CrossEncoder', 'def fit(', 'def save_checkpoint(',
                                'class ClassifierSelector', 'def run_folds(', 'training.log'):
                    self.assertIn(visible, full_text)
                config = next(c for c in notebook['cells'] if 'experiment_config' in c['metadata'].get('tags', []))
                scope = {}
                exec(''.join(config['source']), scope)
                self.assertEqual(scope['MODE'], 'analysis')
                self.assertEqual(scope['SEED'], 42)
                self.assertEqual(scope['MAX_EPOCHS'], 4)
                self.assertEqual(scope['LEARNING_RATES'], [2e-5, 1e-4])
