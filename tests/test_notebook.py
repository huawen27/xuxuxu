import ast
import json
import tempfile
import unittest
import os
import sys
import zipfile
from types import SimpleNamespace
from pathlib import Path


class NotebookTests(unittest.TestCase):
    def test_colab_bootstrap_refreshes_an_explicit_data_archive(self):
        root=Path(__file__).resolve().parents[1]
        notebook=json.loads((root/'notebooks/task3.ipynb').read_text(encoding='utf8'))
        bootstrap=''.join(notebook['cells'][3]['source'])
        with tempfile.TemporaryDirectory() as td:
            base=Path(td); project_zip=base/'project.zip'; data_zip=base/'dev.zip'
            with zipfile.ZipFile(project_zip,'w') as z:
                z.writestr('src/semeval_task3/__init__.py','')
                z.write(root/'src/semeval_task3/packaging.py','src/semeval_task3/packaging.py')
            def data(version):
                with zipfile.ZipFile(data_zip,'w') as z: z.writestr('SV/usages.jsonl',json.dumps({'version':version}))
            data(1)
            scope={'IN_COLAB':True,'drive':SimpleNamespace(mount=lambda p:None),'files':SimpleNamespace(upload=lambda:{}),
                   'PROJECT_DIR':base/'work','DRIVE_BASE':base/'drive','PROJECT_ZIP':str(project_zip),'DATA_ZIP':str(data_zip),'INPUT_ZIP':'',
                   'Path':Path,'sys':sys,'os':os,'json':json}
            previous_cwd=Path.cwd(); previous_path=sys.path.copy()
            previous_modules={k:v for k,v in sys.modules.items() if k.startswith('semeval_task3')}
            try:
                exec(compile(bootstrap,'bootstrap','exec'),scope)
                self.assertEqual(json.loads((base/'work/dev/SV/usages.jsonl').read_text())['version'],1)
                data(2)
                exec(compile(bootstrap,'bootstrap','exec'),scope)
                self.assertEqual(json.loads((base/'work/dev/SV/usages.jsonl').read_text())['version'],2)
            finally:
                os.chdir(previous_cwd); sys.path[:]=previous_path
                for name in [k for k in sys.modules if k.startswith('semeval_task3')]: del sys.modules[name]
                sys.modules.update(previous_modules)

    def test_default_notebook_executes_cpu_validation_without_training(self):
        root=Path(__file__).resolve().parents[1]
        notebook=json.loads((root/'notebooks/task3.ipynb').read_text(encoding='utf8'))
        self.assertEqual(notebook['nbformat'],4)
        with tempfile.TemporaryDirectory() as td:
            scope={'__name__':'__main__','TASK3_TEST_PERSISTENT_DIR':td}
            for index,cell in enumerate(notebook['cells']):
                if cell['cell_type']=='code':
                    source=''.join(cell['source'])
                    ast.parse(source)
                    exec(compile(source,f'notebook-cell-{index}','exec'),scope)
            self.assertEqual(scope['audit_report']['usages'],1983)
            self.assertEqual(scope['RUN_PATHS'],[])
            self.assertFalse(scope['CONFIG']['run_subtask1_training'])
            self.assertFalse(scope['CONFIG']['run_subtask2_training'])
            self.assertTrue((Path(td)/'reports/SV/data_audit.json').exists())
            self.assertFalse((Path(td)/'runs').exists())


if __name__=='__main__': unittest.main()
