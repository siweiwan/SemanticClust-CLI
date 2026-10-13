import io
import os
import tempfile
import unittest
from contextlib import ExitStack, closing, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

import main
from similarity_storage import open_result_database, result_count


class SimilarityCliTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(
            prefix='.similarity-cli-', dir=Path(__file__).resolve().parents[1],
        )
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.old_directory = Path.cwd()
        os.chdir(self.root)
        self.addCleanup(os.chdir, self.old_directory)
        temporary_root = patch.object(tempfile, 'tempdir', str(self.root))
        temporary_root.start()
        self.addCleanup(temporary_root.stop)
        np.save('vectors.npy', np.eye(3, dtype=np.float32))
        pd.DataFrame({'text': ['甲', '乙', '丙'], 'model_name': ['test'] * 3,
                      'dimension': [3] * 3}).to_csv('meta.csv', index=False)

    def run_similarity(self, mode):
        output = io.StringIO()
        with ExitStack() as stack:
            stack.enter_context(patch.object(main, 'select_paired_files', return_value=('vectors.npy', 'meta.csv')))
            stack.enter_context(patch.object(main, 'unified_selector', side_effect=[[1, 2], [2, 3]]))
            stack.enter_context(patch.object(main, 'set_key'))
            stack.enter_context(patch.object(main.questionary, 'confirm', side_effect=[
                Mock(ask=Mock(return_value=True)), Mock(ask=Mock(return_value=mode is not None)),
            ]))
            stack.enter_context(patch.object(main, 'select_result_format', return_value=mode))
            stack.enter_context(patch('builtins.input', return_value=''))
            stack.enter_context(redirect_stdout(output))
            main.step_similarity()
        self.assertNotIn('失败', output.getvalue())
        self.assertIn('共 3 个相似度对', output.getvalue())
        return output.getvalue()

    def test_sqlite_cli_and_existing_result_export(self):
        self.run_similarity('sqlite')
        database = next(self.root.glob('SimilarityResult_*.sqlite'))
        with closing(open_result_database(database)) as connection:
            self.assertEqual(result_count(connection), 3)
            args = dict(connection.execute('SELECT Parameter, Value FROM Args'))
            self.assertEqual(args['Selection_A'], '1-2')
            self.assertEqual(args['Selection_B'], '2-3')
            self.assertEqual(args['model_name'], 'test')
        output = io.StringIO()
        with patch.object(main.questionary, 'path', return_value=Mock(ask=Mock(return_value=str(database)))), \
                patch.object(main.questionary, 'select', return_value=Mock(ask=Mock(return_value='csv'))), \
                patch.object(main.questionary, 'text', return_value=Mock(ask=Mock(return_value='2'))), \
                patch('builtins.input', return_value=''), redirect_stdout(output):
            main.step_result_export()
        self.assertNotIn('失败', output.getvalue())
        exported = next(self.root.glob('SimilarityExport_*.csv'))
        result = pd.read_csv(exported)
        self.assertEqual(result['Rank'].tolist(), [1, 2])
        self.assertTrue(database.exists())

    def test_excel_and_csv_cli_cleanup_intermediate_database(self):
        for mode in ('xlsx', 'csv'):
            with self.subTest(mode=mode):
                self.run_similarity(mode)
                output = next(self.root.glob(f'SimilarityResult_*.{mode}'))
                rows = pd.read_excel(output) if mode == 'xlsx' else pd.read_csv(output)
                self.assertEqual(rows['Rank'].tolist(), [1, 2, 3])
                self.assertFalse(list(self.root.glob('.similarity-*')))
                self.assertFalse(list(self.root.glob('*.sqlite')))

    def test_preview_does_not_save_results(self):
        self.run_similarity(None)
        self.assertEqual(sorted(path.name for path in self.root.iterdir()), ['meta.csv', 'vectors.npy'])


if __name__ == '__main__':
    unittest.main()
