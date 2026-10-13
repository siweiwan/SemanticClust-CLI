import csv
import io
import sqlite3
import tempfile
import unittest
from contextlib import closing, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
from openpyxl import load_workbook
from sklearn.metrics.pairwise import cosine_similarity

import similarity_storage as storage


class SimilarityStorageTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(
            prefix='.similarity-test-', dir=Path(__file__).resolve().parents[1],
        )
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        temporary_root = patch.object(tempfile, 'tempdir', str(self.root))
        temporary_root.start()
        self.addCleanup(temporary_root.stop)
        self.database = self.root / '中文结果 #1.sqlite'
        self.vectors = np.array([
            [1, 0, 0], [0, 1, 0], [1, 1, 0],
            [-1, 0, 0], [0, 0, 0], [1, 0, 0],
        ], dtype=np.float32)
        self.texts = ['中文,带逗号', '文本\n换行', '重复文本', '负相似度', '零向量', '重复文本']

    def compute(self, a=None, b=None, exclude_self=True, database=True, **kwargs):
        with redirect_stdout(io.StringIO()):
            return storage.compute_similarity(
                self.vectors, self.texts, a or [1, 2, 3, 4, 5, 6],
                b or [1, 2, 3, 4, 5, 6], exclude_self,
                database_file=self.database if database else None,
                args={'ProcessTime': 'test', 'Selection_A': '1-6'},
                block_size=2, **kwargs,
            )

    def test_all_directed_pairs_match_full_cosine_matrix(self):
        expected = cosine_similarity(self.vectors)
        progress = []
        summary = self.compute(progress=lambda done, total: progress.append((done, total)))
        with closing(storage.open_result_database(self.database)) as connection:
            pairs = list(connection.execute('SELECT ID_A, ID_B, Similarity FROM Similarities'))
            self.assertEqual(len(pairs), 30)
            for a, b, score in pairs:
                self.assertNotEqual(a, b)
                self.assertAlmostEqual(score, float(expected[a - 1, b - 1]), places=6)
            self.assertEqual(connection.execute('PRAGMA quick_check').fetchone()[0], 'ok')
            self.assertEqual(connection.execute('SELECT COUNT(*) FROM Texts').fetchone()[0], 6)
            args = dict(connection.execute('SELECT Parameter, Value FROM Args'))
            self.assertEqual(args['PairCount'], '30')
            self.assertEqual(args['ExcludeSelf'], 'True')
            self.assertEqual(args['ProcessTime'], 'test')
            ordered = sorted(pairs, key=lambda row: (-row[2], row[0], row[1]))
            self.assertEqual(summary.top_pairs, ordered[:10])
            view = list(connection.execute('SELECT * FROM Result ORDER BY Rank'))
            self.assertEqual([row[5] for row in view], list(range(1, 31)))
            self.assertEqual([(row[0], row[2], row[4]) for row in view], ordered)
            self.assertEqual(view[0][1], self.texts[view[0][0] - 1])
        self.assertEqual(summary.count, 30)
        self.assertEqual(progress[-1], (30, 30))
        self.assertEqual([item[0] for item in progress], sorted(item[0] for item in progress))

    def test_overlap_and_keep_self(self):
        summary = self.compute(a=[4, 1, 3], b=[6, 3, 1], exclude_self=False)
        self.assertEqual(summary.count, 9)
        with closing(storage.open_result_database(self.database)) as connection:
            self.assertEqual(connection.execute(
                'SELECT COUNT(*) FROM Similarities WHERE ID_A = ID_B'
            ).fetchone()[0], 2)

    def test_preview_uses_bounded_tiles_without_creating_database(self):
        original = storage.cosine_similarity
        shapes = []

        def record(a, b):
            shapes.append((len(a), len(b)))
            return original(a, b)

        with patch.object(storage, 'cosine_similarity', side_effect=record):
            summary = self.compute(database=False)
        self.assertEqual(summary.count, 30)
        self.assertEqual(len(shapes), 9)
        self.assertTrue(all(a <= 2 and b <= 2 for a, b in shapes))
        self.assertEqual(list(self.root.iterdir()), [])

    def test_top_ten_ties_are_stable_across_tiles(self):
        self.vectors[:] = 0
        summary = self.compute(database=False)
        expected = [(a, b, 0.0) for a in range(1, 7) for b in range(1, 7) if a != b]
        self.assertEqual(summary.top_pairs, expected[:10])

    def test_roundoff_is_clamped_before_ranking_storage_and_export(self):
        # Two slightly different overshoots should tie at exactly 1 after clamping.
        scores = np.array([[1.0000001, -1.0000001], [1.0000006, 0.25]], dtype=np.float32)
        with patch.object(storage, 'cosine_similarity', return_value=scores):
            summary = self.compute(a=[1, 2], b=[3, 4])
        self.assertEqual(summary.top_pairs, [(1, 3, 1.0), (2, 3, 1.0),
                                             (2, 4, 0.25), (1, 4, -1.0)])
        with closing(storage.open_result_database(self.database)) as connection:
            self.assertEqual(connection.execute(
                'SELECT MIN(Similarity), MAX(Similarity) FROM Similarities'
            ).fetchone(), (-1.0, 1.0))
        for extension in ('.csv', '.xlsx'):
            output = self.root / ('bounded' + extension)
            storage.export_results(self.database, output)
            if extension == '.csv':
                with output.open(encoding='utf-8-sig', newline='') as stream:
                    rows = list(csv.reader(stream))[1:]
            else:
                with closing(load_workbook(output, read_only=True)) as workbook:
                    rows = list(workbook['Result'].values)[1:]
            self.assertEqual([float(row[4]) for row in rows], [1.0, 1.0, 0.25, -1.0])

    def test_self_pair_mask_is_applied_after_clamping(self):
        scores = np.array([[1.0000006, 0.25], [0.25, 1.0000006]], dtype=np.float32)
        with patch.object(storage, 'cosine_similarity', return_value=scores):
            summary = self.compute(a=[1, 2], b=[1, 2], database=False)
        self.assertEqual(summary.count, 2)
        self.assertEqual(summary.top_pairs, [(1, 2, 0.25), (2, 1, 0.25)])

    def test_nonfinite_scores_are_rejected_before_clamping(self):
        for invalid in (np.inf, -np.inf, np.nan):
            with self.subTest(invalid=invalid):
                scores = np.array([[invalid]], dtype=np.float32)
                with patch.object(storage, 'cosine_similarity', return_value=scores):
                    with self.assertRaises(ValueError):
                        self.compute(a=[1], b=[2])
                self.assertFalse(self.database.exists())

    def test_mmap_and_random_vectors_match_original(self):
        rng = np.random.default_rng(42)
        vectors = rng.normal(size=(17, 11)).astype(np.float32)
        np.save(self.root / 'vectors.npy', vectors)
        vectors_mmap = np.load(self.root / 'vectors.npy', mmap_mode='r')
        self.vectors, self.texts = vectors_mmap, [str(i) for i in range(17)]
        a, b = [1, 3, 4, 12, 16], [2, 4, 8, 12, 15, 17]
        summary = self.compute(a=a, b=b)
        expected = cosine_similarity(vectors[np.array(a) - 1], vectors[np.array(b) - 1])
        with closing(storage.open_result_database(self.database)) as connection:
            actual = {(x, y): score for x, y, score in connection.execute(
                'SELECT ID_A, ID_B, Similarity FROM Similarities')}
        self.assertEqual(summary.count, len(a) * len(b) - 2)
        for i, x in enumerate(a):
            for j, y in enumerate(b):
                if x != y:
                    self.assertAlmostEqual(actual[x, y], float(expected[i, j]), places=6)
        del vectors_mmap
        self.vectors = None  # Release the Windows memory-mapped file before cleanup.

    def test_failure_and_interrupt_do_not_publish_partial_database(self):
        for exception in (RuntimeError('模拟磁盘写入失败'), KeyboardInterrupt()):
            with self.subTest(exception=type(exception)):
                def fail(done, total):
                    raise exception
                with self.assertRaises(type(exception)):
                    self.compute(progress=fail)
                self.assertEqual(list(self.root.iterdir()), [])

    def test_existing_database_is_not_overwritten(self):
        self.database.write_bytes(b'existing')
        with self.assertRaises(FileExistsError):
            self.compute()
        self.assertEqual(self.database.read_bytes(), b'existing')

    def test_invalid_and_empty_inputs(self):
        with self.assertRaises(ValueError):
            self.compute(a=[1], b=[1])
        with self.assertRaises(ValueError):
            self.compute(a=[99])
        self.assertFalse(self.database.exists())

    def test_csv_export_preserves_text_ranking_and_args(self):
        self.compute()
        output = self.root / 'results.csv'
        progress = []
        storage.export_results(self.database, output, limit=7,
                               progress=lambda done, total: progress.append((done, total)))
        with output.open(encoding='utf-8-sig', newline='') as stream:
            rows = list(csv.reader(stream))
        self.assertEqual(rows[0], storage.RESULT_COLUMNS)
        self.assertEqual(len(rows), 8)
        with closing(storage.open_result_database(self.database)) as connection:
            expected = list(storage.iter_ranked_results(connection, 7))
        self.assertEqual(rows[1:], [[str(value) for value in row] for row in expected])
        self.assertEqual(progress[-1], (7, 7))
        with (self.root / 'results_Args.csv').open(encoding='utf-8-sig', newline='') as stream:
            args = dict(list(csv.reader(stream))[1:])
        self.assertEqual(args['ExportLimit'], '7')
        self.assertEqual(args['PairCount'], '30')

    def test_excel_export_paginates_and_preserves_global_rank(self):
        self.compute()
        output = self.root / 'results.xlsx'
        with patch.object(storage, 'MAX_EXCEL_ROWS', 4):
            storage.export_results(self.database, output, limit=9)
        with closing(load_workbook(output, read_only=True)) as workbook:
            self.assertEqual(workbook.sheetnames, ['Result_1', 'Result_2', 'Result_3', 'Args'])
            rows = []
            for name in workbook.sheetnames[:-1]:
                sheet_rows = list(workbook[name].values)
                self.assertEqual(list(sheet_rows[0]), storage.RESULT_COLUMNS)
                self.assertLessEqual(len(sheet_rows), 5)
                rows.extend(sheet_rows[1:])
            self.assertEqual([row[-1] for row in rows], list(range(1, 10)))
            self.assertEqual(rows[0][1], self.texts[rows[0][0] - 1])
            self.assertEqual(dict(list(workbook['Args'].values)[1:])['ExportLimit'], '9')

    def test_export_interrupt_cleans_up_temporary_files(self):
        self.compute()
        for extension in ('.csv', '.xlsx'):
            with self.subTest(extension=extension):
                def fail(done, total):
                    raise KeyboardInterrupt()
                with self.assertRaises(KeyboardInterrupt):
                    storage.export_results(self.database, self.root / ('failed' + extension), progress=fail)
                self.assertEqual(list(self.root.iterdir()), [self.database])

    def test_existing_export_is_not_overwritten(self):
        self.compute()
        output = self.root / 'results.csv'
        output.write_text('existing', encoding='utf-8')
        with self.assertRaises(FileExistsError):
            storage.export_results(self.database, output)
        self.assertEqual(output.read_text(encoding='utf-8'), 'existing')

    def test_missing_database_is_not_created(self):
        with self.assertRaises(sqlite3.OperationalError):
            storage.open_result_database(self.database)
        self.assertFalse(self.database.exists())


if __name__ == '__main__':
    unittest.main()
