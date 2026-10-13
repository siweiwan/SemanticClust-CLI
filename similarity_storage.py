"""Bounded-memory cosine comparison and local result storage."""

import csv
import heapq
import os
import sqlite3
import tempfile
from contextlib import closing, contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


MAX_EXCEL_ROWS = 1_048_575  # Header occupies the remaining worksheet row.
SIMILARITY_BLOCK_SIZE = 256
RESULT_COLUMNS = ['ID_A', 'Text_A', 'ID_B', 'Text_B', 'Similarity', 'Rank']
ORDERED_RESULTS = """
    SELECT s.ID_A, a.Text, s.ID_B, b.Text, s.Similarity
    FROM Similarities AS s
    JOIN Texts AS a ON a.ID = s.ID_A
    JOIN Texts AS b ON b.ID = s.ID_B
    ORDER BY s.Similarity DESC, s.ID_A, s.ID_B
"""


@dataclass
class SimilaritySummary:
    count: int
    top_pairs: list  # (ID_A, ID_B, Similarity), ordered by score then IDs.


@contextmanager
def new_output_path(output_file):
    """Publish only a completed file; clean up after errors or Ctrl+C."""
    destination = Path(output_file).resolve()
    if destination.exists():
        raise FileExistsError(f"文件已存在，请使用新文件名: {destination}")
    fd, temporary = tempfile.mkstemp(
        prefix=f'.{destination.stem}_', suffix=destination.suffix,
        dir=destination.parent,
    )
    os.close(fd)
    try:
        yield temporary
        if destination.exists():
            raise FileExistsError(f"文件已存在，请使用新文件名: {destination}")
        os.rename(temporary, destination)
    finally:
        for path in (temporary, temporary + '-journal'):
            if os.path.exists(path):
                os.unlink(path)


def open_result_database(database_file):
    """Read existing results without creating or modifying a database."""
    uri = Path(database_file).resolve().as_uri() + '?mode=ro'
    return sqlite3.connect(uri, uri=True)


def result_count(connection):
    return connection.execute('SELECT COUNT(*) FROM Similarities').fetchone()[0]


def iter_ranked_results(connection, limit=None):
    query = ORDERED_RESULTS
    parameters = ()
    if limit is not None:
        if limit <= 0:
            raise ValueError('导出条数必须大于 0')
        query += ' LIMIT ?'
        parameters = (int(limit),)
    for rank, row in enumerate(connection.execute(query, parameters), 1):
        yield (*row, rank)


def _create_schema(connection, texts, selected_a, selected_b, args):
    connection.execute('PRAGMA temp_store = FILE')
    connection.execute('PRAGMA cache_size = -16384')
    connection.executescript("""
        CREATE TABLE Texts (ID INTEGER PRIMARY KEY, Text TEXT NOT NULL);
        CREATE TABLE Similarities (
            ID_A INTEGER NOT NULL REFERENCES Texts(ID),
            ID_B INTEGER NOT NULL REFERENCES Texts(ID),
            Similarity REAL NOT NULL,
            PRIMARY KEY (ID_A, ID_B)
        ) WITHOUT ROWID;
        CREATE TABLE Args (Parameter TEXT PRIMARY KEY, Value TEXT NOT NULL);
        CREATE VIEW Result AS
            SELECT s.ID_A, a.Text AS Text_A, s.ID_B, b.Text AS Text_B,
                   s.Similarity,
                   ROW_NUMBER() OVER (
                       ORDER BY s.Similarity DESC, s.ID_A, s.ID_B
                   ) AS Rank
            FROM Similarities AS s
            JOIN Texts AS a ON a.ID = s.ID_A
            JOIN Texts AS b ON b.ID = s.ID_B;
    """)
    with connection:
        connection.executemany(
            'INSERT INTO Texts VALUES (?, ?)',
            ((idx, texts[idx - 1]) for idx in sorted(set(selected_a) | set(selected_b))),
        )
        connection.executemany(
            'INSERT INTO Args VALUES (?, ?)',
            ((key, str(value)) for key, value in args.items()),
        )


def _update_top_pairs(heap, scores, ids_a, ids_b):
    """Consider at most ten candidates per tile, with deterministic ties."""
    flat = scores.ravel()
    valid_count = int(np.count_nonzero(np.isfinite(flat)))
    if not valid_count:
        return
    count = min(10, valid_count)
    threshold = np.partition(flat, len(flat) - count)[len(flat) - count]
    higher = np.flatnonzero(flat > threshold)
    tied = np.flatnonzero(flat == threshold)[:count - len(higher)]
    for index in np.concatenate((higher, tied)):
        i, j = divmod(int(index), len(ids_b))
        entry = (float(flat[index]), -int(ids_a[i]), -int(ids_b[j]))
        if len(heap) < 10:
            heapq.heappush(heap, entry)
        elif entry > heap[0]:
            heapq.heapreplace(heap, entry)


def compute_similarity(embeddings, texts, selected_a, selected_b,
                       exclude_self=False, database_file=None, args=None,
                       block_size=SIMILARITY_BLOCK_SIZE, progress=None):
    """Compute every directed pair without retaining the entire matrix."""
    if block_size <= 0:
        raise ValueError('分块大小必须大于 0')
    if embeddings.ndim != 2 or len(embeddings) != len(texts):
        raise ValueError('向量必须是二维数组，且向量数量与文本数量一致')
    selected_a = sorted(set(selected_a))
    selected_b = sorted(set(selected_b))
    if any(idx < 1 or idx > len(texts) for idx in selected_a + selected_b):
        raise ValueError('文本序号越界')
    overlap = len(set(selected_a) & set(selected_b)) if exclude_self else 0
    total = len(selected_a) * len(selected_b) - overlap
    if total == 0:
        raise ValueError('排除自身对后没有可展示的结果')
    ids_a = np.asarray(selected_a, dtype=np.int64)
    ids_b = np.asarray(selected_b, dtype=np.int64)
    heap = []
    done = 0
    output_context = new_output_path(database_file) if database_file else nullcontext(None)
    with output_context as temporary:
        connection_context = closing(sqlite3.connect(temporary)) if temporary else nullcontext(None)
        with connection_context as connection:
            if connection is not None:
                parameters = dict(args or {})
                parameters.update(Count_A=len(ids_a), Count_B=len(ids_b),
                                  ExcludeSelf=exclude_self, PairCount=total,
                                  SchemaVersion=1, BlockSize=block_size)
                _create_schema(connection, texts, selected_a, selected_b, parameters)
            for start_a in range(0, len(ids_a), block_size):
                batch_a = ids_a[start_a:start_a + block_size]
                vectors_a = embeddings[batch_a - 1]
                for start_b in range(0, len(ids_b), block_size):
                    batch_b = ids_b[start_b:start_b + block_size]
                    scores = cosine_similarity(vectors_a, embeddings[batch_b - 1])
                    if not np.isfinite(scores).all():
                        raise ValueError('相似度包含无效数值，请检查向量文件')
                    # Float32 normalization/dot products can slightly exceed +/-1.
                    # Clamp before ranking/storage, and before the self-pair mask.
                    np.clip(scores, -1.0, 1.0, out=scores)
                    if exclude_self:
                        scores[batch_a[:, None] == batch_b[None, :]] = -np.inf
                    rows, columns = np.nonzero(np.isfinite(scores))
                    if connection is not None:
                        with connection:
                            connection.executemany(
                                'INSERT INTO Similarities VALUES (?, ?, ?)',
                                ((int(batch_a[i]), int(batch_b[j]), float(scores[i, j]))
                                 for i, j in zip(rows, columns)),
                            )
                    _update_top_pairs(heap, scores, batch_a, batch_b)
                    done += len(rows)
                    if progress:
                        progress(done, total)
            if connection is not None:
                print('\n  正在建立相似度索引（大数据量时需要一些时间）...', flush=True)
                with connection:
                    connection.execute(
                        'CREATE INDEX SimilarityOrder ON Similarities '
                        '(Similarity DESC, ID_A, ID_B)'
                    )
    top_pairs = [(-a, -b, score) for score, a, b in sorted(heap, reverse=True)]
    return SimilaritySummary(done, top_pairs)


def export_results(database_file, output_file, limit=None, progress=None):
    """Stream a globally ordered result or its first N rows to XLSX/CSV."""
    extension = Path(output_file).suffix.lower()
    if extension not in ('.xlsx', '.csv'):
        raise ValueError('仅支持导出 .xlsx 或 .csv')
    with closing(open_result_database(database_file)) as connection:
        total = result_count(connection)
        if limit is not None:
            if limit <= 0:
                raise ValueError('导出条数必须大于 0')
            total = min(total, limit)
        args = list(connection.execute('SELECT Parameter, Value FROM Args'))
        if limit is not None:
            args.append(('ExportLimit', str(limit)))
        rows = iter_ranked_results(connection, limit)
        with new_output_path(output_file) as temporary:
            if extension == '.csv':
                args_file = str(Path(output_file).with_suffix('')) + '_Args.csv'
                with new_output_path(args_file) as temporary_args:
                    with open(temporary, 'w', encoding='utf-8-sig', newline='') as stream:
                        writer = csv.writer(stream)
                        writer.writerow(RESULT_COLUMNS)
                        for done, row in enumerate(rows, 1):
                            writer.writerow(row)
                            if progress and (done % 10_000 == 0 or done == total):
                                progress(done, total)
                    with open(temporary_args, 'w', encoding='utf-8-sig', newline='') as stream:
                        writer = csv.writer(stream)
                        writer.writerow(['Parameter', 'Value'])
                        writer.writerows(args)
            else:
                from openpyxl import Workbook
                workbook = Workbook(write_only=True)
                worksheets = []
                try:
                    pages = max(1, (total + MAX_EXCEL_ROWS - 1) // MAX_EXCEL_ROWS)
                    sheet = None
                    for done, row in enumerate(rows, 1):
                        if (done - 1) % MAX_EXCEL_ROWS == 0:
                            page = (done - 1) // MAX_EXCEL_ROWS + 1
                            sheet = workbook.create_sheet(f'Result_{page}' if pages > 1 else 'Result')
                            worksheets.append(sheet)
                            sheet.append(RESULT_COLUMNS)
                        sheet.append(row)
                        if progress and (done % 10_000 == 0 or done == total):
                            progress(done, total)
                    if sheet is None:
                        sheet = workbook.create_sheet('Result')
                        worksheets.append(sheet)
                        sheet.append(RESULT_COLUMNS)
                    sheet = workbook.create_sheet('Args')
                    worksheets.append(sheet)
                    sheet.append(['Parameter', 'Value'])
                    for row in args:
                        sheet.append(row)
                    workbook.save(temporary)
                finally:
                    workbook.close()
                    # Also dispose of openpyxl's worksheet temporary files on failure.
                    for sheet in worksheets:
                        if not sheet.closed:
                            sheet.close()
                        if sheet._writer and os.path.exists(sheet._writer.out):
                            sheet._writer.cleanup()
    return str(Path(output_file).resolve())
