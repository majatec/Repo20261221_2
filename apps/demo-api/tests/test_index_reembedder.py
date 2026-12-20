"""index_reembedder のテスト

既存の索引の本文を、回の名前と資料名をつけて埋め込み直す処理を確かめる。教材ファイルも
tiktoken の辞書も使わずに確かめられるよう、索引はテストの中で直接作る。
"""

import sqlite3
from pathlib import Path

import pytest

from src.infrastructure.index_db import EmbeddingModel, create_index_schema, get_index_meta
from src.infrastructure.index_reembedder import RetryingEmbedder, reembed_index
from src.infrastructure.retrieval.sqlite_retriever import _blob_to_embedding, _embedding_to_blob

_OLD_MODEL = EmbeddingModel(name="old-model", dimensions=2)
_NEW_MODEL = EmbeddingModel(name="new-model", dimensions=3)


class RecordingEmbedder:
    """埋め込みに渡された文を記録し、文の長さから決まるベクトルを返す"""

    model = _NEW_MODEL

    def __init__(self) -> None:
        self.texts: list[str] = []

    async def embed(self, text: str) -> list[float]:
        return (await self.embed_batch([text]))[0]

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        self.texts.extend(texts)
        return [[float(len(t)), 1.0, 0.0] for t in texts]


class RateLimitedError(Exception):
    def __init__(self, code: int) -> None:
        super().__init__(f"code {code}")
        self.code = code


class FlakyEmbedder(RecordingEmbedder):
    """最初の failures 回は、決まったコードの例外で失敗する"""

    def __init__(self, failures: int, code: int = 429) -> None:
        super().__init__()
        self._failures = failures
        self._code = code

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        if self._failures > 0:
            self._failures -= 1
            raise RateLimitedError(self._code)
        return await super().embed_batch(texts)


def _make_index(path: Path) -> None:
    conn = sqlite3.connect(path)
    create_index_schema(conn, embedding_model=_OLD_MODEL)
    conn.execute("INSERT INTO courses (slug, title, position) VALUES ('c', '講座', 0)")
    conn.execute(
        "INSERT INTO lectures (course_slug, slug, title, position) VALUES ('c', 'lecture-02', '第2回', 1)"
    )
    conn.execute(
        "INSERT INTO materials (id, course_slug, lecture_slug, title, file_name, visible, position) "
        "VALUES ('m1', 'c', 'lecture-02', '第二回宿題資料', 'hw.txt', 1, 0)"
    )
    conn.execute(
        "INSERT INTO blocks (id, material_id, block_number, content, page_number) "
        "VALUES ('b1', 'm1', 1, '宿題の提出とルール。発展の条件。', NULL)"
    )
    for idx, text in enumerate(["宿題の提出とルール。", "発展の条件。"]):
        conn.execute(
            "INSERT INTO chunks (block_id, chunk_idx, chunk_text, embedding) VALUES ('b1', ?, ?, ?)",
            (idx, text, _embedding_to_blob([0.5, 0.5])),
        )
    conn.commit()
    conn.close()


def _chunks(path: Path) -> list[tuple[str, list[float]]]:
    conn = sqlite3.connect(path)
    rows = conn.execute("SELECT chunk_text, embedding FROM chunks ORDER BY chunk_idx").fetchall()
    conn.close()
    return [(text, list(_blob_to_embedding(blob))) for text, blob in rows]


async def _no_sleep(_: float) -> None:
    return None


class TestReembedIndex:
    async def test_チャンクを回の名前と資料名をつけて埋め込み直し_本文は変えない(
        self, tmp_path: Path
    ) -> None:
        source, output = tmp_path / "index.sqlite", tmp_path / "out.sqlite"
        _make_index(source)
        embedder = RecordingEmbedder()

        count = await reembed_index(source, output, embedder)

        assert count == 2
        assert embedder.texts == [
            "第2回 第二回宿題資料\n宿題の提出とルール。",
            "第2回 第二回宿題資料\n発展の条件。",
        ]
        assert [text for text, _ in _chunks(output)] == ["宿題の提出とルール。", "発展の条件。"]
        assert _chunks(output)[0][1] == [float(len(embedder.texts[0])), 1.0, 0.0]

    async def test_元の索引は変えず_新しい埋め込みモデルを出力のメタ情報に記録する(
        self, tmp_path: Path
    ) -> None:
        source, output = tmp_path / "index.sqlite", tmp_path / "out.sqlite"
        _make_index(source)

        await reembed_index(source, output, RecordingEmbedder())

        assert [vec for _, vec in _chunks(source)] == [[0.5, 0.5], [0.5, 0.5]]
        conn = sqlite3.connect(output)
        conn.row_factory = sqlite3.Row
        assert get_index_meta(conn, "embedding_model") == "new-model"
        assert get_index_meta(conn, "embedding_dimensions") == "3"
        conn.close()

    async def test_出力先がすでにあれば上書きせずに止める(self, tmp_path: Path) -> None:
        source, output = tmp_path / "index.sqlite", tmp_path / "out.sqlite"
        _make_index(source)
        output.write_bytes(b"keep")

        with pytest.raises(FileExistsError):
            await reembed_index(source, output, RecordingEmbedder())

        assert output.read_bytes() == b"keep"


class TestRetryingEmbedder:
    async def test_レート制限で失敗したら待って再試行する(self) -> None:
        waits: list[float] = []

        async def sleep(seconds: float) -> None:
            waits.append(seconds)

        embedder = RetryingEmbedder(
            FlakyEmbedder(failures=2), max_attempts=3, first_wait_seconds=10, sleep=sleep
        )

        assert await embedder.embed_batch(["a"]) == [[1.0, 1.0, 0.0]]
        assert waits == [10, 20]

    async def test_再試行の上限を超えたら例外を伝える(self) -> None:
        embedder = RetryingEmbedder(
            FlakyEmbedder(failures=3), max_attempts=3, first_wait_seconds=1, sleep=_no_sleep
        )

        with pytest.raises(RateLimitedError):
            await embedder.embed_batch(["a"])

    async def test_レート制限でない失敗は再試行しない(self) -> None:
        inner = FlakyEmbedder(failures=1, code=401)
        embedder = RetryingEmbedder(inner, max_attempts=3, first_wait_seconds=1, sleep=_no_sleep)

        with pytest.raises(RateLimitedError):
            await embedder.embed_batch(["a"])
        assert inner.texts == []

    def test_包んだ埋め込みのモデルをそのまま名乗る(self) -> None:
        assert RetryingEmbedder(RecordingEmbedder()).model == _NEW_MODEL
