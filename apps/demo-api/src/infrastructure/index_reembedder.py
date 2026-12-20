"""既存の教材索引を、チャンクの本文を変えずに埋め込み直す

元の教材ファイルがなくても、索引に残っている本文から埋め込みだけを作り直せる。埋め込みには
chunk_embedding_text で回の名前と資料名をつける。元の索引は読むだけで、結果は別のファイルに書く。
"""

import asyncio
import sqlite3
from collections.abc import Awaitable, Callable
from pathlib import Path

from src.infrastructure.chunk_context import chunk_embedding_text
from src.infrastructure.embeddings import Embedder
from src.infrastructure.index_db import EmbeddingModel, create_index_schema
from src.infrastructure.retrieval.sqlite_retriever import _embedding_to_blob

_EMBED_BATCH_SIZE = 100
_RATE_LIMITED = 429

_CHUNKS_WITH_TITLES = """
SELECT c.id, c.chunk_text, l.title, m.title
FROM chunks c
JOIN blocks b ON b.id = c.block_id
JOIN materials m ON m.id = b.material_id
JOIN lectures l ON l.course_slug = m.course_slug AND l.slug = m.lecture_slug
ORDER BY c.id
"""


def _is_rate_limited(error: Exception) -> bool:
    # Gemini（google-genai）の例外は code、OpenAI の例外は status_code に HTTP の状態を持つ
    return _RATE_LIMITED in (getattr(error, "code", None), getattr(error, "status_code", None))


class RetryingEmbedder:
    """レート制限（429）で失敗した埋め込みを、待ち時間を倍にしながら再試行する

    無料枠の 1 分あたりの上限に当たっても、索引の作り直しを最初からやり直さずに済むようにする。
    API キーの誤りなど、待っても直らない失敗は再試行しない。
    """

    def __init__(
        self,
        inner: Embedder,
        *,
        max_attempts: int = 6,
        first_wait_seconds: float = 30,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ):
        self._inner = inner
        self._max_attempts = max_attempts
        self._first_wait_seconds = first_wait_seconds
        self._sleep = sleep

    @property
    def model(self) -> EmbeddingModel:
        return self._inner.model

    async def embed(self, text: str) -> list[float]:
        return (await self.embed_batch([text]))[0]

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        wait = self._first_wait_seconds
        for attempt in range(1, self._max_attempts + 1):
            try:
                return await self._inner.embed_batch(texts)
            except Exception as error:
                if attempt == self._max_attempts or not _is_rate_limited(error):
                    raise
                await self._sleep(wait)
                wait *= 2
        raise AssertionError("unreachable")


async def reembed_index(source: Path, output: Path, embedder: Embedder) -> int:
    """source の索引を output に写し、全チャンクを embedder で埋め込み直す

    Returns:
        埋め込み直したチャンクの数

    Raises:
        FileExistsError: output がすでにある（使っている索引を誤って上書きしない）
    """
    if output.exists():
        raise FileExistsError(f"出力先がすでにあります: {output}")

    source_conn = sqlite3.connect(f"file:{source}?mode=ro", uri=True)
    conn = sqlite3.connect(output)
    try:
        source_conn.backup(conn)
        create_index_schema(conn, embedding_model=embedder.model)
        rows = conn.execute(_CHUNKS_WITH_TITLES).fetchall()
        for start in range(0, len(rows), _EMBED_BATCH_SIZE):
            batch = rows[start : start + _EMBED_BATCH_SIZE]
            embeddings = await embedder.embed_batch(
                [
                    chunk_embedding_text(
                        lecture_title=lecture_title, material_title=material_title, chunk_text=text
                    )
                    for _, text, lecture_title, material_title in batch
                ]
            )
            conn.executemany(
                "UPDATE chunks SET embedding = ? WHERE id = ?",
                [
                    (_embedding_to_blob(embedding), chunk_id)
                    for (chunk_id, _, _, _), embedding in zip(batch, embeddings, strict=True)
                ],
            )
        conn.commit()
        return len(rows)
    except BaseException:
        # 途中で止まった索引を残すと、埋め込みが新旧混ざったまま使われてしまう
        conn.close()
        output.unlink(missing_ok=True)
        raise
    finally:
        source_conn.close()
        conn.close()
