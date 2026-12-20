"""教材索引（index.sqlite）の埋め込みだけを作り直す CLI

チャンクの本文はそのままに、回の名前と資料名をつけて埋め込み直す。元の教材ファイルは要らない。
元の索引は読むだけで、結果は別のファイルに書く。使い方（apps/demo-api から）:

    uv run python scripts/reembed_index.py --source data/index.sqlite --output data/index_titled.sqlite

LLM_PROVIDER と API キーは、サーバと同じく環境変数か .env から読む。無料枠のレート制限（429）に
当たると、待ち時間を倍にしながら再試行する。できた索引を data/index.sqlite に置き換えてから
サーバを起動し直すと、検索に使われる。
"""

import argparse
import asyncio
import sys
from pathlib import Path

# scripts/ から直接実行できるよう、apps/demo-api をパスに追加する
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import AgentSettings  # noqa: E402
from src.infrastructure.index_reembedder import RetryingEmbedder, reembed_index  # noqa: E402
from src.infrastructure.llm_provider import create_llm_provider  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="教材索引の埋め込みを、回の名前と資料名つきで作り直す"
    )
    parser.add_argument("--source", type=Path, required=True, help="元の index.sqlite（読むだけ）")
    parser.add_argument(
        "--output", type=Path, required=True, help="書き出す index.sqlite（まだないパス）"
    )
    args = parser.parse_args(argv)

    if args.output.exists():
        print(f"エラー: 出力先がすでにあります: {args.output}", file=sys.stderr)
        return 1

    try:
        embedder = create_llm_provider(AgentSettings()).create_embedder()
    except RuntimeError as e:
        print(f"エラー: {e}\nチャンクの埋め込みの生成に API キーが必要です。", file=sys.stderr)
        return 1

    count = asyncio.run(reembed_index(args.source, args.output, RetryingEmbedder(embedder)))
    print(
        f"埋め込みを作り直しました: {args.output}\n"
        f"  埋め込み: {embedder.model.name}（{embedder.model.dimensions} 次元）\n"
        f"  chunks:   {count}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
