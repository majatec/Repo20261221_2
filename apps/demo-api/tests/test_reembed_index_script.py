"""索引の埋め込み直し CLI（scripts/reembed_index.py）のテスト"""

from pathlib import Path

import pytest

from scripts.reembed_index import main


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """開発者の .env や環境変数のキーを読まないようにする"""
    monkeypatch.chdir(tmp_path)
    for name in ("LLM_PROVIDER", "OPENAI_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(name, raising=False)


class TestReembedIndexScript:
    def test_GeminiでGEMINI_API_KEYが未設定なら設定方法を示して失敗する(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
    ) -> None:
        monkeypatch.setenv("LLM_PROVIDER", "gemini")
        source = tmp_path / "index.sqlite"
        source.touch()
        output = tmp_path / "out.sqlite"

        exit_code = main(["--source", str(source), "--output", str(output)])

        assert exit_code == 1
        assert "GEMINI_API_KEY" in capsys.readouterr().err
        assert not output.exists()

    def test_出力先がすでにあれば上書きせずに理由を示して失敗する(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
    ) -> None:
        monkeypatch.setenv("LLM_PROVIDER", "gemini")
        monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
        source = tmp_path / "index.sqlite"
        source.touch()
        output = tmp_path / "out.sqlite"
        output.write_bytes(b"keep")

        exit_code = main(["--source", str(source), "--output", str(output)])

        assert exit_code == 1
        assert "出力先がすでにあります" in capsys.readouterr().err
        assert output.read_bytes() == b"keep"
