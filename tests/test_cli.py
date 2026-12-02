import os

from run_workflow import load_dotenv, main


def test_load_dotenv_parses_and_does_not_override(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("# comment\nFAKE_KEY_A='dummy-a'\nFAKE_KEY_B=dummy-b\nnot a pair\n", encoding="utf-8")
    monkeypatch.delenv("FAKE_KEY_A", raising=False)
    monkeypatch.setenv("FAKE_KEY_B", "from-real-env")

    load_dotenv(env)

    assert os.environ["FAKE_KEY_A"] == "dummy-a"          # quotes stripped
    assert os.environ["FAKE_KEY_B"] == "from-real-env"    # real env var wins
    monkeypatch.delenv("FAKE_KEY_A")


def test_load_dotenv_missing_file_is_noop(tmp_path):
    load_dotenv(tmp_path / "nope.env")


def test_cli_mock_run_writes_manifest(tmp_path, monkeypatch):
    monkeypatch.chdir(os.path.dirname(os.path.dirname(__file__)))
    rc = main(["samples/sample_tile.jpg", "--backend", "mock", "--output-dir", str(tmp_path), "--no-preview"])
    assert rc == 0
    assert (tmp_path / "sample_tile.detections.json").is_file()
