import json

from runbook_qa.cli import main


def test_demo_and_batch_score_work_without_network_or_api_key(tmp_path, capsys):
    workspace = tmp_path / "demo"
    assert main(["demo", "--workspace", str(workspace), "--customers", "100"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["customers"] == 100
    assert report["synthetic"] is True
    assert (workspace / "models" / "current.json").is_file()
    assert (workspace / "retrieval-evaluation.json").is_file()
    output = workspace / "scores.csv"
    assert main(["score", "--workspace", str(workspace), "--output", str(output)]) == 0
    assert len(output.read_text().splitlines()) == 101
    assert "probability" in output.read_text().splitlines()[0]


def test_cli_errors_are_short_and_do_not_print_a_traceback(tmp_path, capsys):
    assert main(["train", "--workspace", str(tmp_path / "empty")]) == 2
    message = capsys.readouterr().err
    assert "40 labeled" in message
    assert "Traceback" not in message


def test_import_requires_a_file_or_explicit_download(tmp_path, capsys):
    assert main(["import-uci", "--workspace", str(tmp_path)]) == 2
    assert "--file" in capsys.readouterr().err
