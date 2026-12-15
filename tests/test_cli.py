from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from fraudlens.cli import main


@pytest.fixture(scope="module")
def workspace(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path | str]:
    root = tmp_path_factory.mktemp("cli")
    data = root / "transactions.csv"
    model = root / "model.txt"
    report = root / "report.html"
    assert main(["generate", "--out", str(data), "--accounts", "500", "--days", "60", "--seed", "3", "--json"]) == 0
    assert main(["train", "--data", str(data), "--model", str(model), "--seed", "3", "--json"]) == 0
    frame = pd.read_csv(data)
    txn_id = str(frame.loc[frame["is_fraud"] == 1, "txn_id"].iloc[0])
    return {"root": root, "data": data, "model": model, "report": report, "txn_id": txn_id}


def test_generate_reports_dataset(workspace: dict[str, Path | str], capsys: pytest.CaptureFixture[str]) -> None:
    capsys.readouterr()
    code = main(
        [
            "generate",
            "--out",
            str(Path(str(workspace["root"])) / "second.csv"),
            "--accounts",
            "300",
            "--days",
            "45",
            "--seed",
            "2",
            "--json",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["rows"] > 0
    assert 0 < payload["fraud_rate"] < 0.1
    assert Path(payload["path"]).exists()


def test_train_and_score_json(workspace: dict[str, Path | str], capsys: pytest.CaptureFixture[str]) -> None:
    capsys.readouterr()
    assert main(["score", "--data", str(workspace["data"]), "--model", str(workspace["model"]), "--limit", "3", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["rows_scored"] > 0
    assert 0 < payload["threshold"] < 1
    assert len(payload["transactions"]) == 3
    assert all(0 <= row["score"] <= 1 for row in payload["transactions"])
    assert payload["transactions"][0]["score"] >= payload["transactions"][1]["score"]


def test_score_with_reasons(workspace: dict[str, Path | str], capsys: pytest.CaptureFixture[str]) -> None:
    capsys.readouterr()
    assert main(
        [
            "score",
            "--data",
            str(workspace["data"]),
            "--model",
            str(workspace["model"]),
            "--limit",
            "2",
            "--explain",
            "--reasons",
            "2",
            "--json",
        ]
    ) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["explained"] is True
    assert all(len(row["reasons"]) == 2 for row in payload["transactions"])
    assert all("effect" in reason for row in payload["transactions"] for reason in row["reasons"])


def test_evaluate_json(workspace: dict[str, Path | str], capsys: pytest.CaptureFixture[str]) -> None:
    capsys.readouterr()
    assert main(["evaluate", "--data", str(workspace["data"]), "--model", str(workspace["model"]), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["test"]["average_precision"] >= 0
    assert "at_0_5" in payload
    assert payload["split"]["counts"]["test"]["rows"] > 0


def test_explain_json(workspace: dict[str, Path | str], capsys: pytest.CaptureFixture[str]) -> None:
    capsys.readouterr()
    assert main(
        [
            "explain",
            "--data",
            str(workspace["data"]),
            "--model",
            str(workspace["model"]),
            "--txn-id",
            str(workspace["txn_id"]),
            "--top",
            "4",
            "--json",
        ]
    ) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["txn_id"] == workspace["txn_id"]
    assert len(payload["top"]) == 4
    assert 0 <= payload["probability"] <= 1


def test_report_writes_html(workspace: dict[str, Path | str], capsys: pytest.CaptureFixture[str]) -> None:
    capsys.readouterr()
    assert main(
        [
            "report",
            "--data",
            str(workspace["data"]),
            "--model",
            str(workspace["model"]),
            "--out",
            str(workspace["report"]),
            "--limit",
            "2",
            "--json",
        ]
    ) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["alerts_explained"] == 2
    html = Path(str(workspace["report"])).read_text(encoding="utf-8")
    assert "<!doctype html>" in html
    assert "Global importance" in html
    assert "Top reasons" in html


def test_missing_file_returns_usage_error(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["evaluate", "--data", "does-not-exist.csv", "--model", "absent.txt"])
    assert code == 2
    assert "error:" in capsys.readouterr().err


def test_unknown_transaction_returns_error(
    workspace: dict[str, Path | str], capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(
        [
            "explain",
            "--data",
            str(workspace["data"]),
            "--model",
            str(workspace["model"]),
            "--txn-id",
            "T99999999",
        ]
    )
    assert code == 2
    assert "transaction not found" in capsys.readouterr().err


def test_bad_limit_is_rejected(workspace: dict[str, Path | str], capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["score", "--data", str(workspace["data"]), "--model", str(workspace["model"]), "--limit", "0"])
    assert code == 2
    assert "--limit" in capsys.readouterr().err
