"""``lab register``, ``lab run`` and ``lab read`` on a module that exposes a stage."""

from __future__ import annotations

import pytest

from ml_lab import cli
from ml_lab.ledger import Ledger
from tests import factored

MODULE = "tests.screening"


@pytest.fixture(autouse=True)
def actor(monkeypatch):
    monkeypatch.setenv("ML_LAB_ACTOR", "tester")


def test_a_stage_is_registered_run_read_and_followed_onto_later_windows(
    tmp_path, capsys
):
    root = tmp_path / "ml-lab"
    ledger = Ledger(root)
    factored.ingest(ledger, factored.head(720))
    lab = ["--root", str(root)]

    assert cli.main([*lab, "read", MODULE]) == 1
    assert "is not registered" in capsys.readouterr().err
    assert cli.main([*lab, "register", MODULE]) == 0
    out = capsys.readouterr().out
    assert "stage " in out and "5 treatments over 2 factors" in out
    assert "| nothing true |" in out
    assert "10 pipelines: 5 new treatments of 5, 0 anchors to fit again." in out

    assert cli.main([*lab, "read", MODULE]) == 1
    assert "have no score" in capsys.readouterr().err
    assert cli.main([*lab, "run", MODULE]) == 0
    assert "fits 70" in capsys.readouterr().out

    page = tmp_path / "screen.html"
    notes = tmp_path / "screen.md"
    read = [*lab, "read", MODULE, "--report", str(page), "--report", str(notes)]
    assert cli.main(read) == 0
    out = capsys.readouterr().out
    assert "read cli screen: nominated on all days" in out
    assert "# cli screen: nominated on all days" in out
    assert page.read_text().startswith("<!DOCTYPE html>")
    assert notes.read_text().startswith("# cli screen: nominated on all days")

    factored.ingest(ledger, factored.head(900))
    assert cli.main([*lab, "read", MODULE]) == 0
    out = capsys.readouterr().out
    assert "cli screen was read already; printing the recorded read" in out
    assert "fits 12" in out
    assert "3 windows came after the read." in out
    assert len(ledger.sql("SELECT * FROM event_read WHERE kind = 'stage'")) == 1


def test_a_module_without_a_stage_is_refused(tmp_path, capsys):
    root = tmp_path / "ml-lab"
    factored.ingest(Ledger(root))

    assert cli.main(["--root", str(root), "register", "tests.factored"]) == 1
    assert "declares no stage" in capsys.readouterr().err
