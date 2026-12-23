"""Package extensions keep the default sensitivity scorer's arguments intact and reach `python -m qda_quant.cli`."""

import subprocess
import sys

from qda_kl import extensions, score
from qda_quant.gguf import read


def test_default_sensitivity_scorer_forwards_the_read(monkeypatch):
    monkeypatch.setattr(read, "DEFAULT_SCORER", None)
    result = object()
    calls = []

    def fake(*args, **kwargs):
        calls.append((args, kwargs))
        return result

    monkeypatch.setattr(score, "score", fake)
    extensions.register()
    scorer = read._default_scorer()
    assert scorer("checkpoint", "reference", subset="held", tp=4, check=True) is result
    assert calls == [(("checkpoint", "reference"), {"subset": "held", "tp": 4, "check": True})]


def test_python_m_qda_quant_cli_resolves_a_plugin_command():
    """`python -m qda_quant.cli` reaches a command a `qda.plugins` hook adds, as the `qda` script does."""
    r = subprocess.run(
        [sys.executable, "-m", "qda_quant.cli", "traces", "--help"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 0, r.stderr
    assert "usage: qda traces" in r.stdout
