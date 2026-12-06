"""Keep backtest transports and budget in the shared harness."""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "metaculus_bot" / "backtest"
TRANSPORTS = {"metaculus_bot.backtest.batch_call", "metaculus_bot.backtest.model_call"}


def source_files() -> list[Path]:
    return [*ROOT.glob("*.py"), *(ROOT / "scripts").rglob("*.py"), *(ROOT / "metaculus_bot").rglob("*.py")]


def test_backtest_transports_imported_only_inside_backtest_package() -> None:
    for path in source_files():
        if path.is_relative_to(PACKAGE):
            continue
        for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
            if isinstance(node, ast.Import):
                assert not any(alias.name in TRANSPORTS for alias in node.names), path
            if isinstance(node, ast.ImportFrom):
                names = {f"{node.module}.{alias.name}" for alias in node.names}
                assert node.module not in TRANSPORTS, path
                assert not names & TRANSPORTS, path


def test_no_batch_endpoint_outside_backtest_package() -> None:
    for path in source_files():
        if path == PACKAGE / "batch_call.py":
            continue
        for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                assert "/api/v1/batches" not in node.value, path


def test_probe_scripts_do_not_define_a_spend_meter() -> None:
    for path in source_files():
        if path == PACKAGE / "spend.py":
            continue
        for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
            if isinstance(node, ast.ClassDef):
                assert node.name not in {"SpendMeter", "InvocationBudget"}, path
