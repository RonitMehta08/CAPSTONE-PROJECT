"""Shared file locations and Markdown output for the experiments."""

from pathlib import Path

from tabulate import tabulate

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
DATA = ROOT / "data/processed"
MODELS = ROOT / "models"
DOCS = ROOT / "docs"
SEED = 42


def prepare_outputs():
    """Support a clean rebuild after removing generated files and directories."""
    for path in (DATA, MODELS, DOCS):
        path.mkdir(parents=True, exist_ok=True)


def table(frame, digits=4):
    return tabulate(
        frame.itertuples(index=False, name=None),
        headers=list(frame.columns),
        tablefmt="github",
        floatfmt=f".{digits}f",
    )


def report(path, body):
    text = body.strip() + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")
    print(text)
