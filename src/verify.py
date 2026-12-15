"""Run the committed integration suite and save the unedited unittest transcript."""

import io
import unittest

from src.common import DOCS, ROOT, report


def main():
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
    output = io.StringIO()
    result = unittest.TextTestRunner(stream=output, verbosity=2).run(suite)
    report(
        DOCS / "test_run.md",
        f"""# Integration test run

Run from the project root with `python -m src.verify`.
The suite uses the fitted models, generated orders and real MiniLM encoder.
The API evidence check reads the nine HTTP exchanges from the separate localhost run.

~~~text
{output.getvalue().rstrip()}
~~~
""",
    )
    if not result.wasSuccessful() or not result.testsRun:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
