import sys


def test_runtime_meets_minimum_python_version() -> None:
    assert sys.version_info >= (3, 15), "Codalado requires Python 3.15 or newer."
