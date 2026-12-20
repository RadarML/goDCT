import subprocess
import sys


def test_cpu_side_does_not_import_torch() -> None:
    code = (
        "import sys, godct\n"
        "godct.Tables, godct.Blocks, godct.Stream\n"
        "assert 'torch' not in sys.modules, 'godct imported torch'\n")
    subprocess.run([sys.executable, "-c", code], check=True)
