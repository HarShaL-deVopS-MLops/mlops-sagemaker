import py_compile
import pathlib

FILES = ["src/preprocess.py", "src/train.py", "src/evaluate.py",
         "src/inference.py", "pipeline/pipeline.py", "pipeline/run_pipeline.py"]


def test_scripts_compile():
    for f in FILES:
        assert pathlib.Path(f).exists(), f
        py_compile.compile(f, doraise=True)
