from kfp import dsl


@dsl.component(base_image="python:3.11-slim")
def preprocess_op(
    raw_data_path: str = "data/raw/url_features_extracted1.csv",
    project_dir: str = "/app",
) -> str:
    import subprocess
    import sys

    steps = [
        [sys.executable, "-m", "src.data.validation"],
        [sys.executable, "-m", "src.features.preprocessing"],
        [sys.executable, "-m", "feature_store.materialize", "--prepare-only"],
    ]
    for cmd in steps:
        subprocess.run(cmd, cwd=project_dir, check=True)
    return "data/processed"