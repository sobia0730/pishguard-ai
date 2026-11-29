from kfp import dsl


@dsl.component(base_image="python:3.11-slim")
def train_op(
    processed_ref: str,
    max_depth: int = 12,
    n_estimators: int = 200,
    project_dir: str = "/app",
) -> str:
    import subprocess
    import sys

    subprocess.run(
        [sys.executable, "-m", "src.models.candidate"],
        cwd=project_dir,
        check=True,
    )
    return "models/candidates/candidate.joblib"