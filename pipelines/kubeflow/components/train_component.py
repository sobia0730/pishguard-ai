from kfp import dsl

@dsl.component(base_image="python:3.11-slim")
def train_op(processed_ref: str, max_depth: int = 12, n_estimators: int = 200) -> str:
    return f"model_artifact:{processed_ref}:depth={max_depth}:est={n_estimators}"
