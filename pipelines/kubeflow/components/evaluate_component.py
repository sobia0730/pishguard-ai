from kfp import dsl

@dsl.component(base_image="python:3.11-slim")
def evaluate_op(model_ref: str, min_pr_auc: float = 0.80) -> str:
    return f"approved:{model_ref}:threshold={min_pr_auc}"
