from kfp import dsl

@dsl.component(base_image="python:3.11-slim")
def preprocess_op(raw_data_path: str = "data/raw/url_features_extracted1.csv") -> str:
    return f"processed:{raw_data_path}"
