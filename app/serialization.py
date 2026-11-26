import os
import json
from datetime import datetime
import joblib
import torch

def save_experiment_artifacts(
    models_dict: dict,
    pipeline,
    profiles_by_model: dict,
    metrics_table: list[dict],
    feature_columns: list[str],
    dataset_info: dict,
    save_dir: str = "saved_models",
):
    """Зберігає кожну модель в окремому файлі, об'єкт попередньої обробки та метадані експерименту."""
    os.makedirs(save_dir, exist_ok=True)

    pipeline_path = os.path.join(save_dir, "preprocessing_pipeline.joblib")
    joblib.dump(pipeline, pipeline_path)

    model_files = {}
    for key, wrapper in models_dict.items():
        if key in ("ae_kmeans", "dec"):
            
            pt_path = os.path.join(save_dir, f"{key}_weights.pt")
            torch.save(wrapper.ae.state_dict(), pt_path)
            wrapper_path = os.path.join(save_dir, f"{key}_model.joblib")
            joblib.dump(wrapper, wrapper_path)
            model_files[key] = {"model_file": wrapper_path, "weights_file": pt_path}
        else:
            wrapper_path = os.path.join(save_dir, f"{key}_model.joblib")
            joblib.dump(wrapper, wrapper_path)
            model_files[key] = {"model_file": wrapper_path}

    metadata = {
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "dataset_version": f"CC_GENERAL.csv (rows={dataset_info['rows_total']}, clean={dataset_info['clean_rows_count']})",
        "feature_columns": feature_columns,
        "model_files": model_files,
        "metrics_table": metrics_table,
        "profiles_by_model": {
            m_key: {str(cid): prof for cid, prof in profs.items()}
            for m_key, profs in profiles_by_model.items()
        },
    }

    meta_path = os.path.join(save_dir, "metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    return metadata


def load_saved_metadata(save_dir: str = "saved_models") -> dict | None:
    meta_path = os.path.join(save_dir, "metadata.json")
    if not os.path.exists(meta_path):
        return None
    with open(meta_path, "r", encoding="utf-8") as f:
        return json.load(f)