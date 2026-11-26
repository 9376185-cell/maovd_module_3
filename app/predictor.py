from datetime import datetime
import numpy as np
import pandas as pd
import joblib
from app.serialization import load_saved_metadata


def predict_customer_segment(model_key: str, user_inputs: dict, save_dir: str = "saved_models") -> dict:
    """
    Завантажує збережений Pipeline та обрану модель без повторного навчання,
    перетворює введені користувачем параметри у простір ознак та визначає сегмент клієнта.
    """
    metadata = load_saved_metadata(save_dir)
    if metadata is None:
        raise RuntimeError("Моделі ще не навчені. Спочатку запустіть навчання моделей.")

    feature_cols = metadata["feature_columns"]
    pipeline = joblib.load(f"{save_dir}/preprocessing_pipeline.joblib")
    model_file = metadata["model_files"][model_key]["model_file"]
    wrapper = joblib.load(model_file)

    input_df = pd.DataFrame([{col: float(user_inputs[col]) for col in feature_cols}])
    X_scaled = pipeline.transform(input_df)

    cluster_id = int(wrapper.predict(X_scaled)[0])

    dist_info = None
    if hasattr(wrapper, "centroid_assigner") and hasattr(wrapper.centroid_assigner, "centroids_"):
        centroids = wrapper.centroid_assigner.centroids_
        classes = wrapper.centroid_assigner.classes_
        dists = np.linalg.norm(centroids - X_scaled[0], axis=1)
        min_idx = int(np.argmin(dists))
        dist_info = round(float(dists[min_idx]), 4)
        if cluster_id < 0:
            cluster_id = int(classes[min_idx])

    model_profiles = metadata["profiles_by_model"].get(model_key, {})
    profile = model_profiles.get(
        str(cluster_id),
        {
            "title": f"Сегмент № {cluster_id}",
            "description": "Група клієнтів зі схожим профілем використання кредитної картки.",
        },
    )

    return {
        "model_name": wrapper.name,
        "model_category": wrapper.category,
        "cluster_id": cluster_id,
        "cluster_title": profile["title"],
        "cluster_description": profile["description"],
        "distance_to_centroid": dist_info,
        "inputs": user_inputs,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }