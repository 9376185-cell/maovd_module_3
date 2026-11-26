import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split


class OutlierClipperLogTransformer(BaseEstimator, TransformerMixin):
    """
    Опрацьовує викиди (вінзоризація за 1-м та 99-м перцентилями навчальної вибірки)
    та застосовує логарифмічне перетворення log1p до сильно асиметричних грошових ознак.
    """

    def __init__(self, use_log: bool = True, clip_outliers: bool = True):
        self.use_log = use_log
        self.clip_outliers = clip_outliers
        self.lower_bounds_ = None
        self.upper_bounds_ = None
        self.skewed_cols_idx_ = None

    def fit(self, X, y=None):
        X_arr = np.asarray(X, dtype=float)
        self.lower_bounds_ = np.percentile(X_arr, 1, axis=0)
        self.upper_bounds_ = np.percentile(X_arr, 99, axis=0)
        
        self.skewed_cols_idx_ = [i for i in range(X_arr.shape[1]) if np.max(X_arr[:, i]) > 1.5]
        return self

    def transform(self, X):
        X_arr = np.array(X, dtype=float, copy=True)
        if self.clip_outliers and self.lower_bounds_ is not None:
            X_arr = np.clip(X_arr, self.lower_bounds_, self.upper_bounds_)
        if self.use_log and self.skewed_cols_idx_:
            for idx in self.skewed_cols_idx_:
                X_arr[:, idx] = np.log1p(np.maximum(0.0, X_arr[:, idx]))
        return X_arr


def prepare_train_test_data(
    df: pd.DataFrame,
    feature_columns: list[str],
    scaler_type: str = "standard",
    use_log: bool = True,
    clip_outliers: bool = True,
    test_size: float = 0.2,
    random_state: int = 42,
):
    """
    Видаляє ідентифікатор CUST_ID та дублікати, ділить на train/test із фіксацією random_state
    та навчає Pipeline попередньої обробки ВИКЛЮЧНО на навчальній вибірці.
    """
    clean_df = df.drop_duplicates().copy()
    X_raw = clean_df[feature_columns].copy()

    X_train_raw, X_test_raw = train_test_split(
        X_raw, test_size=test_size, random_state=random_state
    )

    scaler = StandardScaler() if scaler_type == "standard" else RobustScaler()

    pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("outlier_log", OutlierClipperLogTransformer(use_log=use_log, clip_outliers=clip_outliers)),
            ("scaler", scaler),
        ]
    )

    X_train_scaled = pipeline.fit_transform(X_train_raw)
    X_test_scaled = pipeline.transform(X_test_raw)

    return {
        "pipeline": pipeline,
        "X_train_raw": X_train_raw.reset_index(drop=True),
        "X_test_raw": X_test_raw.reset_index(drop=True),
        "X_train_scaled": X_train_scaled,
        "X_test_scaled": X_test_scaled,
        "feature_columns": feature_columns,
        "clean_rows_count": int(len(clean_df)),
    }