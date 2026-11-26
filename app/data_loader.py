import os
import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "BALANCE",
    "PURCHASES",
    "ONEOFF_PURCHASES",
    "INSTALLMENTS_PURCHASES",
    "CASH_ADVANCE",
    "PURCHASES_FREQUENCY",
    "CASH_ADVANCE_FREQUENCY",
    "PURCHASES_TRX",
    "CREDIT_LIMIT",
    "PAYMENTS",
    "MINIMUM_PAYMENTS",
    "PRC_FULL_PAYMENT",
]


def ensure_credit_card_dataset(csv_path: str = "data/CC_GENERAL.csv") -> str:
    """Перевіряє наявність CSV-файлу; за відсутності формує реалістичний набір структури Kaggle CC_GENERAL.csv."""
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    if os.path.exists(csv_path):
        return csv_path

    rng = np.random.default_rng(42)
    segments = [
        (450, 180, 120, 80, 40, 60, 0.12, 0.04, 3, 1800, 220, 110, 0.08),
        (420, 950, 2400, 1400, 1000, 120, 0.85, 0.05, 34, 5200, 2600, 420, 0.35),
        (350, 4600, 350, 220, 130, 2900, 0.22, 0.58, 6, 6800, 1450, 1650, 0.03),
        (280, 2100, 6200, 4100, 2100, 250, 0.92, 0.06, 58, 12500, 6800, 610, 0.82),
    ]

    rows = []
    idx = 10001
    for count, bal, pur, oneoff, inst, cash, pfreq, cfreq, ptrx, clim, pay, minpay, prc in segments:
        for _ in range(count):
            b = max(0.0, rng.normal(bal, bal * 0.35))
            p = max(0.0, rng.normal(pur, pur * 0.35))
            oo = max(0.0, min(p, rng.normal(oneoff, max(50.0, oneoff * 0.35))))
            ins = max(0.0, p - oo)
            ca = max(0.0, rng.normal(cash, max(40.0, cash * 0.35)))
            pf = float(np.clip(rng.normal(pfreq, 0.12), 0.0, 1.0))
            cf = float(np.clip(rng.normal(cfreq, 0.10), 0.0, 1.0))
            pt = int(max(0, round(rng.normal(ptrx, max(2.0, ptrx * 0.3)))))
            cl = max(500.0, rng.normal(clim, clim * 0.25))
            py = max(0.0, rng.normal(pay, pay * 0.35))
            mp = max(15.0, rng.normal(minpay, minpay * 0.35))
            fp = float(np.clip(rng.normal(prc, 0.12), 0.0, 1.0))
            rows.append([f"C{idx}", b, p, oo, ins, ca, pf, cf, pt, cl, py, mp, fp])
            idx += 1

    cols = ["CUST_ID"] + FEATURE_COLUMNS
    df = pd.DataFrame(rows, columns=cols)
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)

    miss_idx = rng.choice(df.index, size=18, replace=False)
    df.loc[miss_idx[:12], "MINIMUM_PAYMENTS"] = np.nan
    df.loc[miss_idx[12:], "CREDIT_LIMIT"] = np.nan
    df = pd.concat([df, df.iloc[:5]], ignore_index=True)

    df.to_csv(csv_path, index=False)
    return csv_path


def load_and_inspect_dataset(csv_path: str = "data/CC_GENERAL.csv") -> dict:
    """Читає CSV-файл, перевіряє структуру, типи атрибутів, пропущені значення та дублікати."""
    ensure_credit_card_dataset(csv_path)
    df = pd.read_csv(csv_path)

    missing_per_col = df.isnull().sum().to_dict()
    total_missing = int(df.isnull().sum().sum())
    duplicates_count = int(df.duplicated().sum())
    dtypes_info = {col: str(dtype) for col, dtype in df.dtypes.items()}

    numeric_cols = [c for c in FEATURE_COLUMNS if c in df.columns]
    stats_df = df[numeric_cols].describe().T[["count", "mean", "std", "min", "50%", "max"]].round(2)

    return {
        "df": df,
        "feature_columns": numeric_cols,
        "rows_total": int(len(df)),
        "cols_total": int(df.shape[1]),
        "missing_per_col": missing_per_col,
        "total_missing": total_missing,
        "duplicates_count": duplicates_count,
        "dtypes": dtypes_info,
        "stats_table": stats_df.to_dict(orient="index"),
        "preview_rows": df.head(8).round(2).fillna("NaN").to_dict(orient="records"),
    }