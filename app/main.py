import html
from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from app.data_loader import load_and_inspect_dataset, FEATURE_COLUMNS
from app.preprocessing import prepare_train_test_data
from app.models_ml import build_all_six_models
from app.evaluation import evaluate_clustering_metrics, analyze_k_range_elbow_silhouette, build_cluster_profiles
from app.visualization import generate_all_visualizations
from app.serialization import save_experiment_artifacts, load_saved_metadata
from app.predictor import predict_customer_segment

app = FastAPI(title="МАОВД — Варіант 3: Сегментація власників банківських карток")
app.mount("/static", StaticFiles(directory="static"), name="static")

STATE = {
    "scaler_type": "standard",
    "use_log": True,
    "clip_outliers": True,
    "n_clusters": 4,
    "dbscan_eps": 2.1,
    "latent_dim": 4,
    "epochs": 30,
    "metrics_table": [],
    "plots": {},
    "k_range": [],
    "profiles_by_model": {},
}


def run_full_experiment():
    data_info = load_and_inspect_dataset("data/CC_GENERAL.csv")
    prep = prepare_train_test_data(
        df=data_info["df"],
        feature_columns=data_info["feature_columns"],
        scaler_type=STATE["scaler_type"],
        use_log=STATE["use_log"],
        clip_outliers=STATE["clip_outliers"],
        test_size=0.2,
        random_state=42,
    )

    X_train = prep["X_train_scaled"]
    X_test = prep["X_test_scaled"]

    models = build_all_six_models(
        n_clusters=STATE["n_clusters"],
        dbscan_eps=STATE["dbscan_eps"],
        latent_dim=STATE["latent_dim"],
        epochs=STATE["epochs"],
        random_state=42,
    )

    metrics_table = []
    models_predictions = {}
    profiles_by_model = {}

    for key, wrapper in models.items():
        train_labels = wrapper.fit(X_train)
        test_labels = wrapper.predict(X_test)

        train_metrics = evaluate_clustering_metrics(X_train, train_labels)
        test_metrics = evaluate_clustering_metrics(X_test, test_labels)
        profiles = build_cluster_profiles(prep["X_train_raw"], train_labels)

        profiles_by_model[key] = profiles
        models_predictions[key] = {
            "name": wrapper.name,
            "category": wrapper.category,
            "test_labels": test_labels,
        }
        metrics_table.append(
            {
                "key": key,
                "name": wrapper.name,
                "category": wrapper.category,
                "description": wrapper.description,
                "params": wrapper.params,
                "train_metrics": train_metrics,
                "test_metrics": test_metrics,
            }
        )

    k_range_results = analyze_k_range_elbow_silhouette(X_train, k_min=2, k_max=8, random_state=42)
    plots = generate_all_visualizations(
        X_test_scaled=X_test,
        models_predictions=models_predictions,
        metrics_table=metrics_table,
        best_profiles=profiles_by_model["kmeans"],
        k_range_results=k_range_results,
    )

    data_info["clean_rows_count"] = prep["clean_rows_count"]
    save_experiment_artifacts(
        models_dict=models,
        pipeline=prep["pipeline"],
        profiles_by_model=profiles_by_model,
        metrics_table=metrics_table,
        feature_columns=data_info["feature_columns"],
        dataset_info=data_info,
    )

    STATE["metrics_table"] = metrics_table
    STATE["plots"] = plots
    STATE["k_range"] = k_range_results
    STATE["profiles_by_model"] = profiles_by_model


@app.on_event("startup")
def startup_event():
    run_full_experiment()


def render_page(title: str, active_nav: str, body_html: str) -> HTMLResponse:
    nav_items = [
        ("/", "Головна"),
        ("/data", "Дані"),
        ("/preprocessing", "Підготовка даних"),
        ("/train", "Навчання моделей"),
        ("/results", "Результати"),
        ("/visualization", "Візуалізація"),
        ("/predict", "Прогнозування"),
        ("/models", "Моделі"),
    ]
    nav_links = "".join(
        f'<a href="{url}" class="{"active" if active_nav == url else ""}">{label}</a>'
        for url, label in nav_items
    )

    page = f"""<!DOCTYPE html>
<html lang="uk">
<head>
  <meta charset="UTF-8">
  <title>{html.escape(title)} — FastAPI ML</title>
  <style>
    body {{ font-family: 'Segoe UI', Arial, sans-serif; margin: 0; background: #f3f4f6; color: #1f2937; }}
    header {{ background: #1e3a8a; color: white; padding: 14px 28px; }}
    header h1 {{ margin: 0; font-size: 19px; }}
    nav {{ background: #1d4ed8; padding: 0 24px; display: flex; flex-wrap: wrap; gap: 4px; }}
    nav a {{ color: #dbeafe; text-decoration: none; padding: 10px 14px; font-size: 14px; font-weight: 500; }}
    nav a:hover, nav a.active {{ background: #1e40af; color: #ffffff; border-bottom: 3px solid #93c5fd; }}
    .container {{ max-width: 1200px; margin: 22px auto; padding: 0 20px; }}
    .card {{ background: white; border-radius: 8px; padding: 20px 24px; margin-bottom: 18px; box-shadow: 0 1px 3px rgba(0,0,0,0.08); }}
    h2 {{ margin-top: 0; color: #1e3a8a; font-size: 18px; }}
    table {{ width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 13.5px; }}
    th, td {{ border: 1px solid #e5e7eb; padding: 8px 10px; text-align: left; }}
    th {{ background: #f8fafc; font-weight: 600; color: #374151; }}
    .badge {{ display: inline-block; padding: 2px 8px; border-radius: 12px; font-size: 12px; font-weight: 600; background: #dbeafe; color: #1e40af; }}
    .grid-2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 14px; }}
    label {{ display: block; font-size: 13px; font-weight: 600; margin-bottom: 4px; color: #374151; }}
    input, select {{ width: 100%; padding: 7px 9px; border: 1px solid #d1d5db; border-radius: 6px; box-sizing: border-box; font-size: 14px; }}
    button {{ background: #2563eb; color: white; border: none; padding: 10px 18px; border-radius: 6px; font-size: 14px; font-weight: 600; cursor: pointer; margin-top: 12px; }}
    button:hover {{ background: #1d4ed8; }}
    .alert {{ background: #ecfdf5; border-left: 4px solid #10b981; padding: 14px; border-radius: 6px; margin-top: 14px; }}
    img {{ max-width: 100%; border: 1px solid #e5e7eb; border-radius: 6px; margin-top: 8px; }}
  </style>
</head>
<body>
  <header><h1>МАОВД (Big Data) — Варіант 3: Сегментація власників банківських карток (FastAPI)</h1></header>
  <nav>{nav_links}</nav>
  <div class="container">{body_html}</div>
</body>
</html>"""
    return HTMLResponse(content=page)


@app.get("/", response_class=HTMLResponse)
def page_home():
    body = """
    <div class="card">
      <h2>Опис інформаційно-аналітичної системи (Варіант 3)</h2>
      <p>Вебзастосунок розроблено на фреймворку <b>FastAPI</b> для кластерного аналізу та сегментації власників кредитних карток банку за показниками їхньої фінансової активності (датасет <i>Credit Card Dataset for Clustering — CC_GENERAL.csv</i>).</p>
      <ul>
        <li><b>Традиційні алгоритми:</b> K-Means (центроїдна кластеризація), DBSCAN (щільнісна кластеризація з виявленням аномалій).</li>
        <li><b>Ансамблеві алгоритми:</b> Consensus Clustering (матриця спільної належності на основі K-Means, DBSCAN і GMM), Bootstrap Aggregated Clustering (голосування за попарну належність на bootstrap-підвибірках).</li>
        <li><b>Нейромережеві алгоритми (PyTorch):</b> Автоенкодер із K-Means у латентному просторі, Deep Embedded Clustering (DEC із KL-дивергенцією).</li>
      </ul>
    </div>
    """
    return render_page("Головна", "/", body)


@app.get("/data", response_class=HTMLResponse)
def page_data():
    info = load_and_inspect_dataset("data/CC_GENERAL.csv")
    stats_rows = "".join(
        f"<tr><td><b>{col}</b></td><td>{st['count']}</td><td>{st['mean']}</td><td>{st['std']}</td><td>{st['min']}</td><td>{st['50%']}</td><td>{st['max']}</td><td>{info['missing_per_col'].get(col, 0)}</td></tr>"
        for col, st in info["stats_table"].items()
    )
    body = f"""
    <div class="card">
      <h2>Огляд та аудит якості датасету (CC_GENERAL.csv)</h2>
      <p><b>Усього записів:</b> {info['rows_total']} | <b>Атрибутів:</b> {info['cols_total']} | <b>Пропущених значень:</b> {info['total_missing']} | <b>Дублікатів рядків:</b> {info['duplicates_count']}</p>
      <p>Ідентифікатор клієнта <code>CUST_ID</code> виключається з простору ознак перед навчанням.</p>
      <table>
        <thead><tr><th>Ознака</th><th>Count</th><th>Mean</th><th>Std</th><th>Min</th><th>Median (50%)</th><th>Max</th><th>Пропуски</th></tr></thead>
        <tbody>{stats_rows}</tbody>
      </table>
    </div>
    """
    return render_page("Дані", "/data", body)


@app.get("/preprocessing", response_class=HTMLResponse)
def page_preprocessing(saved: str = ""):
    msg = '<div class="alert">Параметри попереднього опрацювання збережено та застосовано до моделей.</div>' if saved else ""
    body = f"""
    <div class="card">
      <h2>Налаштування конвеєра попереднього опрацювання даних (Pipeline)</h2>
      <p>Усі перетворення навчаються <b>виключно на навчальній вибірці (80%)</b> і застосовуються до тестової вибірки (20%) з фіксацією <code>random_state=42</code>.</p>
      {msg}
      <form method="post" action="/preprocessing">
        <div class="grid-2">
          <div>
            <label>Метод масштабування числових ознак</label>
            <select name="scaler_type">
              <option value="standard" {"selected" if STATE['scaler_type'] == 'standard' else ''}>StandardScaler (Z-score стандартизація)</option>
              <option value="robust" {"selected" if STATE['scaler_type'] == 'robust' else ''}>RobustScaler (медіана та IQR, стійкий до викидів)</option>
            </select>
          </div>
          <div>
            <label>Логарифмічне перетворення log1p (для асиметричних грошових ознак)</label>
            <select name="use_log">
              <option value="1" {"selected" if STATE['use_log'] else ''}>Увімкнено (рекомендовано)</option>
              <option value="0" {"selected" if not STATE['use_log'] else ''}>Вимкнено</option>
            </select>
          </div>
          <div>
            <label>Вінзоризація викидів (1% – 99% перцентилі)</label>
            <select name="clip_outliers">
              <option value="1" {"selected" if STATE['clip_outliers'] else ''}>Увімкнено</option>
              <option value="0" {"selected" if not STATE['clip_outliers'] else ''}>Вимкнено</option>
            </select>
          </div>
        </div>
        <button type="submit">Зберегти налаштування та перенавчити Pipeline</button>
      </form>
    </div>
    """
    return render_page("Підготовка даних", "/preprocessing", body)


@app.post("/preprocessing", response_class=HTMLResponse)
def post_preprocessing(scaler_type: str = Form(...), use_log: str = Form(...), clip_outliers: str = Form(...)):
    STATE["scaler_type"] = scaler_type
    STATE["use_log"] = use_log == "1"
    STATE["clip_outliers"] = clip_outliers == "1"
    run_full_experiment()
    return page_preprocessing(saved="1")


@app.get("/train", response_class=HTMLResponse)
def page_train(trained: str = ""):
    msg = '<div class="alert">Усі 6 моделей успішно навчено, протестовано та серіалізовано у папку <code>saved_models/</code>!</div>' if trained else ""
    body = f"""
    <div class="card">
      <h2>Налаштування гіперпараметрів та запуск навчання 6 моделей</h2>
      {msg}
      <form method="post" action="/train">
        <div class="grid-2">
          <div>
            <label>Цільова кількість кластерів (K-Means, Consensus, Bootstrap, AE, DEC)</label>
            <input type="number" name="n_clusters" min="2" max="8" value="{STATE['n_clusters']}" required>
          </div>
          <div>
            <label>Радіус околу DBSCAN (eps)</label>
            <input type="number" step="0.1" name="dbscan_eps" min="0.5" max="5.0" value="{STATE['dbscan_eps']}" required>
          </div>
          <div>
            <label>Розмірність латентного простору нейромереж (Autoencoder / DEC)</label>
            <input type="number" name="latent_dim" min="2" max="8" value="{STATE['latent_dim']}" required>
          </div>
          <div>
            <label>Кількість епох навчання нейромереж (PyTorch)</label>
            <input type="number" name="epochs" min="10" max="100" value="{STATE['epochs']}" required>
          </div>
        </div>
        <button type="submit">Запустити навчання та оцінювання 6 моделей</button>
      </form>
    </div>
    """
    return render_page("Навчання моделей", "/train", body)


@app.post("/train", response_class=HTMLResponse)
def post_train(n_clusters: int = Form(...), dbscan_eps: float = Form(...), latent_dim: int = Form(...), epochs: int = Form(...)):
    STATE["n_clusters"] = n_clusters
    STATE["dbscan_eps"] = dbscan_eps
    STATE["latent_dim"] = latent_dim
    STATE["epochs"] = epochs
    run_full_experiment()
    return page_train(trained="1")


@app.get("/results", response_class=HTMLResponse)
def page_results():
    rows = ""
    for r in STATE["metrics_table"]:
        tm = r["test_metrics"]
        rows += f"""
        <tr>
          <td><b>{r['name']}</b></td>
          <td><span class="badge">{r['category']}</span></td>
          <td>{tm['n_clusters_found']} (шум: {tm['noise_points']})</td>
          <td><b>{tm['silhouette']}</b></td>
          <td>{tm['davies_bouldin']}</td>
          <td>{tm['calinski_harabasz']}</td>
          <td>{r['description']}</td>
        </tr>"""

    prof_rows = ""
    for cid, p in sorted(STATE["profiles_by_model"].get("kmeans", {}).items()):
        m = p["means"]
        prof_rows += f"""
        <tr>
          <td><b>Кластер {cid}</b></td>
          <td><b>{p['title']}</b><br><small>{p['description']}</small></td>
          <td>{p['count']} ({p['share']}%)</td>
          <td>{m['BALANCE']}</td>
          <td>{m['PURCHASES']}</td>
          <td>{m['CASH_ADVANCE']}</td>
          <td>{m['PURCHASES_FREQUENCY']}</td>
          <td>{m['CREDIT_LIMIT']}</td>
        </tr>"""

    body = f"""
    <div class="card">
      <h2>Порівняльна таблиця якості кластеризації на тестовій вибірці (20%)</h2>
      <table>
        <thead>
          <tr><th>Модель</th><th>Категорія</th><th>Кластерів</th><th>Silhouette Score ↑</th><th>Davies-Bouldin ↓</th><th>Calinski-Harabasz ↑</th><th>Принцип роботи</th></tr>
        </thead>
        <tbody>{rows}</tbody>
      </table>
    </div>
    <div class="card">
      <h2>Сформовані бізнес-профілі сегментів клієнтів (на основі фактичних середніх)</h2>
      <table>
        <thead>
          <tr><th>ID</th><th>Назва та характеристика сегмента</th><th>Клієнтів</th><th>Balance</th><th>Purchases</th><th>Cash Advance</th><th>Purchase Freq</th><th>Credit Limit</th></tr>
        </thead>
        <tbody>{prof_rows}</tbody>
      </table>
    </div>
    """
    return render_page("Результати", "/results", body)


@app.get("/visualization", response_class=HTMLResponse)
def page_visualization():
    p = STATE["plots"]
    body = f"""
    <div class="card">
      <h2>1. Двовимірна проєкція PCA кластерів для всіх 6 моделей</h2>
      <img src="{p.get('pca_plot', '')}" alt="PCA Clusters">
    </div>
    <div class="card">
      <h2>2. Порівняння метрик кластеризації (Silhouette, Davies-Bouldin, Calinski-Harabasz)</h2>
      <img src="{p.get('metrics_plot', '')}" alt="Metrics Comparison">
    </div>
    <div class="card">
      <h2>3. Теплова карта профілів фінансової активності сегментів та вибір кількості кластерів k</h2>
      <div class="grid-2">
        <div><img src="{p.get('profiles_plot', '')}" alt="Cluster Profiles"></div>
        <div><img src="{p.get('k_range_plot', '')}" alt="K Selection"></div>
      </div>
    </div>
    """
    return render_page("Візуалізація", "/visualization", body)


@app.get("/predict", response_class=HTMLResponse)
def page_predict(result_html: str = ""):
    defaults = {
        "BALANCE": 1450.0,
        "PURCHASES": 2800.0,
        "ONEOFF_PURCHASES": 1600.0,
        "INSTALLMENTS_PURCHASES": 1200.0,
        "CASH_ADVANCE": 150.0,
        "PURCHASES_FREQUENCY": 0.85,
        "CASH_ADVANCE_FREQUENCY": 0.05,
        "PURCHASES_TRX": 32,
        "CREDIT_LIMIT": 5500.0,
        "PAYMENTS": 2900.0,
        "MINIMUM_PAYMENTS": 380.0,
        "PRC_FULL_PAYMENT": 0.45,
    }
    inputs_html = "".join(
        f'<div><label>{col}</label><input type="number" step="any" name="{col}" value="{defaults[col]}" required></div>'
        for col in FEATURE_COLUMNS
    )
    options_html = "".join(
        f'<option value="{r["key"]}">{r["name"]} ({r["category"]})</option>'
        for r in STATE["metrics_table"]
    )

    body = f"""
    <div class="card">
      <h2>Інтерактивне визначення сегмента власника банківської картки</h2>
      <form method="post" action="/predict">
        <div style="margin-bottom: 14px;">
          <label>Оберіть збережену модель для прогнозування</label>
          <select name="model_key">{options_html}</select>
        </div>
        <div class="grid-2">{inputs_html}</div>
        <button type="submit">Визначити сегмент клієнта</button>
      </form>
      {result_html}
    </div>
    """
    return render_page("Прогнозування", "/predict", body)


@app.post("/predict", response_class=HTMLResponse)
async def post_predict(request: Request):
    form_data = await request.form()
    model_key = str(form_data["model_key"])
    user_inputs = {col: float(form_data[col]) for col in FEATURE_COLUMNS}
    pred = predict_customer_segment(model_key=model_key, user_inputs=user_inputs)

    dist_str = f" | <b>Відстань до центроїда у просторі ознак:</b> {pred['distance_to_centroid']}" if pred["distance_to_centroid"] is not None else ""
    res_box = f"""
    <div class="alert">
      <h3 style="margin-top:0; color:#065f46;">Результат сегментації клієнта</h3>
      <p><b>Використана модель:</b> {pred['model_name']} ({pred['model_category']})</p>
      <p><b>Визначений кластер:</b> № {pred['cluster_id']} — <b>{pred['cluster_title']}</b>{dist_str}</p>
      <p><b>Характеристика профілю:</b> {pred['cluster_description']}</p>
      <p><b>Дата та час виконання прогнозу:</b> {pred['timestamp']}</p>
    </div>
    """
    return page_predict(result_html=res_box)


@app.get("/models", response_class=HTMLResponse)
def page_models():
    meta = load_saved_metadata("saved_models") or {}
    files_rows = "".join(
        f"<tr><td><b>{k}</b></td><td><code>{v['model_file']}</code></td><td><code>{v.get('weights_file', '—')}</code></td></tr>"
        for k, v in meta.get("model_files", {}).items()
    )
    body = f"""
    <div class="card">
      <h2>Інформація про серіалізовані моделі та метадані експерименту</h2>
      <p><b>Час останнього навчання:</b> {meta.get('trained_at', '—')}</p>
      <p><b>Версія датасету:</b> {meta.get('dataset_version', '—')}</p>
      <p><b>Серіалізований Pipeline обробки:</b> <code>saved_models/preprocessing_pipeline.joblib</code></p>
      <table>
        <thead><tr><th>Ключ моделі</th><th>Файл серіалізованої моделі</th><th>Файл ваг нейромережі</th></tr></thead>
        <tbody>{files_rows}</tbody>
      </table>
    </div>
    """
    return render_page("Моделі", "/models", body)