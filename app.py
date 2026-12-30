import hashlib
import os
import pickle
import numpy as np
from flask import Flask, render_template_string, request

app = Flask(__name__)

MODEL_PATH = os.environ.get("MODEL_PATH", "linearregression.pkl")

FEATURE_ORDER = [
    "Brand",
    "Model",
    "Year",
    "Kilometers_Driven",
    "Fuel_Type",
    "Transmission",
    "Owner_Type",
    "Mileage",
    "Engine",
    "Power",
    "Seats",
]

FUEL_MAP = {"petrol": 0.0, "diesel": 1.0, "cng": 2.0, "lpg": 3.0, "electric": 4.0}
TRANS_MAP = {"manual": 0.0, "automatic": 1.0}
OWNER_MAP = {
    "first": 0.0,
    "second": 1.0,
    "third": 2.0,
    "fourth & above": 3.0,
}

PRESETS = {
    "city_hatch": {
        "label": "City Hatch",
        "Brand": "Hyundai",
        "Model": "i20",
        "Year": "2020",
        "Kilometers_Driven": "34000",
        "Fuel_Type": "Petrol",
        "Transmission": "Manual",
        "Owner_Type": "First",
        "Mileage": "20.3",
        "Engine": "1197",
        "Power": "82",
        "Seats": "5",
    },
    "highway_suv": {
        "label": "Highway SUV",
        "Brand": "Mahindra",
        "Model": "XUV500",
        "Year": "2019",
        "Kilometers_Driven": "58000",
        "Fuel_Type": "Diesel",
        "Transmission": "Automatic",
        "Owner_Type": "First",
        "Mileage": "15.4",
        "Engine": "2179",
        "Power": "155",
        "Seats": "7",
    },
    "budget_sedan": {
        "label": "Budget Sedan",
        "Brand": "Honda",
        "Model": "City",
        "Year": "2016",
        "Kilometers_Driven": "79000",
        "Fuel_Type": "Petrol",
        "Transmission": "Manual",
        "Owner_Type": "Second",
        "Mileage": "17.8",
        "Engine": "1497",
        "Power": "117",
        "Seats": "5",
    },
}


def load_model(path: str):
    if not os.path.exists(path):
        return None, f"Model file not found at '{path}'."
    try:
        with open(path, "rb") as f:
            model = pickle.load(f)
        return model, None
    except Exception as exc:
        return None, f"Failed to load pickle: {exc}"


MODEL, MODEL_ERROR = load_model(MODEL_PATH)


def encode_label(value: str, mapping: dict | None = None) -> float:
    cleaned = (value or "").strip().lower()
    try:
        return float(cleaned)
    except ValueError:
        pass
    if mapping and cleaned in mapping:
        return mapping[cleaned]
    digest = hashlib.blake2b(cleaned.encode("utf-8"), digest_size=4).hexdigest()
    return float(int(digest, 16) % 1000)


def parse_number(value: str, default: float = 0.0) -> float:
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return default


def build_feature_vector(form_data: dict) -> np.ndarray:
    row = [
        encode_label(form_data.get("Brand", "")),
        encode_label(form_data.get("Model", "")),
        parse_number(form_data.get("Year", "2020"), 2020.0),
        parse_number(form_data.get("Kilometers_Driven", "40000"), 40000.0),
        encode_label(form_data.get("Fuel_Type", "Petrol"), FUEL_MAP),
        encode_label(form_data.get("Transmission", "Manual"), TRANS_MAP),
        encode_label(form_data.get("Owner_Type", "First"), OWNER_MAP),
        parse_number(form_data.get("Mileage", "18.0"), 18.0),
        parse_number(form_data.get("Engine", "1200"), 1200.0),
        parse_number(form_data.get("Power", "85"), 85.0),
        parse_number(form_data.get("Seats", "5"), 5.0),
    ]
    return np.array([row], dtype=np.float64)


HTML_TEMPLATE = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>ChromaDrive · LinearRegression Studio</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,700;9..144,900&family=Space+Grotesk:wght@400;500;700&display=swap" rel="stylesheet">
  <style>
    :root {
      --cream: #FFF8EB;
      --ink: #14131A;
      --coral: #FF5A36;
      --cobalt: #2563EB;
      --violet: #7C3AED;
      --lime: #B8F227;
      --amber: #FFC93C;
      --teal: #0D9488;
      --border: 3px solid var(--ink);
      --shadow: 6px 6px 0px var(--ink);
    }

    * { box-sizing: border-box; }

    body {
      margin: 0;
      min-height: 100vh;
      font-family: "Space Grotesk", system-ui, sans-serif;
      color: var(--ink);
      background:
        radial-gradient(circle at 12% 10%, rgba(255, 90, 54, 0.22), transparent 34%),
        radial-gradient(circle at 88% 18%, rgba(124, 58, 237, 0.22), transparent 36%),
        radial-gradient(circle at 76% 90%, rgba(184, 242, 39, 0.35), transparent 40%),
        var(--cream);
      padding: 24px;
    }

    .shell {
      max-width: 1240px;
      margin: 0 auto;
      display: grid;
      grid-template-columns: 1.35fr 0.85fr;
      gap: 24px;
      align-items: start;
    }

    @media (max-width: 960px) {
      .shell { grid-template-columns: 1fr; }
    }

    .panel {
      background: #FFFFFF;
      border: var(--border);
      box-shadow: var(--shadow);
      border-radius: 24px;
      overflow: hidden;
    }

    .masthead {
      background: linear-gradient(115deg, var(--cobalt) 0%, var(--violet) 58%, var(--coral) 100%);
      color: #FFFDF8;
      padding: 26px 28px;
      border-bottom: var(--border);
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      gap: 16px;
      align-items: center;
    }

    .masthead h1 {
      margin: 0;
      font-family: "Fraunces", Georgia, serif;
      font-weight: 900;
      font-size: clamp(1.8rem, 3vw, 2.6rem);
      line-height: 1.02;
      letter-spacing: -0.02em;
    }

    .chip-row {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-top: 10px;
    }

    .chip {
      background: var(--lime);
      color: var(--ink);
      border: 2px solid var(--ink);
      border-radius: 999px;
      padding: 4px 12px;
      font-size: 0.78rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }

    .chip.amber { background: var(--amber); }
    .chip.white { background: #FFFDF8; }

    .presets {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
    }

    .preset-btn {
      cursor: pointer;
      border: 2px solid var(--ink);
      background: var(--amber);
      color: var(--ink);
      font-family: inherit;
      font-weight: 700;
      font-size: 0.85rem;
      padding: 8px 14px;
      border-radius: 12px;
      box-shadow: 3px 3px 0 var(--ink);
      transition: transform 0.12s ease;
    }

    .preset-btn:hover { transform: translate(-1px, -1px); }
    .preset-btn:active { transform: translate(2px, 2px); box-shadow: 1px 1px 0 var(--ink); }

    .form-body {
      padding: 24px 28px 28px;
    }

    .notice {
      background: #FFF3C4;
      border: 2px solid var(--ink);
      border-radius: 14px;
      padding: 12px 16px;
      font-size: 0.88rem;
      margin-bottom: 20px;
    }

    .grid-fields {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 14px;
    }

    @media (max-width: 640px) {
      .grid-fields { grid-template-columns: 1fr 1fr; }
    }

    .field {
      background: #FAF7FF;
      border: 2px solid var(--ink);
      border-radius: 14px;
      padding: 10px 12px;
    }

    .field:nth-child(4n+1) { background: #EFF6FF; }
    .field:nth-child(4n+2) { background: #FFF1EC; }
    .field:nth-child(4n+3) { background: #F4FCE3; }

    label {
      display: block;
      font-size: 0.74rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      margin-bottom: 6px;
    }

    input, select {
      width: 100%;
      border: 2px solid var(--ink);
      border-radius: 9px;
      background: #FFFFFF;
      color: var(--ink);
      font-family: inherit;
      font-size: 0.95rem;
      font-weight: 500;
      padding: 8px 10px;
      outline: none;
    }

    input:focus, select:focus {
      border-color: var(--cobalt);
      box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.22);
    }

    .submit-bar {
      margin-top: 22px;
      display: flex;
      gap: 12px;
      flex-wrap: wrap;
    }

    .cta {
      flex: 1;
      min-width: 220px;
      cursor: pointer;
      background: var(--coral);
      color: #FFFFFF;
      border: var(--border);
      border-radius: 16px;
      padding: 14px 22px;
      font-family: "Fraunces", Georgia, serif;
      font-size: 1.2rem;
      font-weight: 900;
      box-shadow: 5px 5px 0 var(--ink);
      transition: transform 0.12s ease, background 0.15s ease;
    }

    .cta:hover { background: #E64522; transform: translate(-1px, -1px); }
    .cta:active { transform: translate(3px, 3px); box-shadow: 2px 2px 0 var(--ink); }

    .stage {
      display: flex;
      flex-direction: column;
      gap: 20px;
    }

    .readout {
      background: var(--lime);
      border: var(--border);
      box-shadow: var(--shadow);
      border-radius: 24px;
      padding: 26px;
    }

    .readout .eyebrow {
      display: inline-block;
      background: var(--ink);
      color: var(--lime);
      font-size: 0.75rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      padding: 5px 11px;
      border-radius: 999px;
    }

    .prediction-value {
      margin: 16px 0 8px;
      font-family: "Fraunces", Georgia, serif;
      font-size: clamp(2.1rem, 4vw, 3.1rem);
      font-weight: 900;
      line-height: 1.05;
      word-break: break-word;
    }

    .error-box {
      background: #FFE4E6;
      border: 2px solid var(--ink);
      border-radius: 14px;
      padding: 12px 14px;
      font-weight: 700;
      margin-top: 12px;
    }

    .mini-tiles {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 14px;
    }

    .tile {
      border: var(--border);
      box-shadow: 4px 4px 0 var(--ink);
      border-radius: 20px;
      padding: 18px;
      color: var(--ink);
    }

    .tile.cobalt { background: #DBEAFE; }
    .tile.violet { background: #EDE9FE; }
    .tile.teal { background: #CCFBF1; grid-column: 1 / -1; }

    .tile h3 {
      margin: 0 0 6px;
      font-size: 0.78rem;
      text-transform: uppercase;
      letter-spacing: 0.06em;
    }

    .tile p {
      margin: 0;
      font-size: 1.05rem;
      font-weight: 700;
    }
  </style>
</head>
<body>
  <main class="shell">
    <section class="panel">
      <header class="masthead">
        <div>
          <h1>ChromaDrive Estimator</h1>
          <div class="chip-row">
            <span class="chip">LinearRegression.pkl</span>
            <span class="chip amber">11 Features</span>
            <span class="chip white">Flask + Render</span>
          </div>
        </div>
        <div class="presets">
          {% for key, p in presets.items() %}
            <button type="button" class="preset-btn" onclick='applyPreset({{ p | tojson }})'>
              {{ p.label }}
            </button>
          {% endfor %}
        </div>
      </header>

      <div class="form-body">
        <div class="notice">
          <strong>Encoding note:</strong> This pickle does not bundle an encoder/scaler, so text fields use deterministic fallback codes. For exact parity, save a scikit-learn <code>Pipeline</code> during training.
        </div>

        <form method="POST" id="predict-form">
          <div class="grid-fields">
            <div class="field">
              <label for="Brand">Brand</label>
              <input id="Brand" name="Brand" value="{{ values.Brand }}" required />
            </div>
            <div class="field">
              <label for="Model">Model</label>
              <input id="Model" name="Model" value="{{ values.Model }}" required />
            </div>
            <div class="field">
              <label for="Year">Year</label>
              <input id="Year" name="Year" type="number" step="1" value="{{ values.Year }}" required />
            </div>
            <div class="field">
              <label for="Kilometers_Driven">Kilometers Driven</label>
              <input id="Kilometers_Driven" name="Kilometers_Driven" type="number" step="1" value="{{ values.Kilometers_Driven }}" required />
            </div>
            <div class="field">
              <label for="Fuel_Type">Fuel Type</label>
              <select id="Fuel_Type" name="Fuel_Type">
                {% for opt in ["Petrol", "Diesel", "CNG", "LPG", "Electric"] %}
                  <option value="{{ opt }}" {% if values.Fuel_Type == opt %}selected{% endif %}>{{ opt }}</option>
                {% endfor %}
              </select>
            </div>
            <div class="field">
              <label for="Transmission">Transmission</label>
              <select id="Transmission" name="Transmission">
                {% for opt in ["Manual", "Automatic"] %}
                  <option value="{{ opt }}" {% if values.Transmission == opt %}selected{% endif %}>{{ opt }}</option>
                {% endfor %}
              </select>
            </div>
            <div class="field">
              <label for="Owner_Type">Owner Type</label>
              <select id="Owner_Type" name="Owner_Type">
                {% for opt in ["First", "Second", "Third", "Fourth & Above"] %}
                  <option value="{{ opt }}" {% if values.Owner_Type == opt %}selected{% endif %}>{{ opt }}</option>
                {% endfor %}
              </select>
            </div>
            <div class="field">
              <label for="Mileage">Mileage (km/l)</label>
              <input id="Mileage" name="Mileage" type="number" step="0.1" value="{{ values.Mileage }}" required />
            </div>
            <div class="field">
              <label for="Engine">Engine (CC)</label>
              <input id="Engine" name="Engine" type="number" step="1" value="{{ values.Engine }}" required />
            </div>
            <div class="field">
              <label for="Power">Power (bhp)</label>
              <input id="Power" name="Power" type="number" step="0.1" value="{{ values.Power }}" required />
            </div>
            <div class="field">
              <label for="Seats">Seats</label>
              <input id="Seats" name="Seats" type="number" step="1" value="{{ values.Seats }}" required />
            </div>
          </div>

          <div class="submit-bar">
            <button type="submit" class="cta">Run Price Prediction</button>
          </div>
        </form>
      </div>
    </section>

    <aside class="stage">
      <section class="readout">
        <span class="eyebrow">Live Output</span>
        <div class="prediction-value">
          {% if prediction is not none %}
            {{ "%.2f"|format(prediction) }}
          {% else %}
            — —
          {% endif %}
        </div>
        <div>Raw model output from <code>linearregression.pkl</code> (check whether your target was INR, Lakhs, or log-price).</div>
        {% if error %}
          <div class="error-box">{{ error }}</div>
        {% endif %}
      </section>

      <div class="mini-tiles">
        <div class="tile cobalt">
          <h3>Status</h3>
          <p>{{ "Model Ready" if model_loaded else "Offline" }}</p>
        </div>
        <div class="tile violet">
          <h3>Intercept</h3>
          <p>{{ "%.2f"|format(intercept) if intercept is not none else "N/A" }}</p>
        </div>
        <div class="tile teal">
          <h3>Active Vehicle</h3>
          <p>{{ values.Year }} {{ values.Brand }} {{ values.Model }} · {{ values.Fuel_Type }}</p>
        </div>
      </div>
    </aside>
  </main>

  <script>
    function applyPreset(preset) {
      for (const [key, val] of Object.entries(preset)) {
        const el = document.getElementById(key);
        if (el) el.value = val;
      }
    }
  </script>
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def index():
    values = dict(PRESETS["city_hatch"])
    prediction = None
    error = MODEL_ERROR

    if request.method == "POST":
        for feat in FEATURE_ORDER:
            if feat in request.form:
                values[feat] = request.form[feat]

        if MODEL is None:
            error = MODEL_ERROR or "Model is not loaded."
        else:
            try:
                X = build_feature_vector(values)
                pred = MODEL.predict(X)
                prediction = float(np.asarray(pred).reshape(-1)[0])
                error = None
            except Exception as exc:
                error = f"Prediction error: {exc}"

    intercept = getattr(MODEL, "intercept_", None) if MODEL is not None else None
    if isinstance(intercept, np.ndarray):
        intercept = float(intercept.reshape(-1)[0])

    return render_template_string(
        HTML_TEMPLATE,
        presets=PRESETS,
        values=values,
        prediction=prediction,
        error=error,
        model_loaded=MODEL is not None,
        intercept=intercept,
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)