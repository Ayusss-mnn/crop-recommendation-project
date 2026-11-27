from pathlib import Path
import logging
import os
import pickle
import re
import secrets
import sqlite3
import time
from datetime import timedelta
from functools import wraps
from urllib.parse import quote, urlparse

import numpy as np
from flask import (Flask, abort, g, redirect, render_template, request,
                   session, url_for)
from werkzeug.security import check_password_hash, generate_password_hash

BASE_DIR = Path(__file__).resolve().parent
TEMPLATE_DIR = BASE_DIR / "templates"
if not (TEMPLATE_DIR / "index.html").is_file():
    TEMPLATE_DIR = BASE_DIR

STATIC_DIR = BASE_DIR / "static"
CROP_IMAGE_DIR = STATIC_DIR / "crops"

app = Flask(
    __name__,
    template_folder=str(TEMPLATE_DIR),
    static_folder=str(STATIC_DIR),
    static_url_path="/static",
)


def _load_secret_key():
    """Use FLASK_SECRET_KEY if set, otherwise create and reuse a random key file."""
    env_key = os.environ.get("FLASK_SECRET_KEY")
    if env_key:
        return env_key
    key_file = BASE_DIR / ".secret_key"
    if not key_file.is_file():
        key_file.write_text(secrets.token_hex(32))
    return key_file.read_text().strip()


app.config.update(
    SECRET_KEY=_load_secret_key(),
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    PERMANENT_SESSION_LIFETIME=timedelta(days=7),
)

# ---------------------------------------------------------------- accounts
DB_PATH = BASE_DIR / "users.db"
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_failed_logins = {}          # (ip, email) -> [timestamps]
MAX_FAILS, FAIL_WINDOW = 5, 300


def get_db():
    if "db" not in g:
        g.db = sqlite3.connect(DB_PATH)
        g.db.row_factory = sqlite3.Row
    return g.db


@app.teardown_appcontext
def close_db(_exc):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_db():
    with sqlite3.connect(DB_PATH) as db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS users ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT,"
            "name TEXT NOT NULL,"
            "email TEXT NOT NULL UNIQUE,"
            "password_hash TEXT NOT NULL,"
            "plan TEXT NOT NULL DEFAULT 'free',"
            "created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)"
        )


init_db()


def csrf_token():
    if "_csrf" not in session:
        session["_csrf"] = secrets.token_hex(16)
    return session["_csrf"]


app.jinja_env.globals["csrf_token"] = csrf_token


@app.before_request
def protect_post_requests():
    if request.method == "POST":
        sent = request.form.get("_csrf", "")
        if not sent or not secrets.compare_digest(sent, session.get("_csrf", "")):
            abort(400, "Invalid or missing security token. Reload the page and try again.")


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if "user_id" not in session:
            return redirect(url_for("login"))
        return view(*args, **kwargs)
    return wrapped


@app.context_processor
def inject_user():
    return {"current_user_name": session.get("user_name")}


def _safe_next(target):
    if target:
        p = urlparse(target)
        if not p.netloc and not p.scheme and target.startswith("/") and not target.startswith("//"):
            return target
    return url_for("index")


def _too_many_failures(key):
    now = time.time()
    recent = [t for t in _failed_logins.get(key, []) if now - t < FAIL_WINDOW]
    _failed_logins[key] = recent
    return len(recent) >= MAX_FAILS


def _start_session(user_id, name):
    session.clear()
    session.permanent = True
    session["user_id"] = user_id
    session["user_name"] = name

logging.basicConfig(level=logging.INFO)
app.logger.setLevel(logging.INFO)

MODEL_PATH = BASE_DIR / "model.pkl"
MINMAX_SCALER_PATH = BASE_DIR / "minmaxscaler.pkl"

def patch_sklearn_compat(obj, _seen=None):
    """Add attributes missing when a pickle was made with an older scikit-learn."""
    _seen = _seen if _seen is not None else set()
    if obj is None or id(obj) in _seen:
        return
    _seen.add(id(obj))

    name = type(obj).__name__
    if name == "MinMaxScaler" and not hasattr(obj, "clip"):
        obj.clip = False
    if "Tree" in name and not hasattr(obj, "monotonic_cst"):
        obj.monotonic_cst = None

    children = []
    estimators = getattr(obj, "estimators_", None)
    if estimators is not None:
        children.extend(np.ravel(np.asarray(estimators, dtype=object)).tolist())
    for step in getattr(obj, "steps", []) or []:
        children.append(step[1])
    for attr in ("estimator", "estimator_", "base_estimator_"):
        children.append(getattr(obj, attr, None))
    for child in children:
        patch_sklearn_compat(child, _seen)


def load_pickle(path):
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path.name}. Place model.pkl and "
            "minmaxscaler.pkl in the same folder as app.py."
        )
    with path.open("rb") as file:
        obj = pickle.load(file)
    patch_sklearn_compat(obj)
    return obj


def render_page(status=200, **context):
    """Render index.html; never let a template error cause a second crash."""
    context.setdefault("form_data", {})
    try:
        return render_template("index.html", crop_images=get_crop_images(), **context), status
    except Exception as exc:
        app.logger.exception("Template rendering failed")
        return f"<h3>Template error</h3><pre>{exc}</pre>", 500


# Let Flask start even if an artifact is missing; show the setup error on the page.
model = ms = None
MODEL_LOAD_ERROR = None
try:
    model = load_pickle(MODEL_PATH)
    ms = load_pickle(MINMAX_SCALER_PATH)
except Exception as exc:
    MODEL_LOAD_ERROR = f"{type(exc).__name__}: {exc}"
    app.logger.exception("Could not load the crop model/scalers")

crop_info = {
    "Rice": {
        "scientific": "Oryza sativa",
        "soil": "Clayey or loamy soil that holds water",
        "climate": "Warm, humid climate",
        "water": "High; depends on variety and growing method",
        "tip": "Maintain suitable water levels and keep the field weed-free.",
        "description": "Rice is a major cereal crop commonly grown in warm regions. It grows well where there is adequate moisture and suitable soil."
    },
    "Maize": {
        "scientific": "Zea mays",
        "soil": "Well-drained fertile loamy soil",
        "climate": "Warm and sunny climate",
        "water": "Moderate; regular moisture is important",
        "tip": "Provide good sunlight and avoid waterlogging.",
        "description": "Maize is a cereal crop used for food, animal feed and many industrial products. It performs well in fertile, well-drained soil."
    },
    "Jute": {
        "scientific": "Corchorus olitorius / Corchorus capsularis",
        "soil": "Fertile alluvial loam",
        "climate": "Warm, humid and rainy climate",
        "water": "High moisture requirement",
        "tip": "Warm weather and sufficient rainfall support healthy fibre growth.",
        "description": "Jute is a natural fibre crop used to make sacks, ropes and other biodegradable products."
    },
    "Cotton": {
        "scientific": "Gossypium spp.",
        "soil": "Deep, well-drained black or alluvial soil",
        "climate": "Warm climate with a dry period during boll opening",
        "water": "Moderate; avoid waterlogging",
        "tip": "Ensure good drainage and monitor pests regularly.",
        "description": "Cotton is an important fibre crop. It needs a long warm growing season and well-drained soil."
    },
    "Coconut": {
        "scientific": "Cocos nucifera",
        "soil": "Well-drained sandy or loamy soil",
        "climate": "Warm, humid tropical climate",
        "water": "Regular moisture, especially in dry periods",
        "tip": "Use organic matter and ensure the roots do not remain waterlogged.",
        "description": "Coconut is a tropical plantation crop valued for its fruit, oil, fibre and many other uses."
    },
    "Papaya": {
        "scientific": "Carica papaya",
        "soil": "Well-drained sandy loam",
        "climate": "Warm, frost-free climate",
        "water": "Regular watering; avoid standing water",
        "tip": "Protect plants from strong winds and waterlogging.",
        "description": "Papaya is a fast-growing fruit crop that produces nutritious fruits in warm conditions."
    },
    "Orange": {
        "scientific": "Citrus × sinensis",
        "soil": "Well-drained loamy soil",
        "climate": "Subtropical to warm climate",
        "water": "Regular, balanced watering",
        "tip": "Maintain drainage and provide adequate sunlight.",
        "description": "Orange is a citrus fruit crop known for its juicy fruit and vitamin C content."
    },
    "Apple": {
        "scientific": "Malus domestica",
        "soil": "Well-drained loamy soil",
        "climate": "Cool climate; many varieties need winter chilling",
        "water": "Moderate and consistent",
        "tip": "Choose a variety suited to the local winter temperature.",
        "description": "Apple is a temperate fruit crop. Suitable varieties and climate conditions are important for successful cultivation."
    },
    "Muskmelon": {
        "scientific": "Cucumis melo",
        "soil": "Sandy loam with good drainage",
        "climate": "Warm, sunny and relatively dry climate",
        "water": "Regular during growth; reduce near ripening",
        "tip": "Avoid waterlogging and provide space for vines to spread.",
        "description": "Muskmelon is a warm-season fruit crop that grows on trailing vines and produces sweet, aromatic fruits."
    },
    "Watermelon": {
        "scientific": "Citrullus lanatus",
        "soil": "Sandy or sandy-loam soil",
        "climate": "Warm and sunny climate",
        "water": "Regular during fruit development",
        "tip": "Use well-drained soil and avoid excess water near harvest.",
        "description": "Watermelon is a warm-season vine crop with a high-water-content fruit."
    },
    "Grapes": {
        "scientific": "Vitis vinifera",
        "soil": "Well-drained sandy loam or loam",
        "climate": "Warm, sunny climate with suitable dry periods",
        "water": "Controlled watering according to growth stage",
        "tip": "Provide a support system and prune vines appropriately.",
        "description": "Grapes are grown for fresh fruit, juice and dried products. Good sunlight and drainage support fruit quality."
    },
    "Mango": {
        "scientific": "Mangifera indica",
        "soil": "Deep, well-drained loamy soil",
        "climate": "Tropical and subtropical climate",
        "water": "Regular for young trees; moderate for established trees",
        "tip": "Avoid waterlogging and allow enough space for the tree canopy.",
        "description": "Mango is a popular tropical fruit tree known for its sweet fruit and wide range of varieties."
    },
    "Banana": {
        "scientific": "Musa spp.",
        "soil": "Rich, well-drained loamy soil",
        "climate": "Warm, humid tropical climate",
        "water": "High; keep soil evenly moist but not waterlogged",
        "tip": "Provide nutrients and protect plants from strong winds.",
        "description": "Banana is a fast-growing fruit crop that needs warmth, moisture and fertile soil."
    },
    "Pomegranate": {
        "scientific": "Punica granatum",
        "soil": "Well-drained loamy or sandy loam soil",
        "climate": "Hot, dry to semi-arid climate",
        "water": "Moderate; avoid overwatering",
        "tip": "Maintain good drainage and prune to improve airflow.",
        "description": "Pomegranate is a hardy fruit crop valued for its antioxidant-rich seeds and juice."
    },
    "Lentil": {
        "scientific": "Lens culinaris",
        "soil": "Well-drained loam or sandy loam",
        "climate": "Cool, relatively dry growing season",
        "water": "Low to moderate",
        "tip": "Avoid waterlogging, especially during flowering and pod formation.",
        "description": "Lentil is a pulse crop rich in protein and commonly grown in cooler seasons."
    },
    "Blackgram": {
        "scientific": "Vigna mungo",
        "soil": "Well-drained loamy soil",
        "climate": "Warm climate",
        "water": "Moderate; sensitive to waterlogging",
        "tip": "Ensure drainage and avoid excessive irrigation.",
        "description": "Blackgram is a protein-rich pulse crop used widely in South Asian cooking."
    },
    "Mungbean": {
        "scientific": "Vigna radiata",
        "soil": "Well-drained sandy loam or loam",
        "climate": "Warm climate",
        "water": "Moderate",
        "tip": "Keep the field free of weeds during early growth.",
        "description": "Mungbean, also called green gram, is a short-duration pulse crop and a useful source of plant protein."
    },
    "Mothbeans": {
        "scientific": "Vigna aconitifolia",
        "soil": "Sandy, well-drained soil",
        "climate": "Hot and dry climate",
        "water": "Low; drought tolerant once established",
        "tip": "Suitable drainage is important; avoid excess irrigation.",
        "description": "Mothbean is a drought-tolerant pulse crop commonly suited to arid and semi-arid regions."
    },
    "Pigeonpeas": {
        "scientific": "Cajanus cajan",
        "soil": "Well-drained loamy soil",
        "climate": "Warm tropical and subtropical climate",
        "water": "Moderate; relatively drought tolerant",
        "tip": "Avoid waterlogged fields and allow enough time for the crop to mature.",
        "description": "Pigeon pea is a protein-rich pulse crop that can tolerate dry periods after establishment."
    },
    "Kidneybeans": {
        "scientific": "Phaseolus vulgaris",
        "soil": "Fertile, well-drained loamy soil",
        "climate": "Mild to warm climate",
        "water": "Regular moisture, especially during flowering",
        "tip": "Use well-drained soil and avoid excessive heat during flowering.",
        "description": "Kidney bean is a pulse crop grown for its nutritious edible seeds."
    },
    "Chickpea": {
        "scientific": "Cicer arietinum",
        "soil": "Well-drained sandy loam or loam",
        "climate": "Cool, relatively dry climate",
        "water": "Low to moderate",
        "tip": "Avoid excess irrigation and waterlogging.",
        "description": "Chickpea is an important pulse crop and a valuable source of protein and dietary fibre."
    },
    "Coffee": {
        "scientific": "Coffea arabica / Coffea canephora",
        "soil": "Deep, fertile, well-drained soil rich in organic matter",
        "climate": "Warm, humid climate; requirements depend on species",
        "water": "Regular rainfall or irrigation without waterlogging",
        "tip": "Provide suitable shade where required and protect plants from extreme temperatures.",
        "description": "Coffee is a perennial plantation crop grown for its beans, which are processed to make coffee beverages."
    }
}

# Crop IDs from the original project are kept unchanged.
crop_dict = {
    1: "Rice", 2: "Maize", 3: "Jute", 4: "Cotton",
    5: "Coconut", 6: "Papaya", 7: "Orange", 8: "Apple",
    9: "Muskmelon", 10: "Watermelon", 11: "Grapes", 12: "Mango",
    13: "Banana", 14: "Pomegranate", 15: "Lentil", 16: "Blackgram",
    17: "Mungbean", 18: "Mothbeans", 19: "Pigeonpeas",
    20: "Kidneybeans", 21: "Chickpea", 22: "Coffee"
}

def find_crop_image(crop_name):
    """Find matching crop image with common extensions and filename styles."""
    if CROP_IMAGE_DIR.is_dir():
        wanted = crop_name.lower().replace(" ", "").replace("_", "").replace("-", "")
        for file_path in CROP_IMAGE_DIR.iterdir():
            if not file_path.is_file() or file_path.suffix.lower() not in {
                ".png", ".jpg", ".jpeg", ".webp", ".svg"
            }:
                continue
            candidate = file_path.stem.lower().replace(" ", "").replace("_", "").replace("-", "")
            if candidate == wanted:
                return url_for("static", filename=f"crops/{file_path.name}")

        for fallback_name in ("default.svg", "default.png", "default.jpg", "default.jpeg", "default.webp"):
            if (CROP_IMAGE_DIR / fallback_name).is_file():
                return url_for("static", filename=f"crops/{fallback_name}")

    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="800" height="500">'
        '<rect width="100%" height="100%" fill="#e7f0dc"/>'
        '<text x="50%" y="50%" dominant-baseline="middle" text-anchor="middle" '
        'font-family="Arial" font-size="34" fill="#315d2c">Crop image</text></svg>'
    )
    return "data:image/svg+xml," + quote(svg)

def get_crop_images():
    return {name: find_crop_image(name) for name in crop_info}

def render_login(mode="signin", status=200, **ctx):
    return render_template("login.html", mode=mode, **ctx), status


@app.route("/login", methods=["GET", "POST"])
def login():
    if "user_id" in session:
        return redirect(url_for("index"))
    nxt = request.values.get("next", "")
    if request.method == "GET":
        return render_login("signin", next=nxt)

    email = request.form.get("email", "").strip().lower()
    password = request.form.get("password", "")
    key = (request.remote_addr, email)
    if _too_many_failures(key):
        return render_login("signin", 429, next=nxt, email=email,
                            error="Too many failed attempts. Please wait a few minutes and try again.")
    user = get_db().execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
    if user is None or not check_password_hash(user["password_hash"], password):
        _failed_logins.setdefault(key, []).append(time.time())
        return render_login("signin", 401, next=nxt, email=email,
                            error="Incorrect email or password.")
    _failed_logins.pop(key, None)
    _start_session(user["id"], user["name"])
    return redirect(_safe_next(nxt))


@app.route("/signup", methods=["POST"])
def signup():
    if "user_id" in session:
        return redirect(url_for("index"))
    name = " ".join(request.form.get("name", "").split())
    email = request.form.get("email", "").strip().lower()
    password = request.form.get("password", "")
    confirm = request.form.get("confirm", "")
    nxt = request.form.get("next", "")

    error = None
    if not 2 <= len(name) <= 60:
        error = "Please enter your name (2-60 characters)."
    elif not EMAIL_RE.match(email) or len(email) > 120:
        error = "Please enter a valid email address."
    elif len(password) < 8:
        error = "Password must be at least 8 characters long."
    elif password != confirm:
        error = "The two passwords do not match."
    if error is None:
        try:
            db = get_db()
            cur = db.execute(
                "INSERT INTO users (name, email, password_hash) VALUES (?, ?, ?)",
                (name, email, generate_password_hash(password)),
            )
            db.commit()
        except sqlite3.IntegrityError:
            error = "An account with this email already exists. Please sign in."
    if error:
        return render_login("signup", 400, next=nxt, error=error, name=name, email=email)
    _start_session(cur.lastrowid, name)
    return redirect(_safe_next(nxt))


@app.route("/logout", methods=["POST"])
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/")
@login_required
def index():
    return render_page(form_data={})

@app.route("/health")
def health():
    return {
        "status": "ok" if MODEL_LOAD_ERROR is None else "model_error",
        "model_loaded": model is not None,
        "model_error": MODEL_LOAD_ERROR,
    }, (200 if MODEL_LOAD_ERROR is None else 503)

@app.route("/predict", methods=["GET", "POST"])
@login_required
def predict():
    if request.method == "GET":
        return render_page(form_data={})

    field_names = [
        "Nitrogen", "Phosporus", "Potassium",
        "Temperature", "Humidity", "Ph", "Rainfall",
    ]
    form_data = {name: request.form.get(name, "").strip() for name in field_names}

    if MODEL_LOAD_ERROR is not None or model is None or ms is None:
        return render_page(
            503, error=MODEL_LOAD_ERROR or "The model files could not be loaded.",
            form_data=form_data,
        )

    try:
        if any(value == "" for value in form_data.values()):
            raise ValueError("Please fill in all seven input fields.")

        values = [float(form_data[name]) for name in field_names]
        if not np.all(np.isfinite(values)):
            raise ValueError("Please enter valid finite numbers in all fields.")
        if any(value < 0 for value in values[:4]):
            raise ValueError("N, P, K and temperature cannot be negative.")
        if not 0 <= values[4] <= 100:
            raise ValueError("Humidity must be between 0 and 100.")
        if not 0 <= values[5] <= 14:
            raise ValueError("Soil pH must be between 0 and 14.")
        if values[6] < 0:
            raise ValueError("Rainfall cannot be negative.")

        features = np.asarray(values, dtype=float).reshape(1, 7)
        features = ms.transform(features)
        prediction = model.predict(features)[0]

        # Convert numpy types / numeric strings / crop names into a crop name
        if isinstance(prediction, (bytes, np.bytes_)):
            prediction = prediction.decode()
        label = str(prediction).strip()
        if label.lstrip("-").isdigit() or isinstance(prediction, (int, np.integer)):
            predicted_id = int(float(label))
            if predicted_id in crop_dict:
                crop = crop_dict[predicted_id]
            elif 0 <= predicted_id < len(crop_dict):
                crop = crop_dict[predicted_id + 1]
            else:
                raise ValueError(
                    f"Unknown crop class {predicted_id}. Check that model.pkl belongs "
                    "to this crop recommendation project."
                )
        else:
            crop = next((n for n in crop_info if n.lower() == label.lower()), None)
            if crop is None:
                raise ValueError(f"The model returned an unknown crop label: {label}")

        details = crop_info[crop]
        result = {
            "crop": crop,
            "image": find_crop_image(crop),
            "scientific": details["scientific"],
            "soil": details["soil"],
            "climate": details["climate"],
            "water": details["water"],
            "tip": details["tip"],
            "description": details["description"],
        }
        return render_page(result=result, form_data=form_data)

    except (ValueError, TypeError, OverflowError) as exc:
        return render_page(400, error=str(exc), form_data=form_data)
    except Exception as exc:
        app.logger.exception("Crop prediction failed")
        return render_page(
            500,
            error=(
                f"Prediction failed ({type(exc).__name__}): {exc}. "
                "Make sure model.pkl and minmaxscaler.pkl "
                "come from the same training run and scikit-learn version."
            ),
            form_data=form_data,
        )

if __name__ == "__main__":
    debug_mode = os.environ.get("FLASK_DEBUG", "0") == "1"
    app.run(host="127.0.0.1", port=5000, debug=debug_mode)
