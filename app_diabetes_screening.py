# ============================================================
# Streamlit app — Diabetes / Prediabetes Screening
# Reduced sex-specific feature models
#
# Run with:
#   streamlit run app_diabetes_screening.py
#
# Expected model files:
#   final_reduced_model_Female.pkl
#   final_reduced_model_Male.pkl
# ============================================================

import io
import os
from datetime import datetime, timezone

import joblib
import numpy as np
import openpyxl
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components


# ============================================================
# CONFIG
# ============================================================

MODEL_DIR = os.environ.get("MODEL_DIR", ".")

MODEL_PATHS = {
    "Female": os.path.join(
        MODEL_DIR,
        "final_reduced_model_Female.pkl"
    ),
    "Male": os.path.join(
        MODEL_DIR,
        "final_reduced_model_Male.pkl"
    ),
}


FEATURE_INFO = {
    "Age": {
        "label": "Age",
        "unit": "years",
        "group": "Anthropometrics",
    },

    "LEU": {
        "label": "Leukocytes",
        "unit": "1/\u00b5L",
        "group": "Laboratory values",
    },

    "MCHC": {
        "label": "MCHC",
        "unit": "g/dL",
        "group": "Laboratory values",
    },

    "MeanPlateletVolume": {
        "label": "Mean Platelet Volume",
        "unit": "fL",
        "group": "Laboratory values",
    },

    "QUICK": {
        "label": "QUICK",
        "unit": "%",
        "group": "Laboratory values",
    },

    "WaistCircumference": {
        "label": "Waist Circumference",
        "unit": "cm",
        "group": "Anthropometrics",
    },

    "APTT": {
        "label": "APTT",
        "unit": "sec",
        "group": "Laboratory values",
    },

    "BMI": {
        "label": "BMI",
        "unit": "kg/m\u00b2",
        "computed_from_weight_height": True,
        "group": "Anthropometrics",
    },

    "Previous High Blood Sugar Levels": {
        "label": "Previous High Blood Sugar Levels",
        "categorical_labels": {
            2: "Yes",
            0: "No",
        },
        "group": "Medical history",
    },

    "High Blood Pressure Medicine": {
        "label": "High Blood Pressure Medicine",
        "categorical_labels": {
            2: "Yes",
            0: "No",
        },
        "group": "Medical history",
    },
}


st.set_page_config(
    page_title="Glycemic Risk Screening",
    page_icon="\U0001fa7a",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def block_browser_forced_dark_mode():
    """Chrome/Edge/Android's built-in 'Auto Dark Mode' heuristically
    re-colors a page's rendered pixels AFTER our CSS has already been
    applied — it isn't part of the normal CSS cascade, so no amount of
    our own CSS (including `color-scheme: light`) can reliably stop it.
    The one thing the browser explicitly checks for is a
    `<meta name="color-scheme">` tag in <head>, which `st.html()` can't
    reach (it only injects into <body>). A same-origin Streamlit
    component running in an iframe *can* reach the real parent
    document, so we use one just to append that single meta tag."""
    components.html(
        """
        <script>
        try {
            var doc = window.parent.document;
            if (!doc.querySelector('meta[name="color-scheme"]')) {
                var meta = doc.createElement('meta');
                meta.name = 'color-scheme';
                meta.content = 'light only';
                doc.head.appendChild(meta);
            }
        } catch (e) {}
        </script>
        """,
        height=0,
    )


block_browser_forced_dark_mode()


# ============================================================
# STYLING
# ============================================================

def inject_css():
    st.html("""
    <style>

    /* ---------------------------------------------------------
       FORCE LIGHT MODE
       Belt-and-braces alongside .streamlit/config.toml (base="light"):
       this app's colors are hardcoded for a light background, so if a
       hosting environment ever ignores config.toml and applies a dark
       theme anyway, text/backgrounds must not be allowed to flip.
    --------------------------------------------------------- */

    :root {
        color-scheme: light only;
    }

    .stApp, .stApp * {
        color-scheme: light only;
    }

    body, .stApp {
        background: #f5f7fa !important;
        color: #172033 !important;
    }

    [data-testid="stAppViewContainer"],
    [data-testid="stHeader"],
    [data-testid="stSidebar"] {
        background: #f5f7fa !important;
        color: #172033 !important;
    }

    /* Native widget text/labels/values that would otherwise pick up
       a dark-mode text color from the browser/OS */
    label[data-testid="stWidgetLabel"] p,
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li,
    [data-testid="stCaptionContainer"],
    [data-testid="stMetricLabel"],
    [data-testid="stMetricValue"],
    [data-testid="stText"] {
        color: #172033 !important;
    }

    div[data-baseweb="input"] input,
    div[data-baseweb="select"] *,
    div[data-baseweb="base-input"] input,
    textarea {
        color: #172033 !important;
        background: #fafbfd !important;
    }


    /* ---------------------------------------------------------
       PAGE
    --------------------------------------------------------- */

    .stApp {
        background: #f5f7fa;
    }

    .block-container {
        max-width: 1320px;
        padding-top: 1.5rem;
        padding-left: 2.5rem;
        padding-right: 2.5rem;
        padding-bottom: 4rem;
    }

    /* Reduce some default Streamlit vertical whitespace */
    div[data-testid="stVerticalBlock"] {
        gap: 0.65rem;
    }


    /* ---------------------------------------------------------
       HEADER
    --------------------------------------------------------- */

    .app-header {
        background: #004994;
        border: 1px solid #e4e9f0;
        border-radius: 18px;
        padding: 25px 30px;
        margin-bottom: 18px;

        box-shadow:
            0 1px 2px rgba(15, 23, 42, 0.02),
            0 6px 20px rgba(15, 23, 42, 0.035);
    }

    .header-top {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 20px;
    }

    .app-title {
        font-size: 2rem;
        font-weight: 750;
        color: #ffffff;
        letter-spacing: -0.025em;
        line-height: 1.15;
    }

    .app-subtitle {
        margin-top: 7px;
        color: #ffffff;
        font-size: 0.94rem;
    }

    .research-badge {
        flex-shrink: 0;
        background: #edf4ff;
        color: #315f9f;
        border: 1px solid #d5e4fa;
        padding: 6px 11px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.70rem;
        letter-spacing: 0.04em;
    }

    .disclaimer {
        margin-top: 17px;
        padding-top: 14px;
        border-top: 1px solid #edf0f4;
        color: #ffffff;
        font-size: 0.82rem;
    }

    .disclaimer-dot {
        display: inline-block;
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: #7b91ad;
        margin-right: 7px;
    }


    /* ---------------------------------------------------------
       SECTION HEADINGS
    --------------------------------------------------------- */

    .step-label {
        font-size: 0.72rem;
        font-weight: 700;
        color: #6580a3;
        letter-spacing: 0.07em;
        text-transform: uppercase;
        margin-bottom: 3px;
    }

    .section-title {
        color: #1d2939;
        font-size: 1.15rem;
        font-weight: 700;
        margin-bottom: 2px;
    }

    .section-subtitle {
        color: #7a8798;
        font-size: 0.82rem;
        margin-bottom: 12px;
    }


    /* ---------------------------------------------------------
       STREAMLIT CONTAINERS AS CARDS
    --------------------------------------------------------- */

    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: #ffffff;
        border-color: #e3e8ef !important;
        border-radius: 15px !important;

        box-shadow:
            0 1px 2px rgba(15, 23, 42, 0.015),
            0 4px 14px rgba(15, 23, 42, 0.025);
    }


    /* ---------------------------------------------------------
       INPUTS
    --------------------------------------------------------- */

    div[data-baseweb="input"] > div,
    div[data-baseweb="select"] > div {
        background: #fafbfd;
        border-radius: 9px !important;
    }

    label[data-testid="stWidgetLabel"] p {
        font-size: 0.82rem;
        color: #344054;
        font-weight: 500;
    }

    div[data-testid="stNumberInput"] input {
        font-size: 0.88rem;
    }


    /* ---------------------------------------------------------
       BUTTON
    --------------------------------------------------------- */

    div.stButton > button[kind="primary"] {
        height: 3.2rem;
        border-radius: 11px;
        font-size: 0.95rem;
        font-weight: 700;
        box-shadow: none;
    }


    /* ---------------------------------------------------------
       METRICS
    --------------------------------------------------------- */

    [data-testid="stMetric"] {
        background: transparent;
        border: 0;
        padding: 0;
    }

    [data-testid="stMetricLabel"] {
        font-size: 0.75rem;
    }

    [data-testid="stMetricValue"] {
        font-size: 1.35rem;
    }


    /* ---------------------------------------------------------
       RESULT
    --------------------------------------------------------- */

    .result-card {
        background: #ffffff;
        border: 1px solid #dfe5ec;
        border-radius: 18px;
        padding: 28px 30px;
        margin-top: 12px;

        box-shadow:
            0 4px 20px rgba(15, 23, 42, 0.045);
    }

    .result-label {
        color: #718096;
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        font-weight: 700;
    }

    .result-probability {
        color: #172033;
        font-size: 3.2rem;
        font-weight: 760;
        letter-spacing: -0.04em;
        margin-top: 3px;
    }

    .result-classification {
        color: #344054;
        font-size: 1rem;
        margin-top: 7px;
    }

    .status-above,
    .status-below {
        display: inline-block;
        margin-top: 13px;
        border-radius: 999px;
        padding: 6px 11px;
        font-size: 0.78rem;
        font-weight: 650;
    }

    .status-above {
        background: #fff4e8;
        color: #99510d;
        border: 1px solid #f4d4af;
    }

    .status-below {
        background: #eef7f3;
        color: #287055;
        border: 1px solid #cee6da;
    }

    .result-note {
        margin-top: 15px;
        color: #7b8797;
        font-size: 0.78rem;
    }

    </style>
    """)

inject_css()


# ============================================================
# MODEL FUNCTIONS
# ============================================================

@st.cache_resource
def load_artifact(path):
    return joblib.load(path)


def field_label(feat):
    info = FEATURE_INFO.get(feat, {})
    label = info.get("label", feat)
    unit = info.get("unit")

    if unit:
        return f"{label} ({unit})"

    return label


def field_label_no_unit(feat):
    return FEATURE_INFO.get(feat, {}).get("label", feat)


def predict(artifact, X_row):

    X = X_row.copy()

    num_in = artifact["num_features"]
    cat_in = artifact["cat_features"]

    if num_in and artifact["num_imputer"] is not None:

        X[num_in] = artifact["num_imputer"].transform(
            X[num_in]
        )

        if artifact["scaler"] is not None:
            X[num_in] = artifact["scaler"].transform(
                X[num_in]
            )

    if cat_in and artifact["cat_imputer"] is not None:

        X[cat_in] = artifact["cat_imputer"].transform(
            X[cat_in]
        )

    X = X[artifact["feature_names"]]

    probability = float(
        artifact["model"]
        .predict_proba(X)[:, 1][0]
    )

    return probability


# ============================================================
# BATCH UPLOAD (Excel database)
#
# Reads the "Datentabelle" sheet of the HbA1c database file (one
# column per patient, one row per questionnaire/lab variable) and
# scores every complete patient using the exact same predict()
# pipeline as the single-patient form above.
# ============================================================

# Fallback row numbers (used only if a label is not found in column A).
BATCH_ROW = {
    "survey_date": 3,
    "birth_date": 5,
    "age_calc": 6,               # =DATEDIF(birth, survey, "Y")
    "sex": 7,                    # 'weiblich' / 'männlich' / 'divers'
    "height_m": 11,               # in meters
    "weight_kg": 12,
    "bmi_calc": 13,               # =weight / height^2
    "waist_cm": 14,               # Taillenumfang
    "bp_medicine": 18,            # Blutdruckmedikamente jemals verordnet?
    "high_blood_sugar": 19,       # Jemals zu hohe Blutzuckerwerte festgestellt?
    "leukocytes": 80,             # Leukozyten, 1/µL
    "mchc": 87,                   # g/dL
    "quick": 100,                 # %
    "aptt": 102,                  # sec
    "mean_platelet_volume": 83,   # mittleres Plättchenvolumen, fL
    "hba1c_mmol": 98,             # HbA1c in mmol/mol (reference value, not a model input)
    "hba1c_pct": 99,              # HbA1c in % (reference value, not a model input)
}

# Row labels in column A of the "Datentabelle" sheet. Rows are looked up by
# label (first row whose text starts with the label, case-insensitive), so
# the app keeps working when rows are inserted/removed in the template.
BATCH_LABEL_COL = 1
BATCH_ROW_LABELS = {
    "survey_date": "Datum der Befragung",
    "birth_date": "Geburtsdatum",
    "age_calc": "Alter",
    "sex": "Geschlecht",
    "height_m": "Körpergröße",
    "weight_kg": "Gewicht",
    "bmi_calc": "Body Mass Index (BMI)",
    "waist_cm": "Taillenumfang",
    "bp_medicine": "Wurden Ihnen jemals Medikamente gegen Bluthochdruck",
    "high_blood_sugar": "Wurden bei Ihnen jemals zu hohe Blutzuckerwerte",
    "leukocytes": "Leukozyten",
    "mchc": "MCHC",
    "quick": "Quick",
    "aptt": "aPTT",
    "mean_platelet_volume": "mittleres Plättchenvolumen",
    "hba1c_mmol": "HbA1c",
    "hba1c_pct": "HbA1c",
}

# Some labels occur twice (HbA1c in mmol/mol and in %). For those, the unit
# text in column G is used to pick the right row.
BATCH_UNIT_COL = 7
BATCH_ROW_UNITS = {
    "hba1c_mmol": "in mmol/mol",
    "hba1c_pct": "in %",
}
BATCH_STUDENT_ID_ROW = 2
BATCH_FIRST_PATIENT_COL = 8   # column H — column G holds the 'Hexxx' template label
BATCH_PLACEHOLDER_VALUES = {None, "", "bitte auswählen", "Hexxx", "keine Angabe notwendig"}
BATCH_YES_NO_MAP = {"ja": 2, "nein": 0}
BATCH_SEX_MODEL_MAP = {"weiblich": "Female", "männlich": "Male"}


def batch_resolve_rows(ws):
    """Map each variable to its row by matching the label in column A.
    Falls back to the hard-coded BATCH_ROW number if a label is not found.
    Returns (rows, notes) where notes lists any fallbacks used."""
    labels = {}
    for r in range(1, ws.max_row + 1):
        v = ws.cell(row=r, column=BATCH_LABEL_COL).value
        if isinstance(v, str):
            unit = ws.cell(row=r, column=BATCH_UNIT_COL).value
            labels[r] = (
                v.strip().lower(),
                unit.strip().lower() if isinstance(unit, str) else "",
            )

    rows, notes = {}, []
    for key, wanted in BATCH_ROW_LABELS.items():
        wanted_l = wanted.strip().lower()
        unit_l = BATCH_ROW_UNITS.get(key, "").lower()
        found = next(
            (
                r for r, (text, unit) in labels.items()
                if text.startswith(wanted_l) and (not unit_l or unit == unit_l)
            ),
            None,
        )
        if found is None:
            rows[key] = BATCH_ROW[key]
            notes.append(f"Label '{wanted}' not found; using fixed row {BATCH_ROW[key]}.")
        else:
            rows[key] = found
    return rows, notes


def batch_is_missing(value):
    if value is None:
        return True
    if isinstance(value, str) and value.strip() in BATCH_PLACEHOLDER_VALUES:
        return True
    return False


def batch_find_patient_columns(ws):
    cols = []
    for c in range(BATCH_FIRST_PATIENT_COL, ws.max_column + 1):
        sid = ws.cell(row=BATCH_STUDENT_ID_ROW, column=c).value
        if sid and str(sid).strip() not in BATCH_PLACEHOLDER_VALUES:
            cols.append((c, str(sid).strip()))
    return cols


def batch_extract_patient(ws, col, required_features, rows):
    """Pull one patient's column out of the Datentabelle sheet and
    translate it into the model's feature names. Only reads/validates
    fields in `required_features`. Returns (features_dict, sex_label, problems)."""

    problems = []

    def cell(row_key):
        return ws.cell(row=rows[row_key], column=col).value

    sex_raw = cell("sex")
    if batch_is_missing(sex_raw):
        problems.append("Sex ('Geschlecht') is missing.")
        sex_label = None
    else:
        sex_label = BATCH_SEX_MODEL_MAP.get(str(sex_raw).strip().lower())
        if sex_label is None:
            problems.append(
                f"Sex value '{sex_raw}' is not 'weiblich'/'männlich' — "
                "no matching sex-specific model."
            )

    features = {}

    if "Age" in required_features:
        age = cell("age_calc")
        if batch_is_missing(age) or not isinstance(age, (int, float)):
            birth = cell("birth_date")
            survey = cell("survey_date")
            if hasattr(birth, "year") and hasattr(survey, "year"):
                age = survey.year - birth.year - (
                    (survey.month, survey.day) < (birth.month, birth.day)
                )
            else:
                problems.append("Age could not be determined (missing birth/survey date).")
                age = None
        if isinstance(age, (int, float)) and age <= 0:
            problems.append("Age must be greater than 0.")
        features["Age"] = age

    if "BMI" in required_features:
        bmi = cell("bmi_calc")
        if batch_is_missing(bmi) or isinstance(bmi, str):
            weight = cell("weight_kg")
            height_m = cell("height_m")
            if (
                isinstance(weight, (int, float))
                and isinstance(height_m, (int, float))
                and weight > 0
                and height_m > 0
            ):
                bmi = weight / (height_m ** 2)
            else:
                problems.append("BMI could not be computed (missing/invalid weight or height).")
                bmi = None
        if isinstance(bmi, (int, float)) and bmi <= 0:
            problems.append("BMI must be greater than 0.")
        features["BMI"] = bmi

    numeric_fields = {
        "WaistCircumference": "waist_cm",
        "LEU": "leukocytes",
        "MCHC": "mchc",
        "QUICK": "quick",
        "APTT": "aptt",
        "MeanPlateletVolume": "mean_platelet_volume",
    }

    for feat_name, row_key in numeric_fields.items():
        if feat_name not in required_features:
            continue
        value = cell(row_key)
        if batch_is_missing(value) or not isinstance(value, (int, float)):
            problems.append(f"{field_label_no_unit(feat_name)} is missing or non-numeric.")
            features[feat_name] = None
        elif value <= 0:
            problems.append(f"{field_label_no_unit(feat_name)} must be greater than 0.")
            features[feat_name] = float(value)
        else:
            features[feat_name] = float(value)

    yes_no_fields = {
        "Previous High Blood Sugar Levels": "high_blood_sugar",
        "High Blood Pressure Medicine": "bp_medicine",
    }

    for feat_name, row_key in yes_no_fields.items():
        if feat_name not in required_features:
            continue
        value = cell(row_key)
        if batch_is_missing(value):
            problems.append(f"{field_label_no_unit(feat_name)} is missing.")
            features[feat_name] = None
        else:
            key = str(value).strip().lower()
            if key not in BATCH_YES_NO_MAP:
                problems.append(f"{field_label_no_unit(feat_name)} value '{value}' is not 'ja'/'nein'.")
                features[feat_name] = None
            else:
                features[feat_name] = BATCH_YES_NO_MAP[key]

    return features, sex_label, problems


def batch_source_values(ws, col, rows):
    """Return the source values from the uploaded patient column so the
    export contains an audit trail of what was supplied, not only the prediction."""
    labels = {
        "survey_date": "Source - Survey date",
        "birth_date": "Source - Birth date",
        "age_calc": "Source - Age (sheet)",
        "sex": "Source - Sex",
        "height_m": "Source - Height (m)",
        "weight_kg": "Source - Weight (kg)",
        "bmi_calc": "Source - BMI (sheet)",
        "waist_cm": "Source - Waist circumference (cm)",
        "bp_medicine": "Source - High blood pressure medicine",
        "high_blood_sugar": "Source - Previous high blood sugar levels",
        "leukocytes": "Source - Leukocytes (1/µL)",
        "mchc": "Source - MCHC (g/dL)",
        "quick": "Source - QUICK (%)",
        "aptt": "Source - APTT (sec)",
        "mean_platelet_volume": "Source - Mean platelet volume (fL)",
    }
    return {
        label: ws.cell(row=rows[row_key], column=col).value
        for row_key, label in labels.items()
    }


def run_batch(workbook_bytes, threshold):
    """Score every patient column found in the uploaded workbook.
    The returned table contains prediction outputs, exact model inputs,
    and the corresponding source values from the workbook."""

    wb = openpyxl.load_workbook(io.BytesIO(workbook_bytes), data_only=True)

    if "Datentabelle" not in wb.sheetnames:
        return None, "No 'Datentabelle' sheet found in the uploaded file."

    ws = wb["Datentabelle"]
    rows, row_notes = batch_resolve_rows(ws)
    patient_cols = batch_find_patient_columns(ws)

    if not patient_cols:
        return pd.DataFrame(), None

    artifacts = {}
    results = []

    for col, student_id in patient_cols:
        source_values = batch_source_values(ws, col, rows)
        sex_raw = ws.cell(row=rows["sex"], column=col).value

        # The sheet's HbA1c (%) cell is a formula (mmol/mol / 10.929 + 2.15),
        # which shows 2.15 when mmol/mol is empty. Treat that as "no HbA1c".
        hba1c_mmol = ws.cell(row=rows["hba1c_mmol"], column=col).value
        hba1c_pct = ws.cell(row=rows["hba1c_pct"], column=col).value
        if not isinstance(hba1c_mmol, (int, float)):
            hba1c_mmol = None
            hba1c_pct = None

        base_row = {
            "Student-ID": student_id,
            "Sex": "?",
            "Status": "Incomplete",
            "Probability": None,
            "Classification": None,
            "HbA1c (%)": hba1c_pct,
            "HbA1c (mmol/mol)": hba1c_mmol,
            "HbA1c category (ADA)": ada_category(hba1c_pct),
            "Prediction vs HbA1c": None,
            "Decision threshold": threshold,
            "Warnings": "",
            "Issues": "",
            **source_values,
        }

        if batch_is_missing(sex_raw):
            base_row["Issues"] = "Sex ('Geschlecht') is missing."
            results.append(base_row)
            continue

        sex_label = BATCH_SEX_MODEL_MAP.get(str(sex_raw).strip().lower())
        if sex_label is None:
            base_row["Issues"] = (
                f"Sex value '{sex_raw}' is not 'weiblich'/'männlich' — "
                "no matching sex-specific model."
            )
            results.append(base_row)
            continue

        base_row["Sex"] = sex_label
        model_path = MODEL_PATHS[sex_label]
        if not os.path.exists(model_path):
            base_row["Issues"] = f"Model file not found: {model_path}"
            results.append(base_row)
            continue

        if sex_label not in artifacts:
            artifacts[sex_label] = load_artifact(model_path)
        artifact = artifacts[sex_label]
        required_features = set(artifact["feature_names"])

        features, _, problems = batch_extract_patient(ws, col, required_features, rows)

        # Preserve the exact values that are passed to the model.
        for feat in artifact["feature_names"]:
            base_row[f"Model input - {feat}"] = features.get(feat)

        warnings = list(row_notes)
        for feat, value in features.items():
            stats = artifact["feature_stats"].get(feat, {})
            if stats.get("type") == "numeric" and isinstance(value, (int, float)):
                minimum = float(stats["min"])
                maximum = float(stats["max"])
                if value < minimum or value > maximum:
                    warnings.append(
                        f"{field_label_no_unit(feat)}={value:g} is outside training range "
                        f"({minimum:.2f}–{maximum:.2f})"
                    )

        base_row["Warnings"] = "; ".join(warnings)
        base_row["Issues"] = "; ".join(problems)
        base_row["Status"] = "OK" if not problems else "Incomplete"

        if base_row["Status"] == "OK":
            X_row = pd.DataFrame([features])[artifact["feature_names"]]
            probability = predict(artifact, X_row)
            base_row["Probability"] = round(probability, 6)
            base_row["Classification"] = (
                "Pre-diabetes / Diabetes risk"
                if probability >= threshold else "Normal"
            )
            base_row["Prediction vs HbA1c"] = prediction_outcome(
                base_row["Classification"], hba1c_pct
            )

        results.append(base_row)

    return pd.DataFrame(results), None


# ADA reference standard (HbA1c): normal < 5.7 %, prediabetes 5.7-6.4 %,
# diabetes >= 6.5 %. The model predicts the combined class Pre-DM / DM,
# so the reference positive is HbA1c >= 5.7 %.
ADA_PREDIABETES_PCT = 5.7
ADA_DIABETES_PCT = 6.5
POSITIVE_LABEL = "Pre-diabetes / Diabetes risk"


def ada_category(hba1c_pct):
    if not isinstance(hba1c_pct, (int, float)) or pd.isna(hba1c_pct):
        return None
    value = round(float(hba1c_pct), 2)
    if value >= ADA_DIABETES_PCT:
        return "Diabetes (>=6.5%)"
    if value >= ADA_PREDIABETES_PCT:
        return "Prediabetes (5.7-6.4%)"
    return "Normal (<5.7%)"


def prediction_outcome(classification, hba1c_pct):
    """TP / TN / FP / FN of the model classification against the ADA
    HbA1c reference. None if either side is unavailable."""
    category = ada_category(hba1c_pct)
    if category is None or classification is None:
        return None
    predicted_pos = classification == POSITIVE_LABEL
    actual_pos = not category.startswith("Normal")
    if predicted_pos and actual_pos:
        return "True positive"
    if not predicted_pos and not actual_pos:
        return "True negative"
    if predicted_pos and not actual_pos:
        return "False positive"
    return "False negative"


def _auc_from_ranks(prob, label):
    """ROC AUC via the rank-sum (Mann-Whitney) formula; ties get the
    average rank. Returns None if one class is missing."""
    prob = pd.Series(prob).reset_index(drop=True)
    label = pd.Series(label).reset_index(drop=True).astype(bool)
    n_pos = int(label.sum())
    n_neg = int((~label).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = prob.rank(method="average")
    return float((ranks[label].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def continuous_performance(df, n_boot=2000, seed=42):
    """Threshold-independent performance: ROC AUC of the model probability
    against HbA1c >= 5.7 %, and Spearman correlation of the probability
    with HbA1c (%) as a continuous value."""
    sub = df[["Probability", "HbA1c (%)"]].apply(pd.to_numeric, errors="coerce").dropna()
    n = len(sub)
    out = {
        "AUC evaluated patients (n)": n,
        "AUC (probability vs HbA1c >= 5.7%)": None,
        "AUC 95% CI (bootstrap)": None,
        "Spearman rho (probability vs HbA1c %)": None,
    }
    if n < 3:
        return out

    label = sub["HbA1c (%)"].round(2) >= ADA_PREDIABETES_PCT
    auc = _auc_from_ranks(sub["Probability"], label)
    if auc is not None:
        out["AUC (probability vs HbA1c >= 5.7%)"] = round(auc, 3)

        rng = np.random.default_rng(seed)
        probs = sub["Probability"].to_numpy()
        labs = label.to_numpy()
        aucs = []
        for _ in range(n_boot):
            idx = rng.integers(0, n, n)
            a = _auc_from_ranks(probs[idx], labs[idx])
            if a is not None:
                aucs.append(a)
        if len(aucs) > 100:
            lo, hi = np.percentile(aucs, [2.5, 97.5])
            out["AUC 95% CI (bootstrap)"] = f"{lo:.3f} - {hi:.3f}"

    rho = sub["Probability"].rank().corr(sub["HbA1c (%)"].rank())
    if pd.notna(rho):
        out["Spearman rho (probability vs HbA1c %)"] = round(float(rho), 3)
    return out


def performance_summary(df):
    """Confusion matrix and basic metrics for the rows that have both a
    prediction and an HbA1c reference value."""
    counts = df["Prediction vs HbA1c"].value_counts()
    tp = int(counts.get("True positive", 0))
    tn = int(counts.get("True negative", 0))
    fp = int(counts.get("False positive", 0))
    fn = int(counts.get("False negative", 0))
    n = tp + tn + fp + fn

    def ratio(num, den):
        return round(num / den, 4) if den else None

    summary = {
        "Evaluated patients (prediction + HbA1c)": n,
        "True positive": tp,
        "True negative": tn,
        "False positive": fp,
        "False negative": fn,
        "Accuracy": ratio(tp + tn, n),
        "Sensitivity (recall)": ratio(tp, tp + fn),
        "Specificity": ratio(tn, tn + fp),
        "PPV (precision)": ratio(tp, tp + fp),
        "NPV": ratio(tn, tn + fn),
    }
    summary.update(continuous_performance(df))
    return summary


def to_excel_bytes(df, sheet_name="Validation data", summary=None):
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name=sheet_name, index=False)
        ws = writer.book[sheet_name]
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions
        if summary:
            pd.DataFrame(
                {"Metric": list(summary.keys()), "Value": list(summary.values())}
            ).to_excel(writer, sheet_name="Performance vs HbA1c", index=False)
            writer.book["Performance vs HbA1c"].column_dimensions["A"].width = 42
    return buffer.getvalue()


def make_single_patient_record(record_id, sex, artifact, X_row, probability, threshold):
    """Create one audit-friendly export row containing the exact model inputs
    and prediction output for a manually entered patient."""
    classification = (
        "Pre-diabetes / Diabetes risk" if probability >= threshold else "Normal"
    )
    record = {
        "Record ID": record_id,
        "Timestamp (UTC)": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "Sex": sex,
        "Decision threshold": threshold,
        "Probability": round(float(probability), 6),
        "Classification": classification,
    }

    # Keep raw height/weight as entered when BMI is derived from them.
    if "BMI" in artifact["feature_names"]:
        weight, _ = parse_locale_number(st.session_state.get(f"{sex}_weight", ""))
        height, _ = parse_locale_number(st.session_state.get(f"{sex}_height", ""))
        record["Entered - Weight (kg)"] = weight
        record["Entered - Height (cm)"] = height

    for feat in artifact["feature_names"]:
        value = X_row.iloc[0][feat]
        record[f"Model input - {feat}"] = value
        labels = FEATURE_INFO.get(feat, {}).get("categorical_labels", {})
        if labels:
            record[f"Entered label - {feat}"] = labels.get(value, labels.get(int(value), value))

    return record


def render_batch_tab():

    st.markdown(
        '<div class="section-heading">Upload patient database</div>',
        unsafe_allow_html=True,
    )

    st.caption(
        "Upload the HbA1c database Excel file (\u201cDatentabelle\u201d sheet). "
        "Each patient column is scored with the same sex-specific model "
        "used in the single-patient form."
    )

    threshold = st.slider(
        "Decision threshold",
        min_value=0.0,
        max_value=1.0,
        value=0.50,
        step=0.01,
        key="batch_threshold",
        help=(
            "Probability threshold used to convert each patient's "
            "model probability into a binary classification."
        ),
    )

    uploaded = st.file_uploader(
        "Excel database (.xlsx)",
        type=["xlsx"],
        key="batch_uploader",
    )

    if uploaded is None:
        return

    results_df, error = run_batch(uploaded.getvalue(), threshold)

    if error:
        st.error(error)
        return

    if results_df.empty:
        st.warning("No patient columns were found in the uploaded file.")
        return

    ok_count = int((results_df["Status"] == "OK").sum())
    total = len(results_df)

    summary = performance_summary(results_df)

    st.write("")
    c1, c2 = st.columns(2)
    with c1:
        st.metric("Patients scored", f"{ok_count} / {total}")
    with c2:
        if ok_count:
            flagged = int(
                (results_df["Classification"] == "Pre-diabetes / Diabetes risk").sum()
            )
            st.metric("Above threshold", flagged)

    if summary["Evaluated patients (prediction + HbA1c)"]:
        st.write("")
        st.markdown(
            '<div class="section-heading">Prediction vs HbA1c (ADA: &ge; 5.7 % = Pre-DM/DM)</div>',
            unsafe_allow_html=True,
        )
        m1, m2, m3, m4, m5 = st.columns(5)

        def fmt(v):
            return "n/a" if v is None else f"{v:.1%}"

        m1.metric("Accuracy", fmt(summary["Accuracy"]))
        m2.metric("Sensitivity", fmt(summary["Sensitivity (recall)"]))
        m3.metric("Specificity", fmt(summary["Specificity"]))
        m4.metric("False positives", summary["False positive"])
        m5.metric("False negatives", summary["False negative"])
        a1, a2, a3 = st.columns(3)
        auc_val = summary["AUC (probability vs HbA1c >= 5.7%)"]
        rho_val = summary["Spearman rho (probability vs HbA1c %)"]
        a1.metric("AUC (HbA1c \u2265 5.7%)", "n/a" if auc_val is None else f"{auc_val:.3f}")
        a2.metric("AUC 95% CI", summary["AUC 95% CI (bootstrap)"] or "n/a")
        a3.metric("Spearman \u03c1 (prob. vs HbA1c %)", "n/a" if rho_val is None else f"{rho_val:.2f}")
        st.caption(
            "AUC and \u03c1 do not depend on the decision threshold. "
            "CI from 2000 bootstrap resamples; with few patients it will be wide."
        )
        st.caption(
            f"TP {summary['True positive']} \u00b7 TN {summary['True negative']} \u00b7 "
            f"FP {summary['False positive']} \u00b7 FN {summary['False negative']} "
            f"(n = {summary['Evaluated patients (prediction + HbA1c)']}, "
            "patients with both a prediction and an HbA1c value)."
        )

    st.write("")
    summary_columns = [
        "Student-ID", "Sex", "Status", "Probability", "Classification",
        "HbA1c (%)", "HbA1c (mmol/mol)", "HbA1c category (ADA)",
        "Prediction vs HbA1c", "Warnings", "Issues",
    ]
    st.dataframe(
        results_df[[c for c in summary_columns if c in results_df.columns]],
        hide_index=True,
        use_container_width=True,
    )

    incomplete = total - ok_count
    if incomplete:
        st.caption(
            f"{incomplete} patient column(s) were skipped — see the "
            "“Issues” column for what's missing or unreadable."
        )

    st.caption(
        "The downloaded workbook includes the prediction summary, the original "
        "source values, and the exact values passed to the model."
    )

    st.download_button(
        "Download validation data + predictions (.xlsx)",
        data=to_excel_bytes(results_df, summary=summary),
        file_name="validation_predictions_with_inputs.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        type="primary",
    )


# ============================================================
# VALIDATION HELPERS
#
# Plain st.number_input silently clamps out-of-range typed values to
# min_value/max_value instead of telling the user why (e.g. a height
# of 1.70 would quietly become 100.0). To catch and explain entry
# errors instead, numeric fields below are collected as free text and
# validated explicitly: this also lets us accept both English (.) and
# German (,) decimal separators, and flag likely unit-confusion (e.g.
# height typed in meters instead of centimeters) with a clear message
# rather than a silent, wrong number.
# ============================================================

def parse_locale_number(raw):
    """Parse a user-typed number, accepting both '.' and ',' as the
    decimal separator. Returns (value, error_message); error_message
    is None on success."""
    if raw is None:
        return None, "This field is required."

    s = str(raw).strip()
    if s == "":
        return None, "This field is required."

    s = s.replace(" ", "")
    has_comma = "," in s
    has_dot = "." in s

    if has_comma and has_dot:
        # Two separators present: the LAST one is the decimal
        # separator, the earlier one is a thousands separator.
        # "1.234,56" (German) -> 1234.56 | "1,234.56" (English) -> 1234.56
        if s.rfind(",") > s.rfind("."):
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(",", "")
    elif has_comma:
        # Only a comma present -> treat as a decimal separator (German style)
        s = s.replace(",", ".")
    # else: only a dot, or no separator -> already a valid float string

    try:
        value = float(s)
    except ValueError:
        return None, (
            f'Could not read "{raw}" as a number. '
            f"Use digits and a decimal point or comma, e.g. 72.5 or 72,5."
        )

    return value, None


def validate_positive(value, label, unit=""):
    """Reject zero/negative values, which are never physiologically
    valid for the fields this app collects."""
    if value <= 0:
        unit_str = f" {unit}" if unit else ""
        return f"{label} must be greater than 0{unit_str}."
    return None


def validate_height_cm(value):
    """Flag values that look like they were entered in meters
    (e.g. 1.70) rather than centimeters (170)."""
    err = validate_positive(value, "Height", "cm")
    if err:
        return err
    if value < 10:
        return (
            f"This looks like it may be in meters ({value:g}). "
            f"Please enter height in centimeters, e.g. 170."
        )
    return None


# ============================================================
# INPUT COMPONENTS
# ============================================================

def numeric_input(feat, stats, sex, errors):

    minimum = float(stats["min"])
    maximum = float(stats["max"])
    median = float(stats["median"])
    label = field_label(feat)

    raw = st.text_input(
        label,
        value="",
        placeholder="Enter value",
        help=(
            f"Required. Observed training range: "
            f"{minimum:.2f} to {maximum:.2f}. "
            f"Training median: {median:.2f}."
        ),
        key=f"{sex}_{feat}",
    )

    value, err = parse_locale_number(raw)
    if err is None:
        err = validate_positive(value, field_label_no_unit(feat))

    if err:
        st.error(err)
        errors.append(f"{label}: {err}")
        return None

    if value < minimum or value > maximum:
        st.warning(
            f"{value:g} is outside the observed training range "
            f"({minimum:.2f} to {maximum:.2f}). Double-check this value. "
            f"The value will still be used if it is correct."
        )

    return value


def categorical_input(feat, stats, sex, errors):

    info = FEATURE_INFO.get(feat, {})

    raw_options = stats["values"]

    labels = info.get(
        "categorical_labels",
        {}
    )

    display_options = [
        str(labels.get(value, value))
        for value in raw_options
    ]

    placeholder = "— Select —"
    choice = st.selectbox(
        field_label(feat),
        [placeholder] + display_options,
        index=0,
        key=f"{sex}_{feat}",
    )

    if choice == placeholder:
        err = "Please make an explicit selection."
        st.error(err)
        errors.append(f"{field_label(feat)}: {err}")
        return None

    return raw_options[
        display_options.index(choice)
    ]


def bmi_input(feat, stats, sex, errors):

    st.html(
        """
        <div style="
            font-size:0.88rem;
            font-weight:600;
            color:#334155;
            margin-bottom:8px;
        ">
        BMI
        </div>
        """
    )

    c1, c2 = st.columns(2)

    with c1:
        weight_raw = st.text_input(
            "Weight (kg)",
            value="",
            placeholder="Enter weight",
            key=f"{sex}_weight",
        )
        weight_kg, w_err = parse_locale_number(weight_raw)
        if w_err is None:
            w_err = validate_positive(weight_kg, "Weight", "kg")
        if w_err:
            st.error(w_err)
            errors.append(f"Weight: {w_err}")

    with c2:
        height_raw = st.text_input(
            "Height (cm)",
            value="",
            placeholder="Enter height",
            key=f"{sex}_height",
        )
        height_cm, h_err = parse_locale_number(height_raw)
        if h_err is None:
            h_err = validate_height_cm(height_cm)
        if h_err:
            st.error(h_err)
            errors.append(f"Height: {h_err}")

    if w_err or h_err:
        st.caption("Fix the value(s) above to calculate BMI.")
        return None

    bmi = weight_kg / (
        (height_cm / 100) ** 2
    )

    c1, c2 = st.columns([1, 1.5])

    with c1:
        st.metric(
            "Calculated BMI",
            f"{bmi:.1f} kg/m\u00b2",
        )

    with c2:
        st.caption(
            "Training range: "
            f"{stats['min']:.1f} to "
            f"{stats['max']:.1f} kg/m\u00b2"
        )
        if bmi < stats["min"] or bmi > stats["max"]:
            st.warning(
                f"Calculated BMI ({bmi:.1f}) is outside the observed "
                f"training range. Double-check weight and height. "
                f"The BMI will still be used if the measurements are correct."
            )

    return bmi


def render_feature(feat, artifact, sex, errors):

    stats = artifact["feature_stats"][feat]
    info = FEATURE_INFO.get(feat, {})

    if info.get("computed_from_weight_height"):
        return bmi_input(
            feat,
            stats,
            sex,
            errors
        )

    if stats["type"] == "numeric":
        return numeric_input(
            feat,
            stats,
            sex,
            errors
        )

    return categorical_input(
        feat,
        stats,
        sex,
        errors
    )


def get_feature_groups(artifact):

    groups = {
        "Anthropometrics": [],
        "Laboratory values": [],
        "Medical history": [],
        "Other": [],
    }

    for feat in artifact["feature_names"]:

        group = FEATURE_INFO.get(
            feat,
            {}
        ).get(
            "group",
            "Other"
        )

        groups.setdefault(group, [])
        groups[group].append(feat)

    return groups


def build_input_row(artifact, sex):

    values = {}
    errors = []

    groups = get_feature_groups(artifact)

    descriptions = {
        "Anthropometrics":
            "Basic demographic and anthropometric measurements.",

        "Laboratory values":
            "Routine laboratory parameters used by this model.",

        "Medical history":
            "Relevant questionnaire and medication information.",

        "Other":
            "Additional model variables.",
    }

    for group_name, features in groups.items():

        if not features:
            continue

        st.markdown(
            f'<div class="section-heading">{group_name}</div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            f'<div class="section-description">'
            f'{descriptions[group_name]}'
            f'</div>',
            unsafe_allow_html=True,
        )

        # BMI receives full width because it contains
        # weight + height internally.
        regular_features = [
            f for f in features
            if not FEATURE_INFO.get(
                f, {}
            ).get(
                "computed_from_weight_height"
            )
        ]

        bmi_features = [
            f for f in features
            if FEATURE_INFO.get(
                f, {}
            ).get(
                "computed_from_weight_height"
            )
        ]

        # Regular features in two columns
        for i in range(
            0,
            len(regular_features),
            2
        ):

            cols = st.columns(2)

            pair = regular_features[
                i:i + 2
            ]

            for column, feat in zip(
                cols,
                pair
            ):
                with column:
                    values[feat] = (
                        render_feature(
                            feat,
                            artifact,
                            sex,
                            errors
                        )
                    )

        # BMI / calculated features
        for feat in bmi_features:
            values[feat] = render_feature(
                feat,
                artifact,
                sex,
                errors
            )

        st.markdown(
            '<div class="soft-divider"></div>',
            unsafe_allow_html=True,
        )

    row = pd.DataFrame(
        [values]
    )[artifact["feature_names"]]

    return row, errors


# ============================================================
# RESULT DISPLAY
# ============================================================

def render_result(
    probability,
    threshold
):

    probability_pct = probability * 100
    threshold_pct = threshold * 100

    above_threshold = (
        probability >= threshold
    )

    if above_threshold:
        classification = (
            "Pre-diabetes / Diabetes risk"
        )
        badge_class = "status-above"
        badge_text = (
            "Above decision threshold"
        )
    else:
        classification = "Normal"
        badge_class = "status-below"
        badge_text = (
            "Below decision threshold"
        )

    st.html(
        f"""
        <div class="result-card">

            <div class="result-label">
                Predicted probability of Pre-/DM
            </div>

            <div class="result-probability">
                {probability_pct:.1f}%
            </div>

            <div class="result-classification">
                Classification:
                <strong>{classification}</strong>
            </div>

            <div class="{badge_class}">
                {badge_text}
            </div>

            <div class="result-note">
                Decision threshold:
                {threshold_pct:.0f}%.
                This output represents model prediction
                only and should not be interpreted as a
                clinical diagnosis.
            </div>

        </div>
        """
    )

    st.progress(
        min(
            max(probability, 0.0),
            1.0
        )
    )


# ============================================================
# MAIN APP
# ============================================================

def render_single_patient_tab():

    if "single_validation_records" not in st.session_state:
        st.session_state["single_validation_records"] = []

    # --------------------------------------------------------
    # Sex selection
    # --------------------------------------------------------

    st.html("""
    <div class="step-label">Step 1</div>
    <div class="section-title">Patient sex</div>
    <div class="section-subtitle">
        Select the appropriate sex-stratified model.
    </div>
    """)

    sex = st.segmented_control(
        "Patient sex",
        options=["Female", "Male"],
        default=None,
        selection_mode="single",
        label_visibility="collapsed",
        width="stretch",
    )

    if sex is None:
        st.info("Select patient sex to load the corresponding validation form.")
        return

    model_path = MODEL_PATHS[sex]

    if not os.path.exists(model_path):

        st.error(
            f"Model file not found: {model_path}\n\n"
            "Place both model files next to this script "
            "or set the MODEL_DIR environment variable."
        )

        return

    artifact = load_artifact(
        model_path
    )

    record_id = st.text_input(
        "Validation record ID (optional)",
        value="",
        placeholder="e.g. study/patient code — do not enter a patient name",
        help=(
            "Optional pseudonymized identifier used to match the downloaded "
            "prediction record to the validation case."
        ),
        key=f"{sex}_record_id",
    )

    st.markdown(
        '<div class="soft-divider"></div>',
        unsafe_allow_html=True,
    )

    # --------------------------------------------------------
    # Main layout
    # --------------------------------------------------------

    left, right = st.columns(
        [2.2, 1],
        gap="large"
    )

    # ========================================================
    # LEFT: PATIENT DATA
    # ========================================================

    with left:

        st.markdown(
            '<div class="section-heading">'
            '2. Enter patient data'
            '</div>',
            unsafe_allow_html=True,
        )

        st.caption(
            f"This {sex.lower()} model uses "
            f"{len(artifact['feature_names'])} variables."
        )

        st.write("")

        X_row, input_errors = build_input_row(
            artifact,
            sex
        )

    # ========================================================
    # RIGHT: SETTINGS
    # ========================================================

    with right:

        with st.container(
            border=True
        ):

            st.markdown(
                "### Prediction settings"
            )

            threshold = st.slider(
                "Decision threshold",
                min_value=0.0,
                max_value=1.0,
                value=0.50,
                step=0.01,
                help=(
                    "Probability threshold used to "
                    "convert the model probability "
                    "into a binary classification."
                ),
            )

            st.caption(
                f"Current threshold: "
                f"{threshold * 100:.0f}%"
            )

        st.write("")

        with st.container(
            border=True
        ):

            st.markdown(
                "### Active model"
            )

            st.metric(
                "Sex stratum",
                artifact["sex_stratum"],
            )

            st.metric(
                "Features",
                len(
                    artifact[
                        "feature_names"
                    ]
                ),
            )

            st.metric(
                "Tuning CV AUC",
                f"{artifact['cv_auc_mean']:.3f}",
            )

            with st.expander(
                "Model details"
            ):

                st.write(
                    "**Features used**"
                )

                for feature in (
                    artifact[
                        "feature_names"
                    ]
                ):
                    st.write(
                        f"\u2022 {field_label(feature)}"
                    )

                st.caption(
                    "The displayed CV AUC is the "
                    "tuning-time 5-fold CV estimate "
                    "of the deployment model. "
                    "Use the isolated nested-CV "
                    "results for reporting model "
                    "generalization performance."
                )

    # --------------------------------------------------------
    # Prediction button
    # --------------------------------------------------------

    st.write("")

    st.markdown(
        '<div class="section-heading">'
        '3. Generate prediction'
        '</div>',
        unsafe_allow_html=True,
    )

    st.caption(
        "The entered values will be processed using "
        "the same preprocessing objects stored with the model."
    )

    if input_errors:
        st.error(
            "Fix the highlighted field(s) above before calculating:\n\n"
            + "\n".join(f"- {e}" for e in input_errors)
        )

    predict_clicked = st.button(
        "Calculate glycemic risk",
        type="primary",
        use_container_width=True,
        disabled=bool(input_errors),
    )

    # --------------------------------------------------------
    # Result
    # --------------------------------------------------------

    if predict_clicked and not input_errors:

        probability = predict(
            artifact,
            X_row
        )

        st.write("")

        st.markdown(
            '<div class="section-heading">'
            'Prediction result'
            '</div>',
            unsafe_allow_html=True,
        )

        render_result(
            probability,
            threshold
        )

        auto_id = f"Record {len(st.session_state['single_validation_records']) + 1}"
        export_record = make_single_patient_record(
            record_id.strip() or auto_id,
            sex,
            artifact,
            X_row,
            probability,
            threshold,
        )
        st.session_state["single_validation_records"].append(export_record)

        current_record_df = pd.DataFrame([export_record])
        safe_record_id = "".join(
            ch if ch.isalnum() or ch in ("-", "_") else "_"
            for ch in export_record["Record ID"]
        ).strip("_") or "record"
        st.download_button(
            "Download this patient record (.xlsx)",
            data=to_excel_bytes(current_record_df),
            file_name=f"glycemic_validation_{safe_record_id}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )

        with st.expander(
            "View input values used for prediction"
        ):

            input_display = (
                X_row
                .T
                .reset_index()
            )

            input_display.columns = [
                "Feature",
                "Value"
            ]

            input_display[
                "Feature"
            ] = input_display[
                "Feature"
            ].map(
                lambda x:
                FEATURE_INFO.get(
                    x,
                    {}
                ).get(
                    "label",
                    x
                )
            )

            st.dataframe(
                input_display,
                hide_index=True,
                use_container_width=True,
            )

    if st.session_state["single_validation_records"]:
        st.write("")
        st.markdown(
            '<div class="section-heading">Saved validation records in this session</div>',
            unsafe_allow_html=True,
        )
        session_df = pd.DataFrame(st.session_state["single_validation_records"])
        session_summary = [
            c for c in [
                "Record ID", "Sex", "Probability", "Classification",
                "Decision threshold", "Timestamp (UTC)",
            ] if c in session_df.columns
        ]
        st.dataframe(
            session_df[session_summary],
            hide_index=True,
            use_container_width=True,
        )
        st.caption(
            "These records are kept only in the current Streamlit session. "
            "Download the Excel file before closing or refreshing the session."
        )
        c_download, c_clear = st.columns([3, 1])
        with c_download:
            st.download_button(
                "Download all session records (.xlsx)",
                data=to_excel_bytes(session_df),
                file_name="glycemic_validation_session.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                type="primary",
                use_container_width=True,
            )
        with c_clear:
            if st.button("Clear session records", use_container_width=True):
                st.session_state["single_validation_records"] = []
                st.rerun()


def main():

    # --------------------------------------------------------
    # Header
    # --------------------------------------------------------

    st.html("""
    <div class="app-header">

        <div class="header-top">
            <div>
                <div class="app-title">
                    Glycemic Risk Screening
                </div>

                <div class="app-subtitle">
                    Sex-specific machine-learning screening for
                    prediabetes and diabetes risk in trauma patients
                </div>
            </div>

            <div class="research-badge">
                RESEARCH USE ONLY
            </div>
        </div>

        <div class="disclaimer">
            <span class="disclaimer-dot"></span>
            Internal validation tool \u00b7 Not a clinical diagnostic device \u00b7
            Model predictions do not replace HbA1c testing or clinical assessment
        </div>

    </div>
    """)

    tab_single, tab_batch = st.tabs(
        ["\U0001f9cd Single patient", "\U0001f4cb Batch upload (Excel)"]
    )

    with tab_single:
        render_single_patient_tab()

    with tab_batch:
        render_batch_tab()


if __name__ == "__main__":
    main()
