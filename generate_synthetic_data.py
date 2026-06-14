# ============================================================
# Synthetic Acne Skincare Data Generator (Simplified)
# Features: severity, skin_type, age_group, budget, lesion_count
# ============================================================

import numpy as np
import pandas as pd
import random
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report

random.seed(42)
np.random.seed(42)

# ============================================================
# PRODUCT MAP  (severity x skin_type → specific products)
# ============================================================

PRODUCTS = {
    ("clear", "oily"):           {"cleanser": "CeraVe Foaming Facial Cleanser",               "moisturizer": "Neutrogena Hydro Boost Water Gel",        "treatment": "None",                                          "spf": "Biore UV Aqua Rich SPF 50",             "routine_label": "Basic skincare"},
    ("clear", "dry"):            {"cleanser": "CeraVe Hydrating Cleanser",                    "moisturizer": "Vanicream Moisturizing Skin Cream",        "treatment": "None",                                          "spf": "EltaMD UV Clear SPF 46",                "routine_label": "Basic skincare"},
    ("clear", "combination"):    {"cleanser": "Cetaphil Daily Facial Cleanser",                "moisturizer": "Clinique Dramatically Different Gel",      "treatment": "None",                                          "spf": "Supergoop Unseen Sunscreen SPF 40",     "routine_label": "Basic skincare"},
    ("clear", "normal"):         {"cleanser": "La Roche-Posay Toleriane Hydrating Cleanser",  "moisturizer": "Cetaphil Moisturizing Lotion",             "treatment": "None",                                          "spf": "Isntree Hyaluronic Acid Sun Gel SPF 50","routine_label": "Basic skincare"},

    ("mild", "oily"):            {"cleanser": "La Roche-Posay Effaclar Gel Cleanser",         "moisturizer": "Neutrogena Oil-Free Moisture",             "treatment": "COSRX BHA Blackhead Power Liquid",              "spf": "Biore UV Aqua Rich SPF 50",             "routine_label": "Basic + BHA"},
    ("mild", "dry"):             {"cleanser": "CeraVe Hydrating Cleanser",                    "moisturizer": "First Aid Beauty Ultra Repair Cream",      "treatment": "Paula's Choice BHA 2% (2x/week only)",          "spf": "EltaMD UV Clear SPF 46",                "routine_label": "Basic + gentle BHA"},
    ("mild", "combination"):     {"cleanser": "Cetaphil Daily Facial Cleanser",                "moisturizer": "Clinique Dramatically Different Gel",      "treatment": "The Ordinary Niacinamide 10%",                  "spf": "Supergoop Unseen Sunscreen SPF 40",     "routine_label": "Basic + niacinamide"},
    ("mild", "normal"):          {"cleanser": "Cetaphil Gentle Skin Cleanser",                 "moisturizer": "CeraVe Daily Moisturizing Lotion",         "treatment": "The Ordinary Salicylic Acid 2%",                "spf": "Isntree Hyaluronic Acid Sun Gel SPF 50","routine_label": "Basic + spot treatment"},

    ("moderate", "oily"):        {"cleanser": "Paula's Choice Pore-Normalizing Cleanser",     "moisturizer": "The Ordinary Natural Moisturizing Factors","treatment": "Paula's Choice BHA 2% + Differin 0.1%",        "spf": "Biore UV Aqua Rich SPF 50",             "routine_label": "Active skincare"},
    ("moderate", "dry"):         {"cleanser": "CeraVe Hydrating Cleanser",                    "moisturizer": "Vanicream Moisturizing Skin Cream",        "treatment": "Azelaic Acid 10% (The Inkey List)",             "spf": "EltaMD UV Elements SPF 44",             "routine_label": "Active skincare (gentle)"},
    ("moderate", "combination"): {"cleanser": "La Roche-Posay Toleriane Hydrating Cleanser",  "moisturizer": "Belif The True Cream Aqua Bomb",           "treatment": "COSRX AHA/BHA Clarifying Treatment Toner",      "spf": "Isntree Hyaluronic Acid Sun Gel SPF 50","routine_label": "Active skincare"},
    ("moderate", "normal"):      {"cleanser": "Cetaphil Daily Facial Cleanser",                "moisturizer": "CeraVe PM Facial Moisturizing Lotion",     "treatment": "The Ordinary Granactive Retinoid 2%",           "spf": "Supergoop Unseen Sunscreen SPF 40",     "routine_label": "Active skincare"},

    ("severe", "oily"):          {"cleanser": "La Roche-Posay Effaclar Purifying Foaming Gel","moisturizer": "CeraVe PM Facial Moisturizing Lotion",     "treatment": "Prescription tretinoin + clindamycin (see derm)","spf": "EltaMD UV Clear SPF 46 (mineral)",     "routine_label": "Active + derm referral"},
    ("severe", "dry"):           {"cleanser": "La Roche-Posay Toleriane Foaming Cleanser",    "moisturizer": "Vanicream Moisturizing Skin Cream",        "treatment": "Prescription tretinoin low-dose (see derm)",    "spf": "EltaMD UV Elements SPF 44 (mineral)",  "routine_label": "Active + derm referral"},
    ("severe", "combination"):   {"cleanser": "La Roche-Posay Toleriane Foaming Cleanser",    "moisturizer": "CeraVe PM Facial Moisturizing Lotion",     "treatment": "Prescription isotretinoin evaluation (derm)",   "spf": "EltaMD UV Clear SPF 46 (mineral)",     "routine_label": "Active + derm referral"},
    ("severe", "normal"):        {"cleanser": "Cetaphil Gentle Skin Cleanser",                 "moisturizer": "CeraVe Daily Moisturizing Lotion",         "treatment": "Prescription tretinoin + benzoyl peroxide (derm)","spf": "EltaMD UV Clear SPF 46 (mineral)",   "routine_label": "Active + derm referral"},
}

# ============================================================
# SAMPLING WEIGHTS
# ============================================================

SEVERITY_BY_SKIN = {
    "oily":        [0.10, 0.30, 0.35, 0.25],
    "dry":         [0.30, 0.35, 0.25, 0.10],
    "combination": [0.20, 0.35, 0.30, 0.15],
    "normal":      [0.35, 0.35, 0.20, 0.10],
}

LESION_RANGES = {
    "clear":    (0,  0),
    "mild":     (1,  7),
    "moderate": (8,  19),
    "severe":   (20, 40),
}

# ============================================================
# ROW GENERATOR
# ============================================================

def generate_row(row_id):
    age_group = random.choices(
        ["teen", "young_adult", "adult"],
        weights=[0.30, 0.40, 0.30]
    )[0]

    skin_type = random.choices(
        ["oily", "dry", "combination", "normal"],
        weights=[0.30, 0.20, 0.30, 0.20]
    )[0]

    severity = random.choices(
        ["clear", "mild", "moderate", "severe"],
        weights=SEVERITY_BY_SKIN[skin_type]
    )[0]

    lo, hi       = LESION_RANGES[severity]
    lesion_count = random.randint(lo, hi)

    budget = random.choices(
        ["low", "mid", "high"],
        weights=[0.35, 0.40, 0.25]
    )[0]

    products = PRODUCTS[(severity, skin_type)]

    return {
        "id":            row_id,
        "age_group":     age_group,
        "skin_type":     skin_type,
        "budget":        budget,
        "lesion_count":  lesion_count,
        "severity":      severity,
        "cleanser":      products["cleanser"],
        "moisturizer":   products["moisturizer"],
        "treatment":     products["treatment"],
        "spf":           products["spf"],
        "routine_label": products["routine_label"],
    }

# ============================================================
# GENERATE DATASET
# ============================================================

def generate_dataset(n=1000, output_path="acne_synthetic_data.csv"):
    rows = [generate_row(i + 1) for i in range(n)]
    df   = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)

    print(f"[SAVED] {n} rows -> {output_path}\n")
    print("=== Severity Distribution ===")
    print(df["severity"].value_counts())
    print("\n=== Routine Label Distribution ===")
    print(df["routine_label"].value_counts())

    return df

# ============================================================
# TRAIN RANDOM FOREST
# ============================================================

FEATURE_COLS = ["severity", "skin_type", "age_group", "budget", "lesion_count"]

def train(df, save_path="recommender_model.pkl"):
    df_enc   = df.copy()
    encoders = {}

    for col in ["severity", "skin_type", "age_group", "budget"]:
        le            = LabelEncoder()
        df_enc[col]   = le.fit_transform(df[col])
        encoders[col] = le

    X = df_enc[FEATURE_COLS].values
    y = df["routine_label"].values

    label_le = LabelEncoder()
    y_enc    = label_le.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
    )

    clf = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)

    print("\n=== Classification Report ===")
    print(classification_report(
        y_test, clf.predict(X_test), target_names=label_le.classes_
    ))

    bundle = {
        "model":        clf,
        "label_enc":    label_le,
        "cat_encoders": encoders,
        "feature_cols": FEATURE_COLS,
    }
    with open(save_path, "wb") as f:
        pickle.dump(bundle, f)
    print(f"[SAVED] Model -> {save_path}")

    return bundle

# ============================================================
# INFERENCE
# ============================================================

def recommend(bundle, severity, skin_type, age_group, budget, lesion_count):
    """
    severity     → from your YOLO pipeline (clear/mild/moderate/severe)
    lesion_count → from your YOLO pipeline (number of detections)
    skin_type    → user input (oily/dry/combination/normal)
    age_group    → user input (teen/young_adult/adult)
    budget       → user input (low/mid/high)
    """
    row = {}
    for col, val in zip(
        ["severity", "skin_type", "age_group", "budget"],
        [severity,   skin_type,   age_group,   budget]
    ):
        row[col] = bundle["cat_encoders"][col].transform([val])[0]
    row["lesion_count"] = lesion_count

    X     = np.array([[row[c] for c in bundle["feature_cols"]]])
    pred  = bundle["model"].predict(X)[0]
    label = bundle["label_enc"].inverse_transform([pred])[0]

    products = PRODUCTS.get((severity, skin_type), {})

    print(f"\n{'='*45}")
    print(f"  Severity:    {severity}  |  Lesions: {lesion_count}")
    print(f"  Skin type:   {skin_type}  |  Budget: {budget}")
    print(f"  Routine:     {label}")
    print(f"  Cleanser:    {products.get('cleanser', '-')}")
    print(f"  Moisturizer: {products.get('moisturizer', '-')}")
    print(f"  Treatment:   {products.get('treatment', '-')}")
    print(f"  SPF:         {products.get('spf', '-')}")
    print(f"{'='*45}")

    return {"routine_label": label, **products}

# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    df     = generate_dataset(n=1000)
    bundle = train(df)

    # Plug real YOLO outputs into severity + lesion_count
    recommend(
        bundle,
        severity     = "moderate",
        skin_type    = "oily",
        age_group    = "teen",
        budget       = "mid",
        lesion_count = 12,
    )
