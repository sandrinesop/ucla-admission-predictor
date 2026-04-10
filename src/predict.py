import logging
import os
import joblib
import pandas as pd

logger = logging.getLogger(__name__)
MODELS_DIR = "models"

# These must match the columns produced after one-hot encoding during training
EXPECTED_COLUMNS = [
    'GRE_Score', 'TOEFL_Score', 'SOP', 'LOR', 'CGPA',
    'University_Rating_1', 'University_Rating_2', 'University_Rating_3',
    'University_Rating_4', 'University_Rating_5',
    'Research_0', 'Research_1'
]


def load_model(model_name: str = "mlp_model"):
    path = os.path.join(MODELS_DIR, f"{model_name}.pkl")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Model not found at {path}. Please run main.py first."
        )
    model = joblib.load(path)
    logger.info(f"Model loaded: {model_name}")
    return model


def load_scaler():
    path = os.path.join(MODELS_DIR, "scaler.pkl")
    if not os.path.exists(path):
        raise FileNotFoundError(
            "Scaler not found. Please run main.py first."
        )
    scaler = joblib.load(path)
    logger.info("Scaler loaded.")
    return scaler


def validate_input(gre, toefl, cgpa, sop, lor, university_rating, research):
    if not (260 <= gre <= 340):
        raise ValueError("GRE Score must be between 260 and 340.")
    if not (0 <= toefl <= 120):
        raise ValueError("TOEFL Score must be between 0 and 120.")
    if not (0 <= cgpa <= 10):
        raise ValueError("CGPA must be between 0 and 10.")
    if not (1 <= sop <= 5):
        raise ValueError("SOP strength must be between 1 and 5.")
    if not (1 <= lor <= 5):
        raise ValueError("LOR strength must be between 1 and 5.")


def predict_admission(gre: float, toefl: float, cgpa: float,
                      sop: float, lor: float,
                      university_rating: int,
                      research: int) -> dict:

    validate_input(gre, toefl, cgpa, sop, lor, university_rating, research)

    model = load_model()
    scaler = load_scaler()

    # Build input dict
    input_dict = {
        'GRE_Score': gre,
        'TOEFL_Score': toefl,
        'SOP': sop,
        'LOR': lor,
        'CGPA': cgpa,
        f'University_Rating_{university_rating}': 1,
        f'Research_{research}': 1
    }

    # Build DataFrame with all expected columns, fill missing with 0
    input_df = pd.DataFrame([input_dict])
    for col in EXPECTED_COLUMNS:
        if col not in input_df.columns:
            input_df[col] = 0
    input_df = input_df[EXPECTED_COLUMNS]

    # Scale
    input_scaled = scaler.transform(input_df)

    # Predict
    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]

    result = {
        "prediction": "Admitted" if prediction == 1 else "Not Admitted",
        "probability": round(float(probability), 4)
    }
    logger.info(f"Prediction result: {result}")
    return result