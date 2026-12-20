"""Load the Save model and predict heating/cooling loads for onr building."""
import joblib 
import pandas as pd 
from src.config import MODEL_PATH, FEATURE_COLUMNS, TARGET_COLUMNS

def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(F"Model not found at {MODEL_PATH}. Run 'python -m src.train' first")
    return joblib.load(MODEL_PATH)


def predict_one(values : dict) -> dict:
    missing = [name for name in FEATURE_COLUMNS if name not in values]
    if missing:
        raise ValueError(f"Missing input features: {missing}")
    
    row = pd.DataFrame([[values[name] for name in FEATURE_COLUMNS]],
                       columns = FEATURE_COLUMNS)
    prediction = load_model().predict(row)[0]
    return {target : float(value) for target, value in zip(TARGET_COLUMNS, prediction)}

if __name__ == '__main__':
    
    example = {
        "relative_compactness" : 0.90,
        "surface_area": 563.5,
        "wall_area" : 318.5,
        "roof_area": 122.5,
        "overall_height" : 7.0,
        "orientation" : 2,
        "glazing_area" : 0.0,
        "glazing_area_distribution" : 0,
    }
    
    print("Example prediction:", predict_one(example))
