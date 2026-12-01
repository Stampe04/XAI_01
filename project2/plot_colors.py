"""Color mappings for the Project 2 visualization standard."""

# No diabetes, Prediabetes, Diabetes, in dataset class order.
CLASS_COLORS = ("#26834A", "#2878B5", "#D47A13")
PREDICTION_OUTCOME_COLORS = {"Correct": "#747474", "Incorrect": "#BD354C"}
ATTRIBUTION_DIRECTION_COLORS = {"positive": "#F52222", "negative": "#2878B5"}

MODEL_COLORS = {"neuralnetwork": "#2878B5", "xgboost": "#D47A13"}

MODEL_WEIGHT_COLORS = {
    "neuralnetwork": {
        "baseline": "#174F7D",
        "mild_weighting": MODEL_COLORS["neuralnetwork"],
        "full_weighting": "#6BA6D2",
    },
    "xgboost": {
        "baseline": "#964407",
        "mild_weighting": MODEL_COLORS["xgboost"],
        "full_weighting": "#EAA45D",
    },
}
