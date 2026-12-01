"""Readable names for survey features in Project 2 plots."""

FEATURE_NAMES = {
    "Age": "Age group", "AnyHealthcare": "Healthcare coverage", "BMI": "BMI",
    "CholCheck": "Cholesterol screening", "DiffWalk": "Difficulty walking",
    "Education": "Education level", "Fruits": "Fruit consumption", "GenHlth": "General health",
    "HeartDiseaseorAttack": "Heart disease or heart attack", "HighBP": "High blood pressure",
    "HighChol": "High cholesterol", "HvyAlcoholConsump": "Heavy alcohol use",
    "Income": "Income level", "MentHlth": "Days of poor mental health",
    "NoDocbcCost": "Cost barrier to care", "PhysActivity": "Physical activity",
    "PhysHlth": "Days of poor physical health", "Sex": "Recorded sex",
    "Smoker": "Smoking history", "Stroke": "Stroke history", "Veggies": "Vegetable consumption",
}


def feature_label(feature):
    return FEATURE_NAMES.get(feature, feature)
