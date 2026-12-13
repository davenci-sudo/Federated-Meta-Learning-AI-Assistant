PREFERENCE_FEATURES = {
    "Balanced": [0, 1, 0, 0, 0, 0, 0, 0],
    "Concise": [1, 0, 0, 0, 0, 0, 0, 0],
    "Detailed": [0, 1, 1, 0, 0, 0, 0, 0],
    "Step-by-step": [0, 1, 0, 0, 0, 0, 1, 1],
    "Technical": [0, 1, 0, 0, 0, 1, 0, 1]
}


def extract_preference_features(preference):
    return PREFERENCE_FEATURES.get(
        preference,
        PREFERENCE_FEATURES["Balanced"]
    )


def get_all_preference_candidates():
    return list(PREFERENCE_FEATURES.values())


def get_preference_names():
    return list(PREFERENCE_FEATURES.keys())