"""Short, general guidance per disease. Educational only, not a substitute for an agronomist."""

TREATMENTS = {
    "healthy": "The leaf looks healthy. Keep regular watering, balanced fertilizer and routine checks.",
    "bacterial_spot": "Remove infected leaves, avoid overhead watering, and use copper-based bactericides. Plant certified disease-free seed next season.",
    "early_blight": "Remove lower infected leaves, mulch the soil, rotate crops, and apply a fungicide such as chlorothalonil or mancozeb.",
    "late_blight": "Act fast: it spreads quickly. Remove and destroy infected plants, avoid wet foliage, and apply a fungicide (e.g. mancozeb or metalaxyl).",
    "leaf_mold": "Improve air circulation and lower humidity (especially in greenhouses). Remove infected leaves and apply a suitable fungicide.",
    "septoria_leaf_spot": "Remove infected lower leaves, avoid overhead watering, mulch, and apply chlorothalonil or a copper fungicide.",
    "spider_mites": "Spray leaves with water or insecticidal soap / neem oil. Keep plants well watered; heavy infestations may need a miticide.",
    "target_spot": "Improve airflow, remove crop debris, and apply a protective fungicide. Rotate crops.",
    "yellowleaf__curl_virus": "No cure. Remove infected plants and control whiteflies (the carrier) with yellow sticky traps, nets or insecticides. Use resistant varieties.",
    "mosaic_virus": "No cure. Remove infected plants, disinfect tools and hands, and control aphids. Use resistant varieties.",
}


def get_treatment(class_name):
    """Match a dataset class name like 'Tomato_Early_blight' to its guidance."""
    key = class_name.lower().replace("___", "_").replace(" ", "_")
    if "healthy" in key:
        return TREATMENTS["healthy"]
    for disease, advice in TREATMENTS.items():
        if disease in key:
            return advice
    return "Consult a local agricultural extension officer for diagnosis and treatment."


def pretty_name(class_name):
    """'Tomato__Tomato_YellowLeaf__Curl_Virus' -> 'Tomato - YellowLeaf Curl Virus'."""
    words = class_name.replace(",", " ").replace("_", " ").split()
    crop = words[0]
    rest = [w for w in words[1:] if w.lower() not in (crop.lower(), "bell")]
    label = " ".join(rest).capitalize() if rest else "Healthy"
    return f"{crop} - {label}"
