"""Hand-written clinical symptom profiles (textbook-level, DRAFT: needs review by a doctor).
core = typical (p~0.85), common = frequent (p~0.5), rare = occasional (p~0.2). Used to stabilise the tiny Kaggle patterns."""
PROFILES = {
 "allergy": dict(core=["sneezing","itching","watering_eyes","runny_nose"], common=["skin_rash","redness_of_eyes","congestion","throat_irritation"], rare=["cough","headache"]),
 "gerd": dict(core=["acidity","indigestion"], common=["chest_pain","throat_irritation","nausea","vomiting","abdominal_pain"], rare=["cough","passage_of_gases"]),
 "peptic_ulcer": dict(core=["abdominal_pain","indigestion"], common=["nausea","loss_of_appetite","vomiting","acidity"], rare=["weight_loss","passage_of_gases"]),
 "diabetes": dict(core=["polyuria","excessive_hunger","fatigue"], common=["weight_loss","blurred_vision","irregular_sugar","lack_of_concentration"], rare=["obesity","restlessness"]),
 "gastroenteritis": dict(core=["diarrhoea","vomiting","abdominal_pain"], common=["nausea","dehydration","fever","sunken_eyes"], rare=["loss_of_appetite","fatigue"]),
 "asthma": dict(core=["breathlessness","cough"], common=["phlegm","fatigue","fast_heart_rate","chest_pain"], rare=["sweating","congestion"]),
 "hypertension": dict(core=["headache","dizziness"], common=["chest_pain","fast_heart_rate","lack_of_concentration","blurred_vision"], rare=["fatigue","nausea"]),
 "migraine": dict(core=["headache","nausea"], common=["blurred_vision","vomiting","irritability","pain_behind_eyes","depression"], rare=["stiff_neck","dizziness"]),
 "stroke": dict(core=["weakness_one_side","loss_of_balance"], common=["altered_sensorium","headache","blurred_vision","dizziness"], rare=["vomiting","fast_heart_rate"]),
 "jaundice": dict(core=["yellowing","dark_urine"], common=["itching","loss_of_appetite","fatigue","vomiting","abdominal_pain","weight_loss"], rare=["fever","nausea"]),
 "malaria": dict(core=["chills","fever","sweating"], common=["headache","vomiting","body_ache","nausea"], rare=["fatigue","diarrhoea"]),
 "chickenpox": dict(core=["skin_rash","itching","red_spots"], common=["fever","fatigue","loss_of_appetite","headache"], rare=["malaise","body_ache"]),
 "dengue": dict(core=["fever","headache","body_ache","joint_pain"], common=["pain_behind_eyes","skin_rash","nausea","vomiting","fatigue","red_spots"], rare=["loss_of_appetite","chills"]),
 "typhoid": dict(core=["fever","headache","abdominal_pain"], common=["loss_of_appetite","constipation","diarrhoea","fatigue","nausea","chills"], rare=["vomiting","body_ache"]),
 "hepatitis_a": dict(core=["yellowing","nausea","dark_urine"], common=["vomiting","fatigue","loss_of_appetite","abdominal_pain","fever"], rare=["joint_pain","diarrhoea"]),
 "tuberculosis": dict(core=["cough","weight_loss","fever"], common=["blood_in_sputum","sweating","fatigue","phlegm","loss_of_appetite","chills"], rare=["chest_pain","breathlessness"]),
 "common_cold": dict(core=["runny_nose","sneezing","cough","congestion"], common=["throat_irritation","headache","fever","body_ache"], rare=["fatigue","watering_eyes"]),
 "pneumonia": dict(core=["cough","fever","breathlessness"], common=["chest_pain","phlegm","chills","fast_heart_rate","fatigue"], rare=["sweating","blood_in_sputum"]),
 "heart_attack": dict(core=["chest_pain","sweating","breathlessness"], common=["nausea","dizziness","cold_hands_feet","fatigue","fast_heart_rate"], rare=["vomiting","back_pain"]),
 "hypothyroidism": dict(core=["fatigue","weight_gain","cold_hands_feet"], common=["constipation","depression","enlarged_thyroid","mood_swings","brittle_nails"], rare=["puffy_face_eyes","lack_of_concentration"]),
 "uti": dict(core=["burning_urine","bladder_discomfort"], common=["abdominal_pain","polyuria","back_pain","fever"], rare=["nausea","chills"]),
}
LEVEL_P = dict(core=0.85, common=0.5, rare=0.2)
def matrix(classes, keys, base=0.02):
    import numpy as np
    m = np.full((len(classes), len(keys)), base)
    for i, c in enumerate(classes):
        for lv, ks in PROFILES[c].items():
            for k in ks: m[i, keys.index(k)] = LEVEL_P[lv]
    return m
