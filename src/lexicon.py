"""Symptom lexicon: Urdu script + Roman Urdu phrases for every symptom the system understands.

ur[0] is always a complete clause ending in hai/hain, so the follow-up question is simply
"کیا " + ur[0] + "؟".  The other variants are used to generate varied training sentences
for the language-understanding (NLU) model.
"""

SYMPTOMS = {
    "abdominal_pain": (["پیٹ میں درد ہے", "پیٹ میں مروڑ ہے"], ["pait mein dard hai", "pait dard hai", "pait mein maroor hai"]),
    "acidity": (["تیزابیت ہے", "کھٹی ڈکاریں آتی ہیں"], ["acidity hai", "khatti dakarein aati hain", "seene mein jalan hai"]),
    "altered_sensorium": (["ہوش میں گڑبڑ یا الجھن ہے"], ["hosh mein garbar hai", "dimagh mein uljhan hai"]),
    "back_pain": (["کمر میں درد ہے"], ["kamar mein dard hai", "kamar dard hai"]),
    "bladder_discomfort": (["بار بار پیشاب کی حاجت رہتی ہے", "مثانے میں تکلیف ہے"], ["baar baar peshab ki hajat rehti hai", "mesane mein takleef hai"]),
    "blood_in_sputum": (["کھانسی میں خون آتا ہے"], ["khansi mein khoon aata hai", "balgham mein khoon hai"]),
    "blurred_vision": (["نظر دھندلی ہے", "دھندلا دکھائی دیتا ہے"], ["nazar dhundli hai", "dhundla dikhai deta hai"]),
    "breathlessness": (["سانس پھولتی ہے", "سانس لینے میں مشکل ہے"], ["saans phoolti hai", "saans lene mein mushkil hai"]),
    "brittle_nails": (["ناخن ٹوٹتے ہیں"], ["nakhun tootte hain", "nakhun kamzor hain"]),
    "burning_urine": (["پیشاب میں جلن ہوتی ہے"], ["peshab mein jalan hoti hai", "peshab karte waqt jalan hoti hai"]),
    "chest_pain": (["سینے میں درد ہے"], ["seene mein dard hai", "seena dukhta hai"]),
    "chills": (["کپکپی اور سردی لگتی ہے", "سردی لگ کر کانپ رہا ہوں"], ["kapkapi aur sardi lagti hai", "thand lagti hai", "sardi lag kar bukhar aata hai"]),
    "cold_hands_feet": (["ہاتھ پاؤں ٹھنڈے رہتے ہیں"], ["haath paon thande rehte hain"]),
    "congestion": (["ناک بند ہے", "ناک اور ماتھے پر بھاری پن ہے"], ["naak band hai", "naak aur mathe par bhari pan hai"]),
    "constipation": (["قبض ہے"], ["qabz hai", "pait saaf nahi hota"]),
    "cough": (["کھانسی ہے", "مسلسل کھانسی آ رہی ہے"], ["khansi hai", "musalsal khansi aa rahi hai"]),
    "dark_urine": (["پیشاب کا رنگ گہرا ہے"], ["peshab ka rang gehra hai", "peshab bohat peela aata hai"]),
    "dehydration": (["منہ خشک ہے اور پانی کی کمی لگتی ہے"], ["munh sookha hai aur paani ki kami lagti hai", "jism mein paani ki kami hai"]),
    "depression": (["اداسی رہتی ہے"], ["udaasi rehti hai", "dil udaas rehta hai"]),
    "diarrhoea": (["دست لگے ہیں", "پتلے دست آ رہے ہیں"], ["dast lage hain", "patle dast aa rahe hain", "motion lage hain"]),
    "dizziness": (["چکر آتے ہیں"], ["chakkar aate hain", "sar ghoom raha hai"]),
    "enlarged_thyroid": (["گردن کے آگے سوجن یا گلٹی ہے"], ["gardan ke aage sooj ya gilti hai"]),
    "excessive_hunger": (["بھوک بہت لگتی ہے"], ["bhook bohat lagti hai", "bar bar bhook lagti hai"]),
    "fast_heart_rate": (["دل کی دھڑکن تیز ہے"], ["dil ki dharkan tez hai", "dil zor zor se dhadakta hai"]),
    "fatigue": (["بہت کمزوری اور تھکاوٹ ہے", "سستی رہتی ہے"], ["bohat kamzori aur thakan hai", "susti rehti hai", "taqat nahi lagti"]),
    "fever": (["بخار ہے", "تیز بخار ہے"], ["bukhar hai", "tez bukhar hai", "fever hai"]),
    "headache": (["سر میں درد ہے"], ["sar mein dard hai", "sar dard hai", "sar phat raha hai"]),
    "indigestion": (["بدہضمی ہے"], ["badhazmi hai", "khana hazam nahi hota"]),
    "irregular_sugar": (["شوگر اوپر نیچے رہتی ہے"], ["sugar upar neeche rehti hai", "sugar barhti ghatti hai"]),
    "irritability": (["چڑچڑاپن ہے"], ["chirchira pan hai", "baat baat par ghussa aata hai"]),
    "itching": (["خارش ہو رہی ہے"], ["khaarish ho rahi hai", "jism mein khujli hai"]),
    "joint_pain": (["جوڑوں میں درد ہے"], ["jodon mein dard hai", "haddiyon mein dard hai"]),
    "lack_of_concentration": (["دھیان نہیں لگتا"], ["dhyan nahi lagta", "tawajjo qayam nahi rehti"]),
    "loss_of_appetite": (["بھوک نہیں لگتی"], ["bhook nahi lagti", "khane ka dil nahi karta"]),
    "loss_of_balance": (["توازن بگڑ جاتا ہے"], ["tawazun bigar jata hai", "chalte hue girne lagta hun"]),
    "loss_of_smell": (["سونگھنے کی حس ختم ہے"], ["sunghne ki hiss khatam hai", "khushbu nahi aati"]),
    "malaise": (["طبیعت بوجھل اور بے چین ہے"], ["tabiyat bojhal aur bechain hai", "tabiyat kharab hai"]),
    "mood_swings": (["مزاج بار بار بدلتا ہے"], ["mizaj baar baar badalta hai"]),
    "body_ache": (["جسم میں درد ہے", "بدن ٹوٹ رہا ہے"], ["jism mein dard hai", "badan toot raha hai", "body pain hai"]),
    "nausea": (["متلی ہو رہی ہے"], ["mitli ho rahi hai", "ji ghabra raha hai"]),
    "obesity": (["وزن بہت زیادہ ہے"], ["wazan bohat zyada hai", "motapa hai"]),
    "pain_behind_eyes": (["آنکھوں کے پیچھے درد ہے"], ["aankhon ke peeche dard hai"]),
    "passage_of_gases": (["گیس بہت بنتی ہے"], ["gas bohat banti hai", "pait mein gas hai"]),
    "phlegm": (["بلغم آتا ہے"], ["balgham aata hai", "khansi mein balgham hai"]),
    "polyuria": (["بار بار پیشاب آتا ہے"], ["baar baar peshab aata hai", "peshab bohat aata hai"]),
    "puffy_face_eyes": (["چہرہ اور آنکھیں سوجی ہوئی ہیں"], ["chehra aur aankhein sooji hui hain"]),
    "red_spots": (["جسم پر سرخ دھبے ہیں"], ["jism par surkh dhabbe hain", "jism par laal nishan hain"]),
    "redness_of_eyes": (["آنکھیں سرخ ہیں"], ["aankhein surkh hain", "aankhein laal hain"]),
    "restlessness": (["بے چینی اور بے قراری ہے"], ["bechaini aur beqarari hai"]),
    "runny_nose": (["ناک بہہ رہی ہے"], ["naak beh rahi hai", "naak se paani aa raha hai"]),
    "skin_rash": (["جلد پر دانے نکل آئے ہیں"], ["jild par daane nikal aaye hain", "daane ho gaye hain"]),
    "sneezing": (["چھینکیں آ رہی ہیں"], ["chheenkein aa rahi hain", "baar baar chheenk aati hai"]),
    "stiff_neck": (["گردن اکڑی ہوئی ہے"], ["gardan akri hui hai", "gardan mein akrahat hai"]),
    "sunken_eyes": (["آنکھیں اندر دھنس گئی ہیں"], ["aankhein andar dhans gayi hain"]),
    "sweating": (["بہت پسینہ آتا ہے"], ["bohat paseena aata hai", "paseena aa raha hai"]),
    "swelled_lymph_nodes": (["گلے یا گردن میں گلٹیاں سوجی ہوئی ہیں"], ["gale ya gardan mein giltiyan sooji hui hain"]),
    "swollen_extremities": (["ہاتھ پاؤں سوجے ہوئے ہیں"], ["haath paon sooje hue hain"]),
    "throat_irritation": (["گلے میں خراش ہے", "گلے میں درد ہے"], ["gale mein kharash hai", "gale mein dard hai", "gala kharab hai"]),
    "ulcers_on_tongue": (["زبان پر چھالے ہیں"], ["zuban par chhaale hain"]),
    "vomiting": (["الٹیاں آ رہی ہیں", "الٹی ہو رہی ہے"], ["ulti aa rahi hai", "ulti ho rahi hai", "ultiyan aa rahi hain"]),
    "watering_eyes": (["آنکھوں سے پانی بہتا ہے"], ["aankhon se paani behta hai", "aankhein paani paani hain"]),
    "weakness_one_side": (["جسم کے ایک طرف کمزوری ہے"], ["jism ke ek taraf kamzori hai", "ek taraf ka jism sunn hai"]),
    "weight_gain": (["وزن بڑھ رہا ہے"], ["wazan barh raha hai"]),
    "weight_loss": (["وزن کم ہو رہا ہے"], ["wazan kam ho raha hai", "wazan gir raha hai"]),
    "yellowing": (["آنکھیں یا جلد پیلی ہے"], ["aankhein ya jild peeli hai", "rang peela par gaya hai"]),
}

# Kaggle column -> our merged symptom key. Columns not listed are dropped
# (hard to ask a villager about: family_history, extra_marital_contacts, ...).
COLUMN_MAP = {
    "stomach_pain": "abdominal_pain", "abdominal_pain": "abdominal_pain",
    "high_fever": "fever", "mild_fever": "fever",
    "fatigue": "fatigue", "lethargy": "fatigue",
    "yellowish_skin": "yellowing", "yellowing_of_eyes": "yellowing",
    "increased_appetite": "excessive_hunger", "excessive_hunger": "excessive_hunger",
    "continuous_feel_of_urine": "bladder_discomfort", "bladder_discomfort": "bladder_discomfort",
    "burning_micturition": "burning_urine",
    "muscle_pain": "body_ache",
    "chills": "chills", "shivering": "chills",
    "blurred_and_distorted_vision": "blurred_vision", "visual_disturbances": "blurred_vision",
    "congestion": "congestion", "sinus_pressure": "congestion",
    "red_spots_over_body": "red_spots", "pain_behind_the_eyes": "pain_behind_eyes",
    "swollen_extremeties": "swollen_extremities", "cold_hands_and_feets": "cold_hands_feet",
    "weakness_of_one_body_side": "weakness_one_side", "watering_from_eyes": "watering_eyes",
    "irregular_sugar_level": "irregular_sugar", "continuous_sneezing": "sneezing",
    "puffy_face_and_eyes": "puffy_face_eyes", "diarrhoea": "diarrhoea",
}
for k in SYMPTOMS:
    COLUMN_MAP.setdefault(k, k)

# Kaggle disease -> key
DISEASES = {
    "Allergy": "allergy", "GERD": "gerd", "Gastroenteritis": "gastroenteritis", "Bronchial Asthma": "asthma",
    "Hypertension": "hypertension", "Migraine": "migraine", "Diabetes": "diabetes", "Jaundice": "jaundice",
    "Malaria": "malaria", "Chicken pox": "chickenpox", "Dengue": "dengue", "Typhoid": "typhoid",
    "hepatitis A": "hepatitis_a", "Tuberculosis": "tuberculosis", "Common Cold": "common_cold",
    "Pneumonia": "pneumonia", "Urinary tract infection": "uti", "Peptic ulcer diseae": "peptic_ulcer",
    "Hypothyroidism": "hypothyroidism", "Heart attack": "heart_attack", "Paralysis (brain hemorrhage)": "stroke",
}
EMERGENCY_DISEASES = {"heart_attack", "stroke"}

PREFIX_UR = ["", "مجھے", "ڈاکٹر صاحب", "میری طبیعت خراب ہے،", "کل سے", "دو دن سے", "میرے بیٹے کو", "امی کو", "ابو کو"]
PREFIX_RO = ["", "mujhe", "doctor sahab", "meri tabiyat kharab hai,", "kal se", "do din se", "mere bete ko", "ammi ko", "abbu ko"]
SUFFIX_UR = ["", "کیا کروں", "مدد کریں", "کوئی حل بتائیں", "یہ کیا ہو سکتا ہے"]
SUFFIX_RO = ["", "kya karun", "madad karein", "koi hal batayein", "yeh kya ho sakta hai"]
JOIN_UR = [" اور ", "، ", " اور ساتھ ہی ", " نیز "]
JOIN_RO = [" aur ", ", ", " aur saath hi ", " aur "]

# yes / no / don't-know words for answering follow-up questions (normalised forms)
YES_WORDS = ["ہاں", "جی ہاں", "جی", "بالکل", "ہے", "ہوتا ہے", "ہوتی ہے", "haan", "han", "ji haan", "ji han", "ji", "jee", "bilkul", "hai", "yes", "haanji", "hanji", "sahi"]
NO_WORDS = ["نہیں", "نہ", "نہیں ہے", "جی نہیں", "بالکل نہیں", "nahi", "nahin", "nai", "na", "ji nahi", "ji nahin", "bilkul nahi", "no", "nahi hai"]
UNKNOWN_WORDS = ["پتا نہیں", "معلوم نہیں", "پتہ نہیں", "pata nahi", "pata nahin", "maloom nahi", "maaloom nahi", "shayad", "شاید"]

# out-of-domain sentences for testing "not about health" handling
OOD_UR = ["آج موسم بہت اچھا ہے", "کرکٹ کا میچ کب شروع ہوگا", "مجھے بریانی پسند ہے", "بازار کتنے بجے کھلتا ہے", "کل چھٹی ہے",
          "نیا موبائل خریدنا ہے", "بجلی کا بل زیادہ آیا ہے", "ٹرین کتنے بجے آئے گی"]
OOD_RO = ["aaj mausam bohat acha hai", "cricket ka match kab shuru hoga", "mujhe biryani pasand hai", "bazar kitne baje khulta hai",
          "kal chutti hai", "naya mobile kharidna hai", "bijli ka bill zyada aaya hai", "train kitne baje aayegi"]
