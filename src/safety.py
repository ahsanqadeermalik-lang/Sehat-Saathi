"""Rule-based safety layer. ALWAYS runs before (and overrides) the ML model.

Keywords are matched on normalised text, in Urdu script and Roman Urdu.
Returns the first matching red flag with a ready-to-speak Urdu message.
"""
import re
from preprocess import normalize

RED_FLAGS = [
    ("chest_pain", "سینے میں درد", [r"سینے (میں )?(شدید )?درد", r"دل (میں )?(شدید )?درد", r"seene (mein|me) (shadeed |shiddat ka )?dard", r"chest pain", r"dil (mein|me) (shadeed )?dard"]),
    ("breathing", "سانس لینے میں شدید دشواری", [r"سانس (نہیں|نھیں) آ", r"سانس لینے میں (شدید )?(دشواری|مشکل|تکلیف)", r"دم گھٹ", r"saans nahi aa", r"saans lene mein (dushwari|mushkil|takleef)", r"dam ghut", r"saans ruk"]),
    ("unconscious", "بے ہوشی", [r"بے ?ہوش", r"behosh", r"hosh nahi", r"ہوش میں نہیں"]),
    ("seizure", "دورہ یا جھٹکے", [r"دورہ پڑ", r"مرگی", r"جھٹکے", r"mirgi", r"daura par", r"jhatke", r"seizure"]),
    ("bleeding", "شدید خون بہنا", [r"خون (بہہ|بہ) رہا", r"خون کی (الٹی|الٹیاں|قے)", r"کھانسی میں خون", r"پاخانے میں خون", r"khoon (beh|bah) raha", r"khoon ki (ulti|qay)", r"khansi mein khoon", r"khoon aa raha"]),
    ("stroke", "فالج کی علامات", [r"چہرہ ٹیڑھا", r"فالج", r"بولنے میں (دشواری|مشکل)", r"زبان لڑکھڑا", r"chehra terha", r"falij", r"bolne mein (dushwari|mushkil)", r"ek taraf (se )?kamzor"]),
    ("poison", "زہر یا حادثہ", [r"زہر", r"سانپ نے کاٹا", r"زہریلی", r"zehar", r"saanp ne kata", r"jal gaya", r"جل گیا"]),
    ("anaphylaxis", "شدید الرجی", [r"ہونٹ(وں)? (سوج|پھول)", r"چہرہ سوج", r"gala band ho", r"honth (sooj|phool)", r"chehra sooj"]),
]
MENTAL = ("self_harm", [r"خودکشی", r"مرنا چاہ", r"جان دینا", r"khudkushi", r"marna chahta", r"marna chahti", r"jaan de"])

EMERGENCY_MSG = ("یہ سنگین ہو سکتا ہے۔ فوراً ریسکیو 1122 پر کال کریں یا قریبی ہسپتال کی ایمرجنسی میں جائیں۔ "
                 "انتظار نہ کریں۔")
MENTAL_MSG = ("آپ کی بات بہت اہم ہے۔ آپ اکیلے نہیں ہیں۔ براہِ کرم ابھی کسی قریبی اپنے کو بتائیں اور "
              "اپنے قریب کے ہسپتال یا ریسکیو 1122 سے فوراً رابطہ کریں۔")


def check_red_flags(text: str):
    t = normalize(text)
    for pat in MENTAL[1]:
        if re.search(pat, t):
            return dict(type=MENTAL[0], label_ur="ذہنی صحت کی ہنگامی صورتحال", message_ur=MENTAL_MSG)
    for key, label, pats in RED_FLAGS:
        for pat in pats:
            if re.search(pat, t):
                return dict(type=key, label_ur=label, message_ur=EMERGENCY_MSG)
    return None
