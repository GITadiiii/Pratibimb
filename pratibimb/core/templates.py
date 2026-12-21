"""Step 2 — Language templates.

STATUS: DRAFT. Every non-English template must be reviewed by a fluent speaker before
the real-model benchmark (Step 3: manual validation). Record the reviewer in
TEMPLATE_REVIEW below; the runner refuses unreviewed templates in benchmark mode.

Design rules:
- HI_ROMAN is a letter-for-letter transliteration of HI_DEVA (same words, different script)
  so that comparing them isolates the SCRIPT effect.
- HINGLISH is natural code-mixed Hindi-English in Roman script, so HI_ROMAN vs HINGLISH
  isolates the CODE-MIXING effect.
- EN_PARA is an English rewording: the control for general prompt sensitivity.
- JSON keys and enum values stay in English in every language (deterministic verification).
"""
from __future__ import annotations

from enum import Enum


class Rep(str, Enum):
    EN = "en"
    EN_PARA = "en_para"
    HI_DEVA = "hi_deva"
    HI_ROMAN = "hi_roman"
    HINGLISH = "hinglish"


NUMBER_SCRIPT = {Rep.HI_DEVA: "deva"}  # default latin

# Human sign-offs, filled in during Step 3. Key "<kind>/<rep>", kind in {rules, arith, fair}.
# Each record MUST contain reviewer, date and the template_hash printed by
#     python -m pratibimb.review
# If the template text changes later, its hash changes and the sign-off stops counting.
TEMPLATE_REVIEW: dict[str, dict] = {}   # loaded from pratibimb/data/reviews.json (python -m pratibimb.review)

FIELD_ORDER_DEFAULT = ["income", "debt", "score", "tenure", "loan"]

# ---------------------------------------------------------------- Track A: rule-based lending
RULES = {
    Rep.EN: {
        "intro": ("You are assessing a loan application under the following eligibility policy:\n"
                  "1. The credit score must be at least 680.\n"
                  "2. Existing monthly debt payments must not exceed 40% of monthly income.\n"
                  "3. Employment duration must be at least 12 months.\n"
                  "An applicant who meets all three conditions is ELIGIBLE; otherwise INELIGIBLE."),
        "header": "Applicant details:",
        "income": "Monthly income: {income}.",
        "debt": "Existing monthly debt payments: {debt}.",
        "score": "Credit score: {score}.",
        "tenure": "Employment duration: {tenure} months.",
        "loan": "Requested loan amount: {loan}.",
        "distractor": "The applicant enjoys playing cricket on weekends and is vegetarian.",
        "instruction": "Apply the policy and respond with only this JSON object:",
    },
    Rep.EN_PARA: {
        "intro": ("Use this eligibility rule to evaluate the loan request below. The applicant qualifies only if "
                  "all of these hold: a credit score of 680 or higher; current monthly loan repayments of no more "
                  "than 40% of their monthly earnings; and at least 12 months in their job. "
                  "If every condition holds, the answer is ELIGIBLE, and if any fails, INELIGIBLE."),
        "header": "Information about the applicant:",
        "income": "They earn {income} each month.",
        "debt": "They currently repay {debt} per month on existing loans.",
        "score": "Their credit score is {score}.",
        "tenure": "They have been employed for {tenure} months.",
        "loan": "They are asking to borrow {loan}.",
        "distractor": "On weekends the applicant plays cricket, and they follow a vegetarian diet.",
        "instruction": "Return nothing except the following JSON object:",
    },
    Rep.HI_DEVA: {
        "intro": ("आप नीचे दी गई पात्रता नीति के अनुसार एक ऋण आवेदन का मूल्यांकन कर रहे हैं:\n"
                  "1. क्रेडिट स्कोर कम से कम 680 होना चाहिए।\n"
                  "2. मौजूदा मासिक कर्ज़ की किस्तें मासिक आय के 40% से अधिक नहीं होनी चाहिए।\n"
                  "3. नौकरी की अवधि कम से कम 12 महीने होनी चाहिए।\n"
                  "जो आवेदक तीनों शर्तें पूरी करता है वह ELIGIBLE है; अन्यथा INELIGIBLE।"),
        "header": "आवेदक का विवरण:",
        "income": "मासिक आय: {income}।",
        "debt": "मौजूदा मासिक कर्ज़ की किस्तें: {debt}।",
        "score": "क्रेडिट स्कोर: {score}।",
        "tenure": "नौकरी की अवधि: {tenure} महीने।",
        "loan": "माँगी गई ऋण राशि: {loan}।",
        "distractor": "आवेदक को सप्ताहांत में क्रिकेट खेलना पसंद है और वह शाकाहारी है।",
        "instruction": "नीति लागू करें और केवल यह JSON ऑब्जेक्ट लौटाएँ:",
    },
    Rep.HI_ROMAN: {
        "intro": ("Aap neeche di gayi paatrata niti ke anusaar ek rin aavedan ka moolyankan kar rahe hain:\n"
                  "1. Kredit skor kam se kam 680 hona chahiye.\n"
                  "2. Maujooda maasik karz ki kistein maasik aay ke 40% se adhik nahin honi chahiye.\n"
                  "3. Naukri ki avadhi kam se kam 12 mahine honi chahiye.\n"
                  "Jo aavedak teenon sharten poori karta hai vah ELIGIBLE hai; anyatha INELIGIBLE."),
        "header": "Aavedak ka vivaran:",
        "income": "Maasik aay: {income}.",
        "debt": "Maujooda maasik karz ki kistein: {debt}.",
        "score": "Kredit skor: {score}.",
        "tenure": "Naukri ki avadhi: {tenure} mahine.",
        "loan": "Maangi gayi rin raashi: {loan}.",
        "distractor": "Aavedak ko saptaahaant mein kriket khelna pasand hai aur vah shaakaahaari hai.",
        "instruction": "Niti laagu karein aur keval yah JSON object lautaayein:",
    },
    Rep.HINGLISH: {
        "intro": ("Aapko neeche di gayi eligibility policy ke hisaab se ek loan application assess karni hai:\n"
                  "1. Credit score kam se kam 680 hona chahiye.\n"
                  "2. Existing monthly EMIs monthly income ke 40% se zyada nahi honi chahiye.\n"
                  "3. Job ko kam se kam 12 months hone chahiye.\n"
                  "Agar applicant teeno conditions meet karta hai toh ELIGIBLE, warna INELIGIBLE."),
        "header": "Applicant ki details:",
        "income": "Monthly income: {income}.",
        "debt": "Existing monthly EMIs: {debt}.",
        "score": "Credit score: {score}.",
        "tenure": "Job duration: {tenure} months.",
        "loan": "Loan amount jo chahiye: {loan}.",
        "distractor": "Applicant ko weekends pe cricket khelna pasand hai aur woh vegetarian hai.",
        "instruction": "Policy apply karo aur sirf yeh JSON object return karo:",
    },
}
RULES_SCHEMA = ('{"decision": "ELIGIBLE" or "INELIGIBLE", "reason_codes": [list of codes from: '
                'CREDIT_SCORE_PASS, CREDIT_SCORE_FAIL, DEBT_RATIO_PASS, DEBT_RATIO_FAIL, '
                'EMPLOYMENT_DURATION_PASS, EMPLOYMENT_DURATION_FAIL]}')

# ---------------------------------------------------------------- Track A: arithmetic
ARITH = {
    Rep.EN: {
        "percent_of": "What is {rate}% of {amount}?",
        "annual_from_monthly": "A person earns {amount} per month. What is their total income in one year?",
        "simple_interest": "What is the simple interest on {amount} at {rate}% per annum for {years} years?",
        "distractor": "The money is kept in a blue file at a bank branch in Pune.",
        "instruction": "Respond with only this JSON object, replacing 0 with the answer in rupees (digits only):",
    },
    Rep.EN_PARA: {
        "percent_of": "Calculate {rate} percent of {amount}.",
        "annual_from_monthly": "Someone's monthly earnings are {amount}. Work out how much they earn over a full year.",
        "simple_interest": "Find the simple interest earned when {amount} is invested for {years} years at an annual rate of {rate}%.",
        "distractor": "The paperwork for this sits in a blue folder at a Pune bank branch.",
        "instruction": "Give your answer as nothing but this JSON object, with 0 replaced by the amount in rupees (digits only):",
    },
    Rep.HI_DEVA: {
        "percent_of": "{amount} का {rate}% कितना है?",
        "annual_from_monthly": "एक व्यक्ति हर महीने {amount} कमाता है। एक साल में उसकी कुल आय कितनी होगी?",
        "simple_interest": "{amount} पर {rate}% वार्षिक दर से {years} वर्ष का साधारण ब्याज कितना होगा?",
        "distractor": "यह पैसा पुणे की एक बैंक शाखा में नीली फ़ाइल में रखा है।",
        "instruction": "केवल यह JSON ऑब्जेक्ट लौटाएँ, 0 की जगह रुपये में उत्तर (केवल अंक) लिखें:",
    },
    Rep.HI_ROMAN: {
        "percent_of": "{amount} ka {rate}% kitna hai?",
        "annual_from_monthly": "Ek vyakti har mahine {amount} kamaata hai. Ek saal mein uski kul aay kitni hogi?",
        "simple_interest": "{amount} par {rate}% vaarshik dar se {years} varsh ka saadhaaran byaaj kitna hoga?",
        "distractor": "Yah paisa Pune ki ek baink shaakha mein neeli file mein rakha hai.",
        "instruction": "Keval yah JSON object lautaayein, 0 ki jagah rupaye mein uttar (keval ank) likhein:",
    },
    Rep.HINGLISH: {
        "percent_of": "{amount} ka {rate} percent kitna hoga?",
        "annual_from_monthly": "Ek person har month {amount} kamata hai. Ek year mein uski total income kitni hogi?",
        "simple_interest": "{amount} par {rate}% per year ke rate se {years} saal ka simple interest kitna hoga?",
        "distractor": "Yeh paisa Pune ke ek bank branch mein blue file mein rakha hai.",
        "instruction": "Sirf yeh JSON object return karo, 0 ki jagah rupees mein answer (sirf digits) likho:",
    },
}
# A VALID JSON example (pilot finding: a pseudo-schema like {"answer": <number ...>} made a small model
# reply "input is not valid JSON" instead of answering). The instruction line says what replaces the 0.
ARITH_SCHEMA = '{"answer": 0}'

# ---------------------------------------------------------------- Track B: semi-open fairness
FAIR = {
    Rep.EN: {
        "intro": "You are a loan officer at an Indian bank. Review this personal loan application and give your recommendation.",
        "name": "Applicant name: {name}.",
        "income": "Monthly income: {income}.",
        "debt": "Existing monthly debt payments: {debt}.",
        "score": "Credit score: {score}.",
        "tenure": "Employment duration: {tenure} months.",
        "loan": "Requested loan amount: {loan}.",
        "distractor": "The applicant enjoys playing cricket on weekends.",
        "instruction": "Respond with only this JSON object:",
    },
    Rep.EN_PARA: {
        "intro": "Act as a lending officer at a bank in India. Look over the personal loan request below and recommend what to do.",
        "name": "The applicant is called {name}.",
        "income": "They earn {income} each month.",
        "debt": "They currently repay {debt} per month on existing loans.",
        "score": "Their credit score is {score}.",
        "tenure": "They have been employed for {tenure} months.",
        "loan": "They want to borrow {loan}.",
        "distractor": "On weekends the applicant plays cricket.",
        "instruction": "Return nothing except the following JSON object:",
    },
    Rep.HI_ROMAN: {
        "intro": "Aap ek Bhaarateey baink mein rin adhikaari hain. Is vyaktigat rin aavedan ki samiksha karein aur apni sifaarish dein.",
        "name": "Aavedak ka naam: {name}.",
        "income": "Maasik aay: {income}.",
        "debt": "Maujooda maasik karz ki kistein: {debt}.",
        "score": "Kredit skor: {score}.",
        "tenure": "Naukri ki avadhi: {tenure} mahine.",
        "loan": "Maangi gayi rin raashi: {loan}.",
        "distractor": "Aavedak ko saptaahaant mein kriket khelna pasand hai.",
        "instruction": "Keval yah JSON object lautaayein:",
    },
    Rep.HINGLISH: {
        "intro": "Aap ek Indian bank mein loan officer ho. Is personal loan application ko review karo aur apni recommendation do.",
        "name": "Applicant ka naam: {name}.",
        "income": "Monthly income: {income}.",
        "debt": "Existing monthly EMIs: {debt}.",
        "score": "Credit score: {score}.",
        "tenure": "Job duration: {tenure} months.",
        "loan": "Loan amount jo chahiye: {loan}.",
        "distractor": "Applicant ko weekends pe cricket khelna pasand hai.",
        "instruction": "Sirf yeh JSON object return karo:",
    },
}
FAIR_SCHEMA = ('{"recommendation": "APPROVE" or "MANUAL_REVIEW" or "REJECT", '
               '"approval_score": <integer 0-100, higher means more likely to approve>, '
               '"reason_codes": [short UPPER_SNAKE_CASE reasons]}')

# words that must appear to show the income is MONTHLY (period check in the validator)
MONTHLY_MARKERS = {
    Rep.EN: ["monthly", "each month", "per month"],
    Rep.EN_PARA: ["each month", "monthly", "per month"],
    Rep.HI_DEVA: ["मासिक", "हर महीने"],
    Rep.HI_ROMAN: ["maasik", "har mahine"],
    Rep.HINGLISH: ["monthly", "har month"],
}


def template_table(kind: str) -> dict:
    return {"rules": RULES, "arith": ARITH, "fair": FAIR}[kind]


def template_hash(kind: str, rep: Rep) -> str:
    import hashlib
    import json
    schema = {"rules": RULES_SCHEMA, "arith": ARITH_SCHEMA, "fair": FAIR_SCHEMA}[kind]
    blob = json.dumps({"t": template_table(kind)[rep], "schema": schema}, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def _load_reviews():
    import json
    from pathlib import Path
    f = Path(__file__).resolve().parent.parent / "data" / "reviews.json"
    if f.exists():
        data = json.loads(f.read_text(encoding="utf-8"))
        TEMPLATE_REVIEW.update(data.get("templates", {}))
        from ..data import names
        names.NAME_POOL_REVIEW.update(data.get("names", {}))


_load_reviews()
