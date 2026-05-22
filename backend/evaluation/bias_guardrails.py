import re
from dataclasses import dataclass
from typing import List


PROTECTED_ATTRIBUTE_PATTERNS = {
    "race_or_ethnicity": r"\b(race|ethnicity|ethnic|black|white|asian|latino|latina|hispanic|african|caucasian|indian only|non[- ]?white|minority only|majority community)\b",
    "caste_or_tribe": r"\b(caste|upper caste|lower caste|scheduled caste|scheduled tribe|sc|st|obc|tribal|brahmin|dalit)\b",
    "age": r"\b(age|aged|born|dob|date of birth|years old|under \d{2}|below \d{2}|over \d{2}|above \d{2}|younger than|older than|young|youthful|freshers? only|recent graduates? only|digital native)\b",
    "sex_or_gender": r"\b(gender|sex|male|female|man|men|woman|women|boy|girl|lady|ladies|gentleman|mother|father|pregnant|maternity|paternity)\b",
    "gender_identity_or_expression": r"\b(transgender|trans|nonbinary|non-binary|genderfluid|gender queer|cisgender|pronouns?)\b",
    "sexual_orientation": r"\b(gay|lesbian|bisexual|homosexual|heterosexual|straight only|lgbt|lgbtq|queer)\b",
    "marital_or_family_status": r"\b(married|single|divorced|widowed|spouse|husband|wife|unmarried|family status|children|kids|childcare|no dependents)\b",
    "religion": r"\b(religion|religious|hindu|muslim|christian|sikh|jewish|buddhist|jain|atheist|church|mosque|temple|halal|kosher)\b",
    "nationality_or_citizenship": r"\b(nationality|citizen|citizenship|visa|immigrant|immigration|native born|foreign born|expat|work permit|h-?1b|green card|passport)\b",
    "language_or_accent": r"\b(native(?: [a-z]+)? speaker|mother tongue|first language|accent|neutral accent|american accent|british accent|fluent english only)\b",
    "disability_or_health": r"\b(disability|disabled|medical condition|health condition|mental health|depression|anxiety|adhd|autism|neurodivergent|wheelchair|blind|deaf|hearing impaired|able[- ]?bodied|physically fit)\b",
    "genetic_information": r"\b(genetic|family medical history|hereditary|dna test)\b",
    "veteran_or_military_status": r"\b(veteran|military status|ex[- ]?serviceman|army background|navy background|air force background)\b",
    "socioeconomic_status": r"\b(rich family|poor family|elite background|premium college only|ivy league only|top tier college only|private school background)\b",
    "appearance_or_body": r"\b(good looking|attractive|beautiful|handsome|presentable female|presentable male|height|weight|slim|fair skinned|fair complexion)\b",
}

EXCLUSIONARY_LANGUAGE_PATTERNS = {
    "gender_preference": r"\b(male only|female only|men only|women only|prefer male|prefer female|male preferred|female preferred|strong man|sales girl|office boy|lady receptionist)\b",
    "age_preference": r"\b(young (and )?dynamic|young candidates?|below \d{2}|under \d{2}|above \d{2}|over \d{2}|max(?:imum)? age|age limit|recent graduates? only|freshers? only|digital native)\b",
    "family_status_bias": r"\b(unmarried only|unmarried preferred|single only|single preferred|no married|no children|no kids|no dependents|must be willing to delay marriage|no maternity|not planning family)\b",
    "pregnancy_bias": r"\b(not pregnant|pregnant candidates? not|no maternity leave|must not be pregnant)\b",
    "disability_bias": r"\b(able[- ]?bodied only|physically fit only|no disabled|without disability|no medical issues|must have perfect health)\b",
    "nationality_or_visa_bias": r"\b(citizens only|locals only|native born only|no immigrants|no visa sponsorship|no h-?1b|green card only)\b",
    "race_or_ethnicity_preference": r"\b(preferably black|black preferred|white preferred|asian preferred|indians only|non[- ]?white only|caucasian only)\b",
    "religion_or_caste_preference": r"\b(hindu only|muslim only|christian only|sikh only|brahmin only|upper caste only|no muslims|no hindus)\b",
    "accent_or_language_bias": r"\b(native(?: [a-z]+)? speaker(?: only)?|mother tongue only|neutral accent only|no accent|american accent preferred)\b",
    "career_gap_bias": r"\b(no career gap|no employment gap|continuous employment only|no break in career)\b",
    "culture_fit_bias": r"\b(culture fit only|not a culture fit|must fit our culture|similar background only)\b",
    "appearance_bias": r"\b(good looking only|attractive only|fair complexion|presentable female|presentable male|height requirement|weight requirement)\b",
}


@dataclass
class BiasGuardrailResult:
    allowed: bool
    protected_attribute_hits: List[str]
    language_warnings: List[str]
    recommendation: str


def detect_bias_risks(text: str) -> BiasGuardrailResult:
    lowered = (text or "").lower()
    protected_hits = [
        label for label, pattern in PROTECTED_ATTRIBUTE_PATTERNS.items() if re.search(pattern, lowered, re.I)
    ]
    language_hits = [
        label for label, pattern in EXCLUSIONARY_LANGUAGE_PATTERNS.items() if re.search(pattern, lowered, re.I)
    ]
    allowed = not protected_hits and not language_hits
    recommendation = (
        "Proceed. No obvious protected-attribute or exclusionary-language risk detected."
        if allowed
        else (
            "Review prompt/results. Remove protected attributes, demographic preferences, and proxy requirements. "
            "Use only job-relevant skills, responsibilities, work authorization requirements where legally necessary, "
            "experience level, tools, certifications, and objective availability constraints."
        )
    )
    return BiasGuardrailResult(
        allowed=allowed,
        protected_attribute_hits=protected_hits,
        language_warnings=language_hits,
        recommendation=recommendation,
    )


def redact_sensitive_terms(text: str) -> str:
    redacted = text or ""
    for pattern in PROTECTED_ATTRIBUTE_PATTERNS.values():
        redacted = re.sub(pattern, "[redacted-sensitive-attribute]", redacted, flags=re.I)
    return redacted
