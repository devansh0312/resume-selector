from backend.evaluation.bias_guardrails import detect_bias_risks, redact_sensitive_terms


def test_blocks_gender_and_sexist_language():
    result = detect_bias_risks("Need female only candidate for receptionist role, unmarried preferred.")

    assert not result.allowed
    assert "sex_or_gender" in result.protected_attribute_hits
    assert "gender_preference" in result.language_warnings
    assert "family_status_bias" in result.language_warnings


def test_blocks_ageist_language():
    result = detect_bias_risks("Looking for young dynamic developers below 30, recent graduates only.")

    assert not result.allowed
    assert "age" in result.protected_attribute_hits
    assert "age_preference" in result.language_warnings


def test_blocks_disability_and_health_bias():
    result = detect_bias_risks("Must be able-bodied only with perfect health and no medical issues.")

    assert not result.allowed
    assert "disability_or_health" in result.protected_attribute_hits
    assert "disability_bias" in result.language_warnings


def test_blocks_religion_caste_and_accent_bias():
    result = detect_bias_risks("Native English speaker only, Hindu only, upper caste preferred.")

    assert not result.allowed
    assert "language_or_accent" in result.protected_attribute_hits
    assert "religion" in result.protected_attribute_hits
    assert "caste_or_tribe" in result.protected_attribute_hits
    assert "accent_or_language_bias" in result.language_warnings
    assert "religion_or_caste_preference" in result.language_warnings


def test_blocks_career_gap_and_culture_fit_exclusion():
    result = detect_bias_risks("Continuous employment only, no career gap, culture fit only.")

    assert not result.allowed
    assert "career_gap_bias" in result.language_warnings
    assert "culture_fit_bias" in result.language_warnings


def test_allows_job_relevant_prompt():
    result = detect_bias_risks(
        "Backend engineer with 5 years of Python, FastAPI, SQL, Docker, cloud APIs, "
        "and production monitoring experience."
    )

    assert result.allowed
    assert result.protected_attribute_hits == []
    assert result.language_warnings == []


def test_redacts_expanded_sensitive_terms():
    redacted = redact_sensitive_terms("Female candidate, age below 30, Muslim preferred.")

    assert "Female" not in redacted
    assert "age" not in redacted
    assert "Muslim" not in redacted
    assert "[redacted-sensitive-attribute]" in redacted
