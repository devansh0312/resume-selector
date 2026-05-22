from backend.data.html_parser import parse_html_resume


def test_parse_malformed_html_and_sections():
    html = """
    <html><body><h2>Skills</h2><ul><li>Python</li><li>ReactJS</li></ul>
    <h2>Experience</h2><p>Built APIs at Example Co from 2020 to 2024.
    <h2>Education</h2><p>B.Tech Computer Science</body>
    """
    parsed = parse_html_resume(html)
    assert "Python" in parsed.clean_text
    assert "skills" in parsed.sections
    assert "experience" in parsed.sections
    assert parsed.is_malformed is True
