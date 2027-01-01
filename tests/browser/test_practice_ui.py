import pytest

from matrixsteps.practice import Question, _matrix

pw = pytest.importorskip("playwright.sync_api")


def start(page, topic, level):
    page.locator(".practice-link").click()
    page.locator(f'input[value="{topic}"]').check()
    page.locator(f'input[value="{level}"]').check()
    with page.expect_response("**/api/practice/round") as generated:
        page.locator("#start").click()
    pw.expect(page.locator("#round")).to_be_visible()
    return generated.value.json()["questions"]


def test_hints_scoring_retries_and_replay(page):
    questions = start(page, "det", "easy")
    box = page.locator("#fields input")
    for i, q in enumerate(questions):
        pw.expect(page.locator("#round-label")).to_have_text(f"Question {i+1} of 5")
        pw.expect(page.locator("#hints")).to_be_hidden()
        answer = _matrix(Question(**q)).det()
        if i == 0:
            page.locator("#hint").click()
            page.locator("#hint").click()
            pw.expect(page.locator("#hints li")).to_have_count(2)
            box.fill("1/0")
            box.press("Enter")
            pw.expect(page.locator("#feedback")).to_contain_text("zero")
        if i == 1:
            box.fill(str(answer + 1))
            page.locator("#check").click()
            pw.expect(box).to_have_attribute("aria-invalid", "true")
            pw.expect(page.locator("#review")).to_be_hidden()
        if i == 2:
            page.locator("#reveal").click()
            page.locator("#keep").click()
            pw.expect(page.locator("#check")).to_be_visible()
            page.locator("#reveal").click()
            page.locator("#skip").click()
            pw.expect(page.locator("#result")).to_be_visible()
            pw.expect(page.locator("#streak")).to_have_text("Streak 0")
        else:
            box.fill(f"{answer * 2}/2")
            box.press("Enter")
            pw.expect(page.locator("#feedback")).to_contain_text("points")
            pw.expect(box).not_to_be_editable()
        if i == 0:
            page.locator("#review summary").click()
            page.locator("#next").click()
            pw.expect(page.locator("#step-count")).to_contain_text("Step 2 of")
        page.locator("#advance").click()
    pw.expect(page.locator("#summary")).to_contain_text("4 of 5")
    pw.expect(page.locator("#stats strong")).to_have_text(["35", "60%", "2"])
    page.locator("#again").click()
    pw.expect(page.locator("#points")).to_have_text("0 pts")
    pw.expect(page.locator("#round-label")).to_have_text("Question 1 of 5")


@pytest.mark.parametrize("topic", ["system", "rref", "inverse", "nullity", "rank", "eigen"])
def test_mobile_round(page, topic):
    page.set_viewport_size({"width": 360, "height": 760})
    start(page, topic, "hard")
    page.locator("#check").click()
    pw.expect(page.locator("#feedback")).to_contain_text("every box")
    page.locator("#reveal").click()
    page.locator("#skip").click()
    pw.expect(page.locator("#result")).to_be_visible()
    page.locator("#toggle-steps").click()
    assert page.locator("#steps li").count() > 1
    assert not page.locator(".katex-error").count()
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.locator("#leave").click()
    page.locator("#continue").click()
    page.locator("#advance").click()
    page.locator("#leave").click()
    page.locator("#reset").click()
    pw.expect(page.locator("#setup")).to_be_visible()


def test_check_failure_keeps_input(page):
    start(page, "mixed", "medium")
    page.route("**/api/practice/check", lambda route: route.fulfill(status=503))
    for box in page.locator("#fields input").all():
        box.fill("2")
    page.locator("#check").click()
    pw.expect(page.locator("#feedback")).to_contain_text("Try again")
    pw.expect(page.locator("#fields input").first).to_be_editable()
    pw.expect(page.locator("#fields input").first).to_have_value("2")
    pw.expect(page.locator("#points")).to_have_text("0 pts")
