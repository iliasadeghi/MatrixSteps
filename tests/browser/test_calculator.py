"""Check the real frontend against the in-process FastAPI app in a fresh browser."""

import os
from urllib.parse import urlsplit

import pytest
from fastapi.testclient import TestClient

from matrixsteps.api import app

pw = pytest.importorskip("playwright.sync_api")


@pytest.fixture(scope="module")
def browser():
    with pw.sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel=os.getenv("MATRIXSTEPS_BROWSER"))
        yield browser
        browser.close()


@pytest.fixture
def page(browser):
    page = browser.new_page()
    page.set_default_timeout(6000)
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    with TestClient(app) as client:
        def local_only(route):
            request = route.request
            url = urlsplit(request.url)
            if url.netloc != "matrixsteps.test":
                errors.append(request.url)
                route.abort()
                return
            response = client.request(request.method, url.path, content=request.post_data,
                                      headers={"Content-Type": "application/json"})
            if response.status_code >= 400 and request.method == "GET":
                errors.append(url.path)
            route.fulfill(status=response.status_code, body=response.content,
                          content_type=response.headers["content-type"])

        page.route("**/*", local_only)
        page.goto("http://matrixsteps.test/")
        yield page
        page.close()
        assert not errors


def test_offline_solve_and_edit(page):
    page.get_by_text("One solution", exact=True).click()
    pw.expect(page.locator("#result")).to_contain_text("exactly one solution")
    pw.expect(page.locator("#result .katex")).to_be_visible()
    page.get_by_label("Row 1, column 1").fill("7")
    pw.expect(page.locator("#output")).to_be_hidden()
    page.get_by_role("button", name="Solve").click()
    pw.expect(page.locator("#output")).to_be_visible()
    page.locator("#rows").select_option("2")
    pw.expect(page.locator("#output")).to_be_hidden()


@pytest.mark.parametrize("change", ["clear", "operation", "edit", "augmented"])
def test_late_response_cannot_restore_result(page, change):
    delayed = []
    page.route("**/api/solve", lambda route: delayed.append(route))
    with page.expect_request("**/api/solve", timeout=6000):
        page.get_by_role("button", name="Solve").click()
    pw.expect(page.locator("#solve")).to_be_disabled()
    if change == "clear":
        page.get_by_role("button", name="Clear").click()
    elif change == "operation":
        page.get_by_role("radio", name="Rank").check()
    elif change == "edit":
        page.get_by_label("Row 1, column 1").fill("3")
    else:
        page.locator("#augmented").uncheck()
    pw.expect(page.locator("#solve")).to_be_enabled()
    delayed[0].fulfill(json={"result": {"summary": "Stale answer"}, "steps": []})
    page.unroute("**/api/solve")
    page.wait_for_load_state("networkidle")
    pw.expect(page.locator("#output")).to_be_hidden()
    pw.expect(page.locator("#error")).to_be_hidden()


def test_augmented_grid_on_small_screen(page):
    page.set_viewport_size({"width": 360, "height": 760})
    page.locator("#rows").select_option("5")
    page.locator("#cols").select_option("6")
    pw.expect(page.get_by_role("textbox")).to_have_count(30)
    last = page.get_by_label("Row 5, column 6")
    last.scroll_into_view_if_needed()
    last.fill("1")
    assert page.locator(".grid-wrap").evaluate(
        "(el) => el.scrollWidth >= el.clientWidth && el.scrollLeft > 0"
    )
    page.locator("#solve").click()
    pw.expect(page.locator("#result")).to_contain_text("no solution")
    page.locator("#augmented").uncheck()
    pw.expect(page.locator("#cols")).to_have_value("5")
    pw.expect(page.locator("#output")).to_be_hidden()
    page.locator("#augmented").check()
    page.locator("#cols").select_option("6")
    pw.expect(last).to_have_value("1")
    page.locator("#cols").select_option("1")
    pw.expect(page.locator("#augmented")).to_be_disabled()
    pw.expect(page.locator("#augmented")).not_to_be_checked()
    page.locator("#clear").click()
    page.locator("#cols").select_option("5")
    page.locator("#augmented").check()
    page.locator("#cols").select_option("6")
    pw.expect(last).to_have_value("")


def test_error_focus_and_recovery(page):
    bad = page.get_by_label("Row 2, column 3")
    bad.fill("1/0")
    page.locator("#solve").click()
    pw.expect(bad).to_be_focused()
    pw.expect(bad).to_have_attribute("aria-invalid", "true")
    bad.fill("1/2")
    pw.expect(page.locator("#error")).to_be_hidden()
    page.locator("#solve").click()
    pw.expect(page.locator("#result")).to_be_visible()


def test_solution_navigation_and_highlights(page):
    page.get_by_text("Infinitely many solutions", exact=True).click()
    prev, next_step = page.locator("#previous"), page.locator("#next")
    count = page.locator("#step-count")
    pw.expect(prev).to_be_disabled()
    pw.expect(count).to_contain_text("Step 1 of")
    next_step.click()
    pw.expect(count).to_contain_text("Step 2 of")
    pw.expect(page.locator("#steps figcaption")).to_have_text(["Before", "After"])
    pw.expect(page.locator("td.pivot")).to_have_count(1)
    pw.expect(page.locator("tr:first-child td:first-child")).to_have_class("pivot")
    pw.expect(page.locator("tr:nth-child(2) td.changed")).to_have_count(4)
    pw.expect(page.locator("td.divider")).to_have_count(3)
    next_step.press("ArrowRight")
    pw.expect(count).to_contain_text("Step 3 of")
    next_step.press("ArrowLeft")
    pw.expect(count).to_contain_text("Step 2 of")
    total = int(count.inner_text().split()[-1])
    page.locator("#toggle-steps").click()
    pw.expect(page.locator("#steps li")).to_have_count(total)
    pw.expect(next_step).to_be_hidden()
    page.locator("#toggle-steps").click()
    pw.expect(page.locator("#steps li")).to_have_count(1)
    pw.expect(count).to_contain_text("Step 2 of")
    for _ in range(total - 2):
        next_step.click()
    pw.expect(next_step).to_be_disabled()
    prev.click()
    pw.expect(next_step).to_be_enabled()
    page.locator("#examples").get_by_text("One solution", exact=True).click()
    pw.expect(count).to_contain_text("Step 1 of")


@pytest.mark.parametrize("operation", [
    "RREF", "REF", "Determinant", "Eigenvalues", "Inverse", "Rank", "Null space",
])
def test_full_solution_fits_mobile(page, operation):
    page.set_viewport_size({"width": 360, "height": 760})
    page.get_by_role("radio", name=operation, exact=True).check()
    page.locator(".example").first.click()
    page.locator("#toggle-steps").click()
    assert page.locator("#steps li").count() > 1
    assert page.locator("#steps .katex").count()
    assert not page.locator(".katex-error").count()
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
