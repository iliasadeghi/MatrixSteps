"""Check the real frontend against the in-process FastAPI app in a fresh browser."""

import os
from urllib.parse import urlsplit

import pytest
from fastapi.testclient import TestClient

from matrixsteps.api import app


@pytest.fixture(scope="module")
def browser():
    pw = pytest.importorskip("playwright.sync_api")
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
