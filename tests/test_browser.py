"""Run with RUNBOOK_BROWSER_URL pointing at a local demo service."""

import os

import pytest

pytestmark = pytest.mark.browser


def test_customer_search_policy_evidence_and_evaluation_in_browser(tmp_path):
    url = os.getenv("RUNBOOK_BROWSER_URL")
    if not url:
        pytest.skip("set RUNBOOK_BROWSER_URL to run the browser flow")
    from playwright.sync_api import sync_playwright

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(url)
        page.get_by_role("heading", name="Customer workspace").wait_for()
        page.get_by_label("Customer ID").fill("C00001")
        page.get_by_role("button", name="Load customer", exact=True).click()
        page.get_by_test_id("risk-probability").wait_for()
        assert "%" in page.get_by_test_id("risk-probability").inner_text()
        assert "Credit card \u00b7 Snapshot" in page.locator("#customerMeta").text_content()
        page.get_by_label("Policy question").fill("What does HARDSHIP-01 require?")
        page.get_by_role("button", name="Find policy").click()
        page.get_by_test_id("policy-citations").get_by_text("Financial hardship", exact=True).wait_for()
        page.get_by_label("Policy question").fill("What will the weather be on Jupiter tomorrow?")
        page.get_by_role("button", name="Find policy").click()
        page.get_by_text("Not in the docs.", exact=True).wait_for()
        page.get_by_role("button", name="Evaluation", exact=True).click()
        page.get_by_role("heading", name="Measured results").wait_for()
        page.get_by_text("ROC-AUC", exact=True).wait_for()
        page.screenshot(path=str(tmp_path / "evaluation.png"), full_page=True)
        page.get_by_role("button", name="Customers", exact=True).click()
        page.set_viewport_size({"width": 390, "height": 844})
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth") is True
        page.get_by_label("Customer ID").fill("missing")
        page.get_by_role("button", name="Load customer", exact=True).click()
        page.get_by_text("Customer not found.", exact=True).wait_for()
        assert errors == []
        browser.close()


def test_failed_evaluation_refresh_clears_old_metrics():
    url = os.getenv("RUNBOOK_BROWSER_URL")
    if not url:
        pytest.skip("set RUNBOOK_BROWSER_URL to run the browser flow")
    from playwright.sync_api import expect, sync_playwright

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page()
        page.goto(url)
        page.get_by_role("button", name="Evaluation", exact=True).click()
        page.get_by_text("ROC-AUC", exact=True).wait_for()
        page.get_by_role("button", name="Customers", exact=True).click()
        page.route(
            "**/api/model",
            lambda route: route.fulfill(status=503, json={"detail": "Model temporarily unavailable."}),
        )
        page.get_by_role("button", name="Evaluation", exact=True).click()
        page.get_by_text("Model temporarily unavailable.", exact=True).wait_for()
        expect(page.locator("#modelMetrics")).to_be_empty()
        expect(page.locator("#retrievalRows")).to_be_empty()
        browser.close()


def test_changing_access_key_during_load_resets_controls():
    url = os.getenv("RUNBOOK_BROWSER_URL")
    if not url:
        pytest.skip("set RUNBOOK_BROWSER_URL to run the browser flow")
    from playwright.sync_api import expect, sync_playwright

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page()
        page.goto(url)
        page.locator("#customerList button").first.wait_for()
        pending = []
        page.route("**/api/customers/C00001", lambda route: pending.append(route))
        page.get_by_label("Customer ID").fill("C00001")
        button = page.get_by_role("button", name="Load customer", exact=True)
        button.click()
        expect(button).to_be_disabled()
        page.get_by_text("Access key", exact=True).click()
        page.get_by_role("button", name="Apply key").click()
        expect(button).to_be_enabled()
        for route in pending:
            route.abort()
        browser.close()
