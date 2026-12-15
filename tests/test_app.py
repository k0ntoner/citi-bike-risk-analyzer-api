"""Application startup test, the counterpart of Spring's ``contextLoads()``.

Fails if a module does not import, a service constructor does not match how
``create_app`` builds it, or the app cannot start. Needs no database: migrations
are turned off, the engine connects lazily and ``/health`` does not query it.
"""

from fastapi.testclient import TestClient

from bikeflow.api.app import create_app


def test_app_starts_and_reports_health():
    with TestClient(create_app(migrate=False)) as client:  # runs the lifespan, like starting the context
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_scheduler_starts_with_the_app_and_reports_the_next_run():
    with TestClient(create_app(migrate=False, scheduler_enabled=True)) as client:
        body = client.get("/schedule").json()

    assert (body["enabled"], body["cron"], body["timezone"]) == (True, "0 3 5 * *", "America/New_York")
    assert body["next_run_time"].endswith("-05:00") or body["next_run_time"].endswith("-04:00")


def test_scheduler_can_be_disabled():
    with TestClient(create_app(migrate=False, scheduler_enabled=False)) as client:
        body = client.get("/schedule").json()

    assert body["enabled"] is False and body["next_run_time"] is None
