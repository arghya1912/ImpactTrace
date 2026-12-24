"""Offline public-demo API checks; optional PostgreSQL quota SQL check.

Run: python -m evaluation.public_demo_evaluation
Set IMPACTTRACE_TEST_QUOTA_DB=1 to also check SQL against a temporary
table in POSTGRES_URI. No real Gemini, Neo4j or Qdrant calls.
"""

import os
import time
import unittest
from datetime import timedelta
from threading import Lock
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

from fastapi import HTTPException
from fastapi.testclient import TestClient

from api.main import app
from api.jobs import JobManager
from api.public_demo import (
    COOKIE, CREATE_QUOTA, PublicDemo, checkpoint_id,
    load_public_demo, reserve_daily, utc_now
)

HEADERS = {"X-ImpactTrace-Request": "1"}
QUESTION = {"question": "What depends on payment?"}


class FakeQuota:
    def __init__(self, limit=50):
        self.limit = limit
        self.used = 0

    def reserve(self):
        if self.used >= self.limit:
            raise HTTPException(429, "Daily budget exhausted.", headers={"Retry-After": "60"})
        self.used += 1


class FakeWorkflow:
    def __init__(self):
        self.ids = []

    def invoke(self, inputs, config):
        self.ids.append(config["configurable"]["thread_id"])
        return {
            "decision": {},
            "result": {
                "answer": {"claims": [], "limitations": ["Test response."]},
                "evidence": []
            }
        }

    def stream(self, inputs, config, **kwargs):
        self.result = self.invoke(inputs, config)
        yield {"route": {}}

    def get_state(self, config):
        return SimpleNamespace(next=(), values=self.result)


class PublicDemoTests(unittest.TestCase):
    def setUp(self):
        self.quota = FakeQuota()
        self.demo = PublicDemo("a" * 64, self.quota, per_visitor=5, per_peer=20)
        app.state.public_demo = self.demo
        app.state.demo_auth = None
        app.state.role = "developer"
        app.state.workflow_lock = Lock()
        app.state.jobs = JobManager(app.state.workflow_lock)
        app.state.workflow = FakeWorkflow()
        # Do not enter TestClient as a context manager: no real startup.
        self.a = TestClient(app, base_url="https://testserver", headers=HEADERS)
        self.b = TestClient(app, base_url="https://testserver", headers=HEADERS)

    def tearDown(self):
        app.state.jobs.shutdown()
        self.a.close()
        self.b.close()

    def session(self, client):
        response = client.get("/api/health")
        self.assertEqual(response.status_code, 200, response.text)
        token = client.cookies.get(COOKIE)
        owner = self.demo.verify(token)
        self.assertIsNotNone(owner)
        return owner

    def done(self, client, job_id):
        for _ in range(100):
            response = client.get(f"/api/jobs/{job_id}")
            self.assertEqual(response.status_code, 200, response.text)
            result = response.json()
            if result["status"] in {"succeeded", "failed"}:
                self.assertEqual(result["status"], "succeeded", result)
                return result
            time.sleep(0.01)
        self.fail("Job did not complete")

    def test_health_cookie_and_live_probe(self):
        self.assertEqual(self.a.get("/livez").status_code, 200)
        self.assertIsNone(self.a.cookies.get(COOKIE))
        response = self.a.get("/api/health")
        cookie = response.headers["set-cookie"].lower()
        for attribute in ("httponly", "secure", "samesite=strict"):
            self.assertIn(attribute, cookie)
        self.assertEqual(self.quota.used, 0)
        first = self.a.cookies.get(COOKIE)
        self.a.get("/health")
        self.assertEqual(self.a.cookies.get(COOKIE), first)

    def test_missing_and_tampered_cookie(self):
        self.assertEqual(self.a.post("/api/chat", json=QUESTION).status_code, 401)
        self.session(self.a)
        token = self.a.cookies.get(COOKIE)
        self.a.cookies.clear()
        self.a.cookies.set(COOKIE, token[:-1] + ("0" if token[-1] != "0" else "1"))
        self.assertEqual(self.a.post("/jobs", json=QUESTION).status_code, 401)
        self.assertEqual(self.quota.used, 0)

    def test_session_expires(self):
        _, token = self.demo.issue()
        with patch("api.public_demo.time.time", return_value=time.time() + 8 * 86400):
            self.assertIsNone(self.demo.verify(token))

    def test_cross_site_and_header_rejected(self):
        self.session(self.a)
        for path in ("/chat", "/api/chat", "/jobs", "/api/jobs"):
            response = self.a.post(path, json=QUESTION, headers={"X-ImpactTrace-Request": "0"})
            self.assertEqual(response.status_code, 403)
            response = self.a.post(path, json=QUESTION, headers={"Sec-Fetch-Site": "cross-site"})
            self.assertEqual(response.status_code, 403)
        self.assertEqual(self.quota.used, 0)

    def test_request_size_and_validation(self):
        self.session(self.a)
        response = self.a.post("/api/chat", json={"question": "x" * 70000})
        self.assertEqual(response.status_code, 413)
        response = self.a.post("/api/chat", json={"question": "x" * 4001})
        self.assertEqual(response.status_code, 422)
        self.assertEqual(self.quota.used, 0)

    def test_checkpoint_and_job_isolation(self):
        first, second = self.session(self.a), self.session(self.b)
        self.assertNotEqual(first, second)
        thread = str(uuid4())
        body = {**QUESTION, "thread_id": thread}
        response = self.a.post("/api/jobs", json=body)
        self.assertEqual(response.status_code, 202, response.text)
        job_id = response.json()["job_id"]
        self.done(self.a, job_id)
        for path in (f"/jobs/{job_id}", f"/api/jobs/{job_id}"):
            self.assertEqual(self.b.get(path).status_code, 404)
        response = self.b.post("/chat", json=body)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(app.state.workflow.ids, [
            checkpoint_id("developer", thread, first),
            checkpoint_id("developer", thread, second)
        ])
        # Same visitor plus thread reuses the first checkpoint.
        self.assertEqual(self.a.post("/api/chat", json=body).status_code, 200)
        self.assertEqual(app.state.workflow.ids[-1], app.state.workflow.ids[0])
        self.assertEqual(self.quota.used, 3)

    def test_visitor_limit_shared_by_aliases(self):
        self.session(self.a)
        for path in ("/chat", "/api/chat", "/chat", "/api/chat", "/chat"):
            self.assertEqual(self.a.post(path, json=QUESTION).status_code, 200)
        for path in ("/chat", "/api/chat", "/jobs", "/api/jobs"):
            response = self.a.post(path, json=QUESTION)
            self.assertEqual(response.status_code, 429)
            self.assertIn("retry-after", response.headers)
        self.assertEqual(self.quota.used, 5)

    def test_peer_limit_ignores_forged_proxy_headers(self):
        self.demo.per_peer = 1
        self.session(self.a)
        self.session(self.b)
        self.assertEqual(self.a.post("/chat", json=QUESTION).status_code, 200)
        self.assertEqual(self.b.post("/jobs", json=QUESTION,
                                     headers={"X-Forwarded-For": "198.51.100.1"}).status_code, 429)
        self.assertEqual(self.quota.used, 1)

    def test_global_quota_and_lock_released(self):
        self.quota.limit = 1
        self.session(self.a)
        self.session(self.b)
        self.assertEqual(self.a.post("/chat", json=QUESTION).status_code, 200)
        self.assertEqual(self.b.post("/jobs", json=QUESTION).status_code, 429)
        # A second denial must not be reported as 'busy' after a failed reservation.
        self.assertEqual(self.b.post("/api/chat", json=QUESTION).status_code, 429)

    def test_busy_does_not_consume_budget(self):
        self.session(self.a)
        self.session(self.b)
        app.state.workflow_lock.acquire()
        try:
            for path in ("/chat", "/api/jobs"):
                self.assertEqual(self.a.post(path, json=QUESTION).status_code, 503)
            self.assertEqual(self.quota.used, 0)
        finally:
            app.state.workflow_lock.release()

    def test_basic_auth_still_works(self):
        app.state.public_demo = None
        app.state.demo_auth = b"private:example-password"
        self.assertEqual(self.a.get("/health").status_code, 401)
        self.assertEqual(self.a.get("/livez").status_code, 200)
        self.assertEqual(self.a.post("/chat", json=QUESTION,
                                     auth=("private", "example-password")).status_code, 200)
        self.assertEqual(self.a.post("/api/chat", json=QUESTION,
            auth=("private", "example-password"),
            headers={"X-ImpactTrace-Request": "0"}).status_code, 403)
        self.assertTrue(app.state.workflow.ids[0].startswith("api:developer:"))

    def test_configuration_fails_closed(self):
        with patch.dict(os.environ, {
            "IMPACTTRACE_PUBLIC_DEMO": "1",
            "IMPACTTRACE_AUTH_REQUIRED": "1"
        }):
            with self.assertRaises(RuntimeError):
                load_public_demo()
        with patch.dict(os.environ, {
            "IMPACTTRACE_PUBLIC_DEMO": "0",
            "IMPACTTRACE_AUTH_REQUIRED": "0",
            "RENDER": "true"
        }):
            with self.assertRaises(RuntimeError):
                load_public_demo()


@unittest.skipUnless(os.getenv("IMPACTTRACE_TEST_QUOTA_DB") == "1",
                     "Optional actual PostgreSQL test")
class PostgresQuotaTests(unittest.TestCase):
    def test_atomic_quota_sql(self):
        import psycopg

        # Temporary table shadows production table for this connection only.
        with psycopg.connect(os.environ["POSTGRES_URI"], autocommit=True,
                             connect_timeout=10, prepare_threshold=None) as conn:
            conn.execute(CREATE_QUOTA.replace("CREATE TABLE IF NOT EXISTS", "CREATE TEMP TABLE", 1))
            now = utc_now()
            reserve_daily(conn, 2, now)
            reserve_daily(conn, 2, now)
            with self.assertRaises(HTTPException) as caught:
                reserve_daily(conn, 2, now)
            self.assertEqual(caught.exception.status_code, 429)
            self.assertEqual(conn.execute(
                "SELECT used FROM pg_temp.impacttrace_demo_daily_quota WHERE day = %s",
                (now.date(),)
            ).fetchone()[0], 2)
            reserve_daily(conn, 2, now + timedelta(days=1))


if __name__ == "__main__":
    unittest.main(verbosity=2)
