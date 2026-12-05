import io
import json
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from eval import embedding_probe as probe


class EmbeddingProbeTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {"ROUTERAI_API_KEY": "mock-key"}))
        self.connect = self.enterContext(patch.object(probe.http.client, "HTTPSConnection"))
        self.connection = self.connect.return_value
        self.response = self.connection.getresponse.return_value
        self.response.status = 200

    def run_probe(self, *args):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            status = probe.main(list(args))
        return status, stdout.getvalue(), stderr.getvalue()

    def test_dry_run_shows_request_without_reading_key_or_network(self):
        with patch.object(probe.os, "getenv") as getenv:
            status, stdout, stderr = self.run_probe()
        getenv.assert_not_called()
        self.connect.assert_not_called()
        self.assertEqual(status, 0)
        self.assertEqual(stderr, "")
        self.assertIn("POST https://routerai.ru/api/v1/embeddings", stdout)
        self.assertIn("docker compose run --rm embedding-probe --live", stdout)
        payload = json.loads(stdout[stdout.index("{"):stdout.rindex("}") + 1])
        self.assertEqual(payload, {
            "model": "qwen/qwen3-embedding-8b",
            "input": list(probe.INPUTS),
            "encoding_format": "float",
        })
        self.assertRegex(payload["input"][0], r"^Instruct: [ -~]+\nQuery: [А-Яа-я]")
        self.assertTrue(all("Instruct:" not in document for document in payload["input"][1:]))

    def test_live_sends_one_batch_and_uses_response_indices(self):
        mock_reply = {
            "data": [
                {"index": 2, "embedding": [0, 3]},
                {"index": 0, "embedding": [2, 0]},
                {"index": 1, "embedding": [4, 3]},
            ],
            "provider": "mock-provider",
            "usage": {"prompt_tokens": 30, "total_tokens": 30},
        }
        self.response.read.return_value = json.dumps(mock_reply).encode()
        status, stdout, stderr = self.run_probe("--live")
        self.connect.assert_called_once_with("routerai.ru", timeout=30)
        self.connection.request.assert_called_once()
        self.connection.close.assert_called_once()
        self.response.close.assert_called_once()
        args, kwargs = self.connection.request.call_args
        self.assertEqual(args, ("POST", "/api/v1/embeddings"))
        self.assertEqual(kwargs["headers"], {
            "Authorization": "Bearer mock-key",
            "Content-Type": "application/json",
        })
        self.assertEqual(json.loads(kwargs["body"]), {
            "model": "qwen/qwen3-embedding-8b",
            "input": list(probe.INPUTS),
            "encoding_format": "float",
        })
        self.assertEqual(status, 0)
        self.assertEqual(stderr, "")
        self.assertNotIn("mock-key", stdout)
        report = json.loads(stdout)
        self.assertEqual(set(report), {"model", "dimension", "provider", "cosine", "usage"})
        self.assertEqual(report["dimension"], 2)
        self.assertEqual(report["provider"], "mock-provider")
        self.assertEqual(report["usage"], mock_reply["usage"])
        self.assertAlmostEqual(report["cosine"]["candidate_1"], 0.8)
        self.assertAlmostEqual(report["cosine"]["candidate_2"], 0.0)

    def test_live_requires_key_before_connecting(self):
        with patch.dict(os.environ, {"ROUTERAI_API_KEY": ""}):
            status, stdout, stderr = self.run_probe("--live")
        self.connect.assert_not_called()
        self.assertEqual(status, 1)
        self.assertEqual(stdout, "")
        self.assertIn(".env", stderr)

    def test_http_errors_do_not_read_body_or_follow_redirect(self):
        cases = {
            302: "не вернул эмбеддинги",
            401: "проверьте ROUTERAI_API_KEY",
            429: "ограничил частоту",
        }
        for http_status, message in cases.items():
            with self.subTest(http_status=http_status):
                self.connect.reset_mock()
                self.response.status = http_status
                status, stdout, stderr = self.run_probe("--live")
                self.connect.assert_called_once()
                self.connection.request.assert_called_once()
                self.response.read.assert_not_called()
                self.assertEqual(status, 1)
                self.assertEqual(stdout, "")
                self.assertIn(f"HTTP {http_status}", stderr)
                self.assertIn(message, stderr)
                self.assertNotIn("mock-key", stderr)

    def test_invalid_json_and_timeout_have_safe_messages(self):
        self.response.read.return_value = b"mock-key is not JSON"
        for error in (None, TimeoutError("mock-key")):
            with self.subTest(error=error):
                self.response.read.side_effect = error
                status, stdout, stderr = self.run_probe("--live")
                self.assertEqual(status, 1)
                self.assertEqual(stdout, "")
                self.assertIn("время ожидания" if error else "JSON", stderr)
                self.assertNotIn("mock-key", stderr)

    def test_rejects_bad_embeddings(self):
        entries = [{"index": index, "embedding": [1, 0]} for index in range(3)]
        invalid = (
            ({"index": 1, "embedding": [1, 0]}, "индексы"),
            ({"index": 3, "embedding": [1, 0]}, "индексы"),
            ({"index": 2, "embedding": []}, "непустым"),
            ({"index": 2, "embedding": [1]}, "размерности"),
            ({"index": 2, "embedding": [True, 1]}, "нечисловое"),
            ({"index": 2, "embedding": [float("nan"), 1]}, "неконечное"),
            ({"index": 2, "embedding": [0, 0]}, "нулевую"),
        )
        for item, message in invalid:
            with self.subTest(item=item):
                with self.assertRaisesRegex(probe.ProbeError, message):
                    probe.summarize({"data": [*entries[:2], item]}, "mock-key")
        with self.assertRaisesRegex(probe.ProbeError, "три эмбеддинга"):
            probe.summarize({"data": entries[:2]}, "mock-key")
