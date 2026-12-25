"""Runs the whole path against a small fake Ollama server. No model is needed."""
import contextlib
import io
import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock
import start_ollama
from gemini_adapter import GeminiError
from ollama_adapter import Ollama
from psc_objective import read_tasks


class Server(HTTPServer):
    def __init__(self):
        super().__init__(("127.0.0.1", 0), Handler)
        self.tasks = {t["prompt"]: t for t in read_tasks()[0]}
        self.installed, self.good, self.requests, self.break_after = False, True, [], None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, *objects, code=200):
        self.send_response(code)
        self.end_headers()
        self.wfile.write(b"".join(json.dumps(o).encode() + b"\n" for o in objects))

    def do_GET(self):
        models = [{"name": "qwen3.5:9b", "digest": "d1", "size": 5, "details": {"quantization_level": "Q4_K_M"}},
                  {"name": "big:cloud", "digest": "d2", "size": 5, "remote_host": "https://example.invalid"}]
        self.reply({"models": models if self.server.installed else []})

    def do_POST(self):
        s = self.server
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/api/pull":
            s.installed = True
            return self.reply({"status": "pulling", "total": 10, "completed": 5}, {"status": "success"})
        if s.break_after is not None and len(s.requests) >= s.break_after:
            return self.reply({"error": "out of memory"}, code=500)
        s.requests.append(body)
        t = s.tasks[body["prompt"]]
        answer = {"retain": t["optimal_edges"][0] if s.good else t["scar_edge"]}
        if t["variant"] == "count_audit":
            answer.update({k: t[k] for k in ("worlds_previous", "worlds_retrieved")})
        self.reply({"response": json.dumps(answer), "thinking": "SECRET", "done": True, "done_reason": "stop",
                    "prompt_eval_count": 900, "eval_count": 12})


class Tests(unittest.TestCase):
    def setUp(self):
        self.server = Server()
        threading.Thread(target=self.server.serve_forever, args=(0.01,), daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / "r"

    def main(self, *args):
        argv = ["start_ollama.py", "--out", str(self.out), "--port", str(self.server.server_port), *args]
        text = io.StringIO()
        with mock.patch("sys.argv", argv), contextlib.redirect_stdout(text), contextlib.redirect_stderr(text):
            return start_ollama.main(), text.getvalue()

    def test_check_is_balanced(self):
        chosen = start_ollama.check_tasks(read_tasks()[0])
        self.assertEqual(len({t["id"] for t in chosen}), 24)
        for key in ("scar_edge", "first_edge", "retrieved_edge"):
            self.assertEqual(sum(t["optimal_edges"] == [t[key]] for t in chosen), 12, key)

    def test_download_check_and_resume(self):
        self.server.break_after = 10
        code, text = self.main("--max-new", "30")
        self.assertEqual(code, 2)
        self.assertIn("out of memory", text)
        self.server.break_after = None
        code, text = self.main("--max-new", "30")
        self.assertEqual(code, 0, text)
        self.assertEqual(len(self.server.requests), 24 + 30)
        self.assertIn("not asked", text)
        code, text = self.main("--max-new", "6")
        self.assertEqual(code, 0, text)
        self.assertEqual(len(self.server.requests), 24 + 36)
        r = json.loads((self.out / "full" / "report.json").read_text("utf-8"))
        self.assertEqual((r["completed"], r["source"]), (36, "local_ollama_public_response"))
        self.assertIs(r["settings"]["think"], False)
        body = self.server.requests[-1]
        self.assertIs(body["think"], False)
        self.assertEqual(body["options"]["presence_penalty"], 0)
        self.assertGreater(body["options"]["num_ctx"], body["options"]["num_predict"])
        for f in self.out.rglob("*.json*"):
            self.assertNotIn("SECRET", f.read_text("utf-8"))
        self.assertEqual(self.main("--num-predict", "64")[0], 2)

    def test_switch_to_skipping_keeps_old_answers(self):
        self.assertEqual(self.main("--count-audit", "--max-new", "30")[0], 0)
        log = self.out / "full" / "answers.jsonl"
        before = log.read_bytes()
        audits = before.count(b"/count_audit")
        self.assertGreater(audits, 0)
        code, text = self.main()
        self.assertEqual(code, 0, text)
        self.assertTrue(log.read_bytes().startswith(before))
        r = json.loads((self.out / "full" / "report.json").read_text("utf-8"))
        self.assertEqual((r["completed"], r["skipped"], r["remaining"]), (432 + audits, 144 - audits, 0))
        self.assertEqual(r["by_variant"]["count_audit"]["completed"], audits)
        self.assertEqual(r["by_variant"]["neutral"]["valid_response"]["n"], 144)
        contrast = r["matched_contrasts"]["objective_contrasts"]["explicit_objective_minus_neutral"]["loss_density3"]
        self.assertEqual((contrast["families"], contrast["difference"]), (12, 0))
        self.assertEqual(len(self.server.requests), 24 + 432 + audits)

    def test_failed_check_stops(self):
        self.server.good = False
        code, text = self.main()
        self.assertEqual(code, 1)
        self.assertIn("12/24", text)
        self.assertEqual(len(self.server.requests), 24)
        self.assertFalse((self.out / "full").exists())

    def test_cloud_model_and_missing_server(self):
        self.server.installed = True
        with self.assertRaises(ValueError):
            Ollama(512, port=self.server.server_port).require_model("big:cloud")
        with self.assertRaises(GeminiError):
            Ollama(512, port=1).require_model("qwen3.5:4b")


if __name__ == "__main__":
    unittest.main(verbosity=2)
