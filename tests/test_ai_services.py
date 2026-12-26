"""Three AI services, each with one default and an override where the work is
done (v1.33.0).

Run from the repo root:  python -m unittest discover -s tests

The user (23 December 2026): "We have 3 integrations, Generation for image and
video, and chat. Each can be set default but then optionally overridden."
"""
import json
import shutil
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _test_root import ROOT as _ROOT  # noqa: E402  (before dream_step, see there)

import dream_step as ds  # noqa: E402
import gemini_image  # noqa: E402
import gemini_text  # noqa: E402


def tearDownModule():
    shutil.rmtree(_ROOT, ignore_errors=True)


class ConfigCase(unittest.TestCase):
    def config(self, **values):
        (_ROOT / "config").mkdir(parents=True, exist_ok=True)
        (_ROOT / "config" / "config.json").write_text(json.dumps(
            {"creative_model": "writer", "vision_model": "seer", "ollama_url": "http://127.0.0.1:9", **values}), encoding="utf-8")
        return ds.load_config()


class ChoiceTest(ConfigCase):
    def test_pictures_are_checked_by_the_writer_or_by_their_own_choice(self):
        self.assertEqual(ds.picture_checker(self.config(vision_backend="same")), ("ollama", "writer"))
        self.assertEqual(ds.picture_checker(self.config(vision_backend="same", creative_backend="gemini", gemini_text_model="g")),
                         ("gemini", "g"))
        self.assertEqual(ds.picture_checker(self.config(vision_backend="ollama", creative_backend="gemini")), ("ollama", "seer"))

    def test_a_check_that_was_free_stays_free(self):
        # Saved before "same" existed, by someone who writes with Gemini.
        self.assertEqual(ds.picture_checker(self.config(creative_backend="gemini")), ("ollama", "seer"))

    def test_the_mixed_picture_choices_are_read_as_comfyui(self):
        for old in ("first_gemini_rest_local", "first_local_rest_gemini", None):
            self.assertEqual(self.config(kf_backend=old)["kf_backend"], "all_local")
        self.assertEqual(self.config(kf_backend="all_gemini")["kf_backend"], "all_gemini")

    def test_one_picture_can_be_drawn_by_the_other(self):
        with mock.patch.object(gemini_image, "is_enabled", return_value=True):
            self.config(kf_backend="all_local")
            self.assertEqual(ds.picture_service({}), "local")
            self.assertEqual(ds.picture_service({"draw_with": "gemini"}), "gemini")
            # A switch the tool once set by itself no longer counts.
            self.assertEqual(ds.picture_service({"first_frame_source": "online"}), "local")
            self.config(kf_backend="all_gemini")
            self.assertEqual(ds.picture_service({"draw_with": "local"}), "local")


class ChatTest(ConfigCase):
    def ask(self, model, model_name=None):
        answer = ({"reply": "hi", "proposals": []}, [])
        with mock.patch.object(ds, "build_chat_payload", return_value={}), mock.patch.object(ds, "_render_creative_prompt", return_value="p"), \
                mock.patch.object(gemini_text, "generate_json_with_tools", return_value=answer) as gemini, \
                mock.patch.object(ds, "_ollama_tool_completion", return_value=answer) as ollama:
            self.assertEqual(ds.chat_with_agent("P", "hello", [], "", model, model_name)["reply"], "hi")
        return "gemini" if gemini.called else "ollama", (gemini if gemini.called else ollama).call_args.kwargs["model"]

    def test_chat_follows_the_writer_unless_told_otherwise(self):
        self.config(creative_backend="gemini", gemini_text_model="g")
        self.assertEqual(self.ask(""), ("gemini", "g"))
        self.assertEqual(self.ask("ollama", "small"), ("ollama", "small"))
        self.config(creative_backend="ollama")
        self.assertEqual(self.ask("")[0], "ollama")


class GeminiToolsTest(ConfigCase):
    """The tool rounds, against a stand-in for Gemini."""

    def setUp(self):
        self.asked, self.answers = [], []
        case = self

        class Gemini(BaseHTTPRequestHandler):
            def do_POST(self):
                case.asked.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                data = json.dumps({"candidates": [{"content": {"parts": case.answers.pop(0)}}]}).encode()
                self.send_response(200)
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *_):
                pass
        server = HTTPServer(("127.0.0.1", 0), Gemini)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        patch = mock.patch.object(gemini_text, "API_BASE", f"http://127.0.0.1:{server.server_port}")
        patch.start()
        self.addCleanup(patch.stop)

    def run_tools(self, fn):
        tools = [{"type": "function", "function": {"name": "look", "description": "d", "parameters": {"type": "object", "properties": {}}}},
                 {"type": "function", "function": {"name": "get", "description": "d", "parameters": {
                     "type": "object", "properties": {"number": {"type": "integer"}}, "required": ["number"]}}}]
        return gemini_text.generate_json_with_tools("hello", tools, {"get": fn}, model="m", api_key="k")[0]

    def test_a_tool_is_run_and_its_answer_sent_back(self):
        call = {"functionCall": {"name": "get", "args": {"number": 7}, "id": "c1"}, "thoughtSignature": "sig"}
        self.answers = [[call], [{"text": '{"reply": "seven"}'}]]
        self.assertEqual(self.run_tools(lambda number: f"video {number}"), {"reply": "seven"})
        first, second = self.asked
        declared = first["tools"][0]["functionDeclarations"]
        self.assertNotIn("parameters", declared[0])
        self.assertIn("number", declared[1]["parameters"]["properties"])
        self.assertEqual(second["contents"][1], {"role": "model", "parts": [call]})      # with its signature
        self.assertEqual(second["contents"][2]["parts"], [
            {"functionResponse": {"id": "c1", "name": "get", "response": {"result": "video 7"}}}])

    def test_a_failing_tool_is_told_to_the_model(self):
        self.answers = [[{"functionCall": {"name": "get"}}, {"functionCall": {"name": "gone"}}], [{"text": '{"reply": "sorry"}'}]]
        self.assertEqual(self.run_tools(lambda number: 1), {"reply": "sorry"})
        said = [p["functionResponse"]["response"]["result"] for p in self.asked[1]["contents"][2]["parts"]]
        self.assertIn("ERROR running get", said[0])
        self.assertIn("unknown tool", said[1])

    def test_an_answer_that_is_no_json_is_asked_for_once_more(self):
        self.answers = [[{"text": "sure!"}], [{"text": '{"reply": "ok"}'}]]
        self.assertEqual(self.run_tools(None), {"reply": "ok"})
        self.assertEqual(len(self.asked), 2)

    def test_tools_without_end_stop(self):
        self.answers = [[{"functionCall": {"name": "get", "args": {"number": 1}}}]] * 9
        with self.assertRaises(RuntimeError):
            self.run_tools(lambda number: 1)
        self.assertEqual(len(self.asked), 6)


if __name__ == "__main__":
    unittest.main()
