from __future__ import annotations

import json
import os
import tempfile
import unittest
from http import HTTPStatus
from pathlib import Path
from unittest.mock import patch

import agent
import main as app_main
import tools
from web_ui import ChatWebApp


class ToolsTests(unittest.TestCase):
    def test_calculate_valid_expressions(self) -> None:
        self.assertEqual(tools.calculate.invoke({"expression": "2 + 2 * 10"}), "22")
        self.assertEqual(tools.calculate.invoke({"expression": "sqrt(144) + 3**2"}), "21")

    def test_calculate_rejects_unsafe_code(self) -> None:
        res = tools.calculate.invoke({"expression": "__import__('os').system('echo hi')"})
        self.assertIn("Calculation error", res)

    def test_get_current_datetime(self) -> None:
        res = tools.get_current_datetime.invoke({})
        self.assertRegex(res, r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}")

    def test_save_note_strips_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            with patch.object(tools, "NOTES_DIR", tmp_path):
                res = tools.save_note.invoke({"filename": "../evil_note", "content": "hello"})
                self.assertEqual(res, "Saved note to notes/evil_note.md")
                saved = tmp_path / "evil_note.md"
                self.assertTrue(saved.exists())
                self.assertEqual(saved.read_text(encoding="utf-8"), "hello")

    def test_web_search_formats_results(self) -> None:
        fake_results = [
            {"title": "Python", "href": "https://python.org", "body": "Official site"},
        ]
        with patch("tools.DDGS") as mock_ddgs:
            mock_ddgs.return_value.text.return_value = fake_results
            res = tools.web_search.invoke({"query": "python"})
        self.assertIn("Python", res)
        self.assertIn("https://python.org", res)

    def test_wikipedia_lookup_handles_success(self) -> None:
        class FakePage:
            title = "Sieć neuronowa"
            url = "https://pl.wikipedia.org/wiki/Sieć_neuronowa"

        with (
            patch("tools.wikipedia.set_lang"),
            patch("tools.wikipedia.summary", return_value="Krótki opis."),
            patch("tools.wikipedia.page", return_value=FakePage()),
        ):
            res = tools.wikipedia_lookup.invoke({"query": "sieć neuronowa", "language": "pl"})
        self.assertIn("Sieć neuronowa", res)
        self.assertIn("Krótki opis.", res)


class AgentTests(unittest.TestCase):
    def test_missing_api_key_raises(self) -> None:
        clean_env = {
            k: v
            for k, v in os.environ.items()
            if k not in {"OPENAI_API_KEY", "ANTHROPIC_API_KEY", "AI_PROVIDER"}
        }
        with patch.dict(os.environ, clean_env, clear=True):
            cfg = agent.ChatConfig(provider="auto")
            with self.assertRaises(agent.MissingAPIKeyError):
                agent.resolve_provider_and_model(cfg)

    def test_demo_session_memory_and_tools(self) -> None:
        cfg = agent.ChatConfig(provider="demo")
        session = agent.ChatSession(config=cfg)

        r1 = session.send("Cześć!")
        self.assertIn("trybie demo", r1.text.lower())

        r2 = session.send("Policz 15 * 4 + 2")
        self.assertIn("62", r2.text)
        self.assertIn("calculate", r2.tools_used)

        r3 = session.send("Która jest teraz godzina?")
        self.assertIn("get_current_datetime", r3.tools_used)

        self.assertEqual(len(session.get_history_dicts()), 6)
        session.clear()
        self.assertEqual(len(session.get_history_dicts()), 0)

    def test_structured_mode_returns_valid_schema(self) -> None:
        cfg = agent.ChatConfig(provider="demo", structured_mode=True)
        session = agent.ChatSession(config=cfg)

        reply = session.send("Policz 9 * 9")
        self.assertIsNotNone(reply.structured)
        parsed = agent.StructuredResponse.model_validate(reply.structured)
        self.assertIn("81", parsed.summary)
        self.assertIn("calculate", parsed.tools_used)


class WebUITests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.patcher_agent = patch.object(agent, "NOTES_DIR", Path(self.tmp.name))
        self.patcher_tools = patch.object(tools, "NOTES_DIR", Path(self.tmp.name))
        self.patcher_agent.start()
        self.patcher_tools.start()

        cfg = agent.ChatConfig(provider="demo")
        self.session = agent.ChatSession(config=cfg)
        self.app = ChatWebApp(self.session)

    def tearDown(self) -> None:
        self.patcher_agent.stop()
        self.patcher_tools.stop()
        self.tmp.cleanup()

    def _post_json(self, path: str, payload: dict | None = None) -> tuple[HTTPStatus, dict]:
        raw = json.dumps(payload or {}).encode("utf-8")
        status, content_type, body = self.app.handle_post(path, raw)
        self.assertIn("application/json", content_type)
        return status, json.loads(body.decode("utf-8"))

    def test_web_chat_endpoints(self) -> None:
        status, content_type, html_bytes = self.app.handle_get("/")
        self.assertEqual(status, HTTPStatus.OK)
        self.assertIn("text/html", content_type)
        self.assertIn("eyai Chat", html_bytes.decode("utf-8"))

        status, _, status_bytes = self.app.handle_get("/api/status")
        self.assertEqual(status, HTTPStatus.OK)
        status_data = json.loads(status_bytes.decode("utf-8"))
        self.assertEqual(status_data["provider"], "demo")
        self.assertFalse(status_data["structured_mode"])

        code, chat_data = self._post_json("/api/chat", {"message": "Policz 7 * 8"})
        self.assertEqual(code, HTTPStatus.OK)
        self.assertIn("56", chat_data["reply"])
        self.assertIn("calculate", chat_data["tools_used"])

        status, _, hist_bytes = self.app.handle_get("/api/history")
        self.assertEqual(status, HTTPStatus.OK)
        hist_data = json.loads(hist_bytes.decode("utf-8"))
        self.assertEqual(len(hist_data["history"]), 2)

        code, mode_data = self._post_json("/api/mode", {"structured_mode": True})
        self.assertEqual(code, HTTPStatus.OK)
        self.assertTrue(mode_data["structured_mode"])

        code, save_data = self._post_json("/api/save")
        self.assertEqual(code, HTTPStatus.OK)
        self.assertTrue(save_data["path"].startswith("notes/"))

        code, clear_data = self._post_json("/api/clear")
        self.assertEqual(code, HTTPStatus.OK)
        self.assertTrue(clear_data["cleared"])

    def test_empty_message_and_bad_json_return_400(self) -> None:
        code, data = self._post_json("/api/chat", {"message": "   "})
        self.assertEqual(code, HTTPStatus.BAD_REQUEST)
        self.assertIn("error", data)

        code, _, body = self.app.handle_post("/api/chat", b"{not-json")
        self.assertEqual(code, HTTPStatus.BAD_REQUEST)
        self.assertIn("error", json.loads(body.decode("utf-8")))


class CLITests(unittest.TestCase):
    def test_cli_single_message_demo(self) -> None:
        exit_code = app_main.main(["--demo", "-m", "Policz 6 * 7"])
        self.assertEqual(exit_code, 0)

    def test_cli_single_message_structured_demo(self) -> None:
        exit_code = app_main.main(["--demo", "--structured", "-m", "Cześć"])
        self.assertEqual(exit_code, 0)


if __name__ == "__main__":
    unittest.main()
