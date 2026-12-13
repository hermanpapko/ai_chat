from __future__ import annotations

import argparse
import os
import sys
from typing import Optional

from agent import ChatConfig, ChatSession, MissingAPIKeyError
from web_ui import run_web_ui


class _Colors:
    def __init__(self) -> None:
        enabled = sys.stdout.isatty() and not os.getenv("NO_COLOR")
        self.reset = "\033[0m" if enabled else ""
        self.bold = "\033[1m" if enabled else ""
        self.dim = "\033[2m" if enabled else ""
        self.cyan = "\033[36m" if enabled else ""
        self.green = "\033[32m" if enabled else ""
        self.yellow = "\033[33m" if enabled else ""
        self.red = "\033[31m" if enabled else ""


def _print_help(c: _Colors) -> None:
    print(
        f"{c.dim}Komendy czatu:\n"
        "  /help              Pokaż to menu\n"
        "  /tools             Lista dostępnych narzędzi\n"
        "  /history           Pokaż historię wiadomości\n"
        "  /clear             Wyczyść historię rozmowy\n"
        "  /structured        Przełącz tryb JSON (StructuredResponse)\n"
        "  /model <nazwa>     Zmień model (np. /model gpt-4o)\n"
        "  /save [nazwa]      Zapisz rozmowę w notes/\n"
        f"  exit / quit        Wyjście{c.reset}"
    )


def _handle_command(cmd_line: str, session: ChatSession, c: _Colors) -> bool:
    parts = cmd_line.strip().split(maxsplit=1)
    cmd = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if cmd in {"/exit", "/quit"}:
        return False

    if cmd == "/help":
        _print_help(c)
        return True

    if cmd == "/tools":
        print(f"{c.cyan}Dostępne narzędzia:{c.reset}")
        for tool in session.tools:
            desc = (tool.description or "").splitlines()[0]
            print(f"  - {c.bold}{tool.name}{c.reset}: {desc}")
        return True

    if cmd == "/clear":
        session.clear()
        print(f"{c.yellow}Historia rozmowy została wyczyszczona.{c.reset}")
        return True

    if cmd == "/history":
        history = session.get_history_dicts()
        if not history:
            print(f"{c.dim}Historia jest jeszcze pusta.{c.reset}")
            return True
        for item in history:
            label = "Ty" if item["role"] == "user" else "AI"
            color = c.green if item["role"] == "user" else c.cyan
            print(f"{color}{label}:{c.reset} {item['content']}")
        return True

    if cmd == "/structured":
        next_state = not session.config.structured_mode
        session.set_structured_mode(next_state)
        state_text = "włączony" if next_state else "wyłączony"
        print(f"{c.yellow}Ustrukturyzowany tryb JSON {state_text}.{c.reset}")
        return True

    if cmd == "/model":
        if not arg:
            print(f"{c.dim}Aktualny model: {session.provider}:{session.model_name}{c.reset}")
            return True
        try:
            session.set_model(arg)
            print(f"{c.yellow}Zmieniono model na {session.provider}:{session.model_name}{c.reset}")
        except Exception as exc:
            print(f"{c.red}Nie udało się zmienić modelu: {exc}{c.reset}")
        return True

    if cmd == "/save":
        try:
            saved_path = session.save_markdown(arg or None)
            print(f"{c.yellow}Rozmowa zapisana: notes/{saved_path.name}{c.reset}")
        except Exception as exc:
            print(f"{c.red}Błąd zapisu: {exc}{c.reset}")
        return True

    print(f"{c.red}Nieznana komenda: {cmd}. Wpisz /help, aby zobaczyć listę komend.{c.reset}")
    return True


def run_cli_chat(session: ChatSession) -> int:
    c = _Colors()
    print(
        f"{c.bold}{c.cyan}eyai — Czat AI{c.reset} "
        f"{c.dim}({session.provider}: {session.model_name}){c.reset}"
    )
    print(f"{c.dim}Wpisz wiadomość lub /help, aby zobaczyć komendy; exit, aby wyjść.{c.reset}\n")

    while True:
        try:
            user_input = input(f"{c.green}Ty>{c.reset} ").strip()
        except (KeyboardInterrupt, EOFError):
            print(f"\n{c.dim}Do zobaczenia!{c.reset}")
            return 0

        if not user_input:
            continue

        if user_input.lower() in {"exit", "quit", "wyjście", "wyjscie", "koniec"}:
            print(f"{c.dim}Do zobaczenia!{c.reset}")
            return 0

        if user_input.startswith("/"):
            if not _handle_command(user_input, session, c):
                print(f"{c.dim}Do zobaczenia!{c.reset}")
                return 0
            continue

        try:
            reply = session.send(user_input)
        except Exception as exc:
            print(f"{c.red}Błąd agenta: {exc}{c.reset}\n")
            continue

        if reply.tools_used:
            tools_str = ", ".join(reply.tools_used)
            print(f"{c.dim}[tools: {tools_str}]{c.reset}")
        print(f"{c.cyan}AI>{c.reset} {reply.text}\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="eyai — AI chat assistant powered by LangChain")
    parser.add_argument("--web", action="store_true", help="Launch browser web chat UI")
    parser.add_argument("--host", default="127.0.0.1", help="Web UI host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Web UI port (default: 8000)")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser for --web")
    parser.add_argument("--demo", action="store_true", help="Run in offline demo mode without API keys")
    parser.add_argument(
        "--provider",
        choices=["auto", "openai", "anthropic", "demo"],
        default=None,
        help="LLM provider override",
    )
    parser.add_argument("--model", default=None, help="Model name override")
    parser.add_argument(
        "--structured",
        action="store_true",
        help="Enable structured JSON output (topic, summary, sources, tools_used)",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable verbose LangChain agent logging")
    parser.add_argument("-m", "--message", default=None, help="Send a single message and exit")
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    provider = "demo" if args.demo else args.provider
    config = ChatConfig.from_env(
        provider=provider,
        model=args.model,
        structured_mode=args.structured,
        verbose=args.verbose,
    )

    try:
        session = ChatSession(config=config)
    except MissingAPIKeyError as exc:
        print(f"Błąd konfiguracji:\n{exc}", file=sys.stderr)
        print("Wskazówka: aby przetestować bez klucza API, uruchom: python main.py --demo", file=sys.stderr)
        return 1

    if args.message:
        reply = session.send(args.message)
        if reply.tools_used:
            print(f"[tools: {', '.join(reply.tools_used)}]")
        print(reply.text)
        return 0

    if args.web:
        run_web_ui(
            session,
            host=args.host,
            port=args.port,
            open_browser=not args.no_browser,
        )
        return 0

    return run_cli_chat(session)


if __name__ == "__main__":
    raise SystemExit(main())
