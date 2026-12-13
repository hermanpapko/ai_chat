from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, List, Optional

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_classic.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from tools import NOTES_DIR, get_default_tools

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful, concise, and friendly AI chat assistant. "
    "Reply in Polish by default (or match the user's language if they write in another language). "
    "Use available tools when the user asks for current information, web search, "
    "Wikipedia facts, exact math calculations, current date/time, or saving notes. "
    "Cite sources when you used search or Wikipedia."
)

DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_ANTHROPIC_MODEL = "claude-sonnet-4-20250514"


class MissingAPIKeyError(RuntimeError):
    pass


class StructuredResponse(BaseModel):
    topic: str = Field(description="Short topic or title of the answer")
    summary: str = Field(description="Clear, concise summary answering the user")
    sources: list[str] = Field(default_factory=list, description="Sources or URLs used")
    tools_used: list[str] = Field(default_factory=list, description="Names of tools used")


Odpowiadaj = StructuredResponse


@dataclass
class ChatConfig:
    provider: str = "auto"
    model: Optional[str] = None
    temperature: float = 0.7
    base_url: Optional[str] = None
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    structured_mode: bool = False
    verbose: bool = False
    max_history_messages: int = 30

    @classmethod
    def from_env(
        cls,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        structured_mode: bool = False,
        verbose: bool = False,
    ) -> "ChatConfig":
        load_dotenv()
        env_provider = (provider or os.getenv("AI_PROVIDER") or "auto").strip().lower()
        env_model = model or os.getenv("AI_MODEL") or None
        env_base_url = os.getenv("OPENAI_BASE_URL") or None
        env_prompt = os.getenv("AI_SYSTEM_PROMPT") or DEFAULT_SYSTEM_PROMPT
        raw_temp = os.getenv("AI_TEMPERATURE", "0.7")
        try:
            temperature = float(raw_temp)
        except ValueError:
            temperature = 0.7

        return cls(
            provider=env_provider,
            model=env_model,
            temperature=temperature,
            base_url=env_base_url,
            system_prompt=env_prompt,
            structured_mode=structured_mode,
            verbose=verbose,
        )


@dataclass
class ChatReply:
    text: str
    tools_used: list[str] = field(default_factory=list)
    structured: Optional[dict[str, Any]] = None
    provider: str = ""
    model: str = ""


class DemoChatModel(BaseChatModel):
    model_name: str = "demo-local"

    @property
    def _llm_type(self) -> str:
        return "demo-chat"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "DemoChatModel":
        return self

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> ChatResult:
        last_msg = messages[-1] if messages else None
        wants_json = any(
            "Respond ONLY with valid JSON" in str(m.content)
            for m in messages
            if getattr(m, "type", "") == "system"
        )

        if isinstance(last_msg, ToolMessage):
            tool_name = last_msg.name
            if not tool_name:
                for prev in reversed(messages[:-1]):
                    if isinstance(prev, AIMessage) and prev.tool_calls:
                        for tc in prev.tool_calls:
                            if tc.get("id") == last_msg.tool_call_id:
                                tool_name = tc.get("name")
                                break
                        if not tool_name:
                            tool_name = prev.tool_calls[0].get("name")
                        break
            tool_name = tool_name or "tool"
            result_text = str(last_msg.content)
            if wants_json:
                payload = {
                    "topic": f"Demo ({tool_name})",
                    "summary": result_text,
                    "sources": [f"local-tool:{tool_name}"],
                    "tools_used": [tool_name],
                }
                content = json.dumps(payload, ensure_ascii=False)
            else:
                content = f"[Demo] Wynik ({tool_name}): {result_text}"
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=content))])

        user_text = ""
        for msg in reversed(messages):
            if isinstance(msg, HumanMessage):
                user_text = str(msg.content).strip()
                break

        lower = user_text.lower()

        if any(
            word in lower
            for word in ("czas", "godzina", "która godzina", "ktora godzina", "data", "dzisiaj", "time", "date", "today")
        ):
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "name": "get_current_datetime",
                                    "args": {},
                                    "id": "demo_call_time",
                                    "type": "tool_call",
                                }
                            ],
                        )
                    )
                ]
            )

        math_match = re.search(r"(?:policz|oblicz|wylicz|calc|calculate)?\s*([-+*/().\d\s]{3,})$", lower)
        if math_match and any(op in math_match.group(1) for op in ("+", "-", "*", "/")):
            expr = math_match.group(1).strip()
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "name": "calculate",
                                    "args": {"expression": expr},
                                    "id": "demo_call_math",
                                    "type": "tool_call",
                                }
                            ],
                        )
                    )
                ]
            )

        if any(greet in lower for greet in ("cześć", "czesc", "hej", "siema", "dzień dobry", "dzien dobry", "witam", "hello", "hi")):
            reply = (
                "Cześć! Działam w trybie demo (bez klucza API). "
                "Pamiętam kontekst rozmowy, potrafię obliczyć wyrażenia (np. `2 + 2 * 10`) "
                "oraz podać aktualną datę i godzinę. Aby podłączyć prawdziwy model, "
                "dodaj `OPENAI_API_KEY` lub `ANTHROPIC_API_KEY` do pliku `.env`."
            )
        else:
            history_turns = sum(1 for m in messages if isinstance(m, HumanMessage))
            reply = (
                f"[Odpowiedź demo #{history_turns}] Napisałeś(-aś): «{user_text}». "
                "Jestem lokalnym modelem testowym; podłącz OpenAI lub Anthropic w `.env`, "
                "aby korzystać z pełnych odpowiedzi, wyszukiwania DuckDuckGo i Wikipedii."
            )

        if wants_json:
            payload = {
                "topic": user_text[:60] or "Demo chat",
                "summary": reply,
                "sources": [],
                "tools_used": [],
            }
            reply = json.dumps(payload, ensure_ascii=False)

        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=reply))])


def resolve_provider_and_model(config: ChatConfig) -> tuple[str, str]:
    provider = config.provider.lower()
    openai_key = os.getenv("OPENAI_API_KEY")
    anthropic_key = os.getenv("ANTHROPIC_API_KEY")

    if provider == "auto":
        if openai_key:
            provider = "openai"
        elif anthropic_key:
            provider = "anthropic"
        else:
            raise MissingAPIKeyError(
                "Nie znaleziono klucza API (OPENAI_API_KEY lub ANTHROPIC_API_KEY).\n"
                "Utwórz plik .env na podstawie .env.example albo uruchom program z flagą --demo."
            )

    if provider == "openai":
        model = config.model or os.getenv("OPENAI_MODEL") or DEFAULT_OPENAI_MODEL
        return provider, model
    if provider == "anthropic":
        model = config.model or os.getenv("ANTHROPIC_MODEL") or DEFAULT_ANTHROPIC_MODEL
        return provider, model
    if provider == "demo":
        return "demo", config.model or "demo-local"

    raise ValueError(f"Unsupported provider: {config.provider}")


def create_llm(config: ChatConfig) -> tuple[BaseChatModel, str, str]:
    provider, model_name = resolve_provider_and_model(config)

    if provider == "demo":
        return DemoChatModel(model_name=model_name), provider, model_name

    if provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key and not config.base_url:
            raise MissingAPIKeyError("OPENAI_API_KEY nie jest ustawiony w .env ani w zmiennych środowiskowych.")
        kwargs: dict[str, Any] = {
            "model": model_name,
            "temperature": config.temperature,
            "api_key": api_key or "not-needed",
        }
        if config.base_url:
            kwargs["base_url"] = config.base_url
        return ChatOpenAI(**kwargs), provider, model_name

    if provider == "anthropic":
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise MissingAPIKeyError("ANTHROPIC_API_KEY nie jest ustawiony w .env ani w zmiennych środowiskowych.")
        return (
            ChatAnthropic(
                model=model_name,
                temperature=config.temperature,
                api_key=api_key,
            ),
            provider,
            model_name,
        )

    raise ValueError(f"Unsupported provider: {provider}")


def _extract_json_block(text: str) -> str:
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fenced:
        return fenced.group(1)
    return text.strip()


class ChatSession:
    def __init__(
        self,
        config: Optional[ChatConfig] = None,
        tools: Optional[list] = None,
        llm: Optional[BaseChatModel] = None,
    ) -> None:
        self.config = config or ChatConfig.from_env()
        self.tools = tools if tools is not None else get_default_tools()
        self.chat_history: list[BaseMessage] = []
        self._parser = PydanticOutputParser(pydantic_object=StructuredResponse)

        if llm is not None:
            self.llm = llm
            self.provider = getattr(llm, "_llm_type", "custom")
            self.model_name = getattr(llm, "model_name", getattr(llm, "model", self.config.model or "custom"))
        else:
            self.llm, self.provider, self.model_name = create_llm(self.config)

        self._executor = self._build_executor()

    def _build_executor(self) -> AgentExecutor:
        if self.config.structured_mode:
            instructions = self._parser.get_format_instructions()
            system_text = (
                f"{self.config.system_prompt}\n\n"
                "Respond ONLY with valid JSON matching this schema and no extra text:\n"
                "{format_instructions}"
            )
            prompt = ChatPromptTemplate.from_messages(
                [
                    ("system", system_text),
                    ("placeholder", "{chat_history}"),
                    ("human", "{query}"),
                    ("placeholder", "{agent_scratchpad}"),
                ]
            ).partial(format_instructions=instructions)
        else:
            prompt = ChatPromptTemplate.from_messages(
                [
                    ("system", self.config.system_prompt),
                    ("placeholder", "{chat_history}"),
                    ("human", "{query}"),
                    ("placeholder", "{agent_scratchpad}"),
                ]
            )

        agent = create_tool_calling_agent(llm=self.llm, prompt=prompt, tools=self.tools)
        return AgentExecutor(
            agent=agent,
            tools=self.tools,
            verbose=self.config.verbose,
            return_intermediate_steps=True,
            handle_parsing_errors=True,
            max_iterations=6,
        )

    def set_structured_mode(self, enabled: bool) -> None:
        self.config.structured_mode = enabled
        self._executor = self._build_executor()

    def set_model(self, model: str, provider: Optional[str] = None) -> None:
        if provider:
            self.config.provider = provider
        self.config.model = model
        self.llm, self.provider, self.model_name = create_llm(self.config)
        self._executor = self._build_executor()

    def clear(self) -> None:
        self.chat_history.clear()

    def send(self, user_message: str) -> ChatReply:
        cleaned = user_message.strip()
        if not cleaned:
            raise ValueError("Message cannot be empty.")

        window = self.chat_history[-self.config.max_history_messages :]
        result = self._executor.invoke({"query": cleaned, "chat_history": window})

        raw_output = result.get("output", "")
        if isinstance(raw_output, list):
            raw_output = "".join(
                block.get("text", "") if isinstance(block, dict) else str(block)
                for block in raw_output
            )
        output_text = str(raw_output).strip()

        tools_used: list[str] = []
        for action, _observation in result.get("intermediate_steps", []):
            tool_name = getattr(action, "tool", None)
            if tool_name and tool_name not in tools_used:
                tools_used.append(tool_name)

        structured_dict: Optional[dict[str, Any]] = None
        if self.config.structured_mode:
            structured_dict = self._parse_structured(output_text, tools_used)
            output_text = json.dumps(structured_dict, ensure_ascii=False, indent=2)

        self.chat_history.append(HumanMessage(content=cleaned))
        self.chat_history.append(AIMessage(content=output_text))

        return ChatReply(
            text=output_text,
            tools_used=tools_used,
            structured=structured_dict,
            provider=self.provider,
            model=self.model_name,
        )

    def _parse_structured(self, text: str, tools_used: list[str]) -> dict[str, Any]:
        candidate = _extract_json_block(text)
        try:
            parsed = self._parser.parse(candidate)
            data = parsed.model_dump()
            if tools_used:
                existing = data.get("tools_used") or []
                for t in tools_used:
                    if t not in existing:
                        existing.append(t)
                data["tools_used"] = existing
            return data
        except Exception:
            return StructuredResponse(
                topic="Chat response",
                summary=text,
                sources=[],
                tools_used=tools_used,
            ).model_dump()

    def get_history_dicts(self) -> list[dict[str, str]]:
        items: list[dict[str, str]] = []
        for msg in self.chat_history:
            role = "user" if isinstance(msg, HumanMessage) else "assistant"
            items.append({"role": role, "content": str(msg.content)})
        return items

    def save_markdown(self, filename: Optional[str] = None) -> Path:
        NOTES_DIR.mkdir(parents=True, exist_ok=True)
        if filename:
            safe_name = Path(filename.strip()).name
            if not safe_name.endswith(".md"):
                safe_name = f"{safe_name}.md"
        else:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            safe_name = f"chat_{stamp}.md"

        target = (NOTES_DIR / safe_name).resolve()
        if target.parent != NOTES_DIR.resolve():
            raise ValueError("Invalid filename.")

        lines = [
            f"# AI Chat Transcript ({self.provider}:{self.model_name})",
            "",
        ]
        for msg in self.chat_history:
            speaker = "User" if isinstance(msg, HumanMessage) else "Assistant"
            lines.append(f"## {speaker}\n\n{msg.content}\n")

        target.write_text("\n".join(lines), encoding="utf-8")
        return target
