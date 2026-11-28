"""Short-term conversational session memory and context management."""
from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class ChatTurn:
    role: str  # "user" | "assistant"
    content: str
    activity: list[str] = field(default_factory=list)
    citations: list[str] = field(default_factory=list)


@dataclass
class SessionData:
    session_id: str
    turns: list[ChatTurn] = field(default_factory=list)
    last_discussed_document: str | None = None
    last_discussed_topic: str | None = None


class ConversationManager:
    """Manages short-term conversational context across user interaction sessions."""

    def __init__(self, max_turns: int = 10) -> None:
        self.max_turns = max_turns
        self._sessions: dict[str, SessionData] = {}

    def get_or_create_session(self, session_id: str | None = None) -> SessionData:
        if not session_id or session_id not in self._sessions:
            sid = session_id or str(uuid.uuid4())[:8]
            self._sessions[sid] = SessionData(session_id=sid)
            return self._sessions[sid]
        return self._sessions[session_id]

    def add_user_message(self, session_id: str, content: str) -> None:
        session = self.get_or_create_session(session_id)
        session.turns.append(ChatTurn(role="user", content=content))
        self._truncate_history(session)

    def add_assistant_message(
        self,
        session_id: str,
        content: str,
        activity: list[str] | None = None,
        citations: list[str] | None = None,
    ) -> None:
        session = self.get_or_create_session(session_id)
        session.turns.append(
            ChatTurn(
                role="assistant",
                content=content,
                activity=activity or [],
                citations=citations or [],
            )
        )
        self._truncate_history(session)

    def get_history_for_llm(self, session_id: str) -> list[dict[str, str]]:
        """Return conversational history formatted for Ollama messages."""
        session = self.get_or_create_session(session_id)
        # Exclude the very last user message because orchestrator will append it with instructions
        return [{"role": t.role, "content": t.content} for t in session.turns]

    def clear_session(self, session_id: str) -> None:
        if session_id in self._sessions:
            del self._sessions[session_id]
            logger.info("Cleared conversation session %s", session_id)

    def _truncate_history(self, session: SessionData) -> None:
        if len(session.turns) > self.max_turns * 2:
            session.turns = session.turns[-(self.max_turns * 2):]


# Global session manager singleton
default_conversation_manager = ConversationManager()

