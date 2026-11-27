"""轻量 SQLite 状态仓库。

GeoAgent 第一版不引入 ORM：状态表很少、字段主要是结构化 JSON，直接使用
sqlite3 便于在 CLI、FastAPI 和并行 SubAgent 中共享同一份事实记录。每次操作
使用独立连接，SQLite 的 WAL 模式负责读写并发；GIS 计算本身不在数据库事务里。
"""

from __future__ import annotations

import json
import re
import sqlite3
import zlib
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, TypeVar

from app.core.models import (
    ApprovalRequest,
    ApprovalStatus,
    Artifact,
    Checkpoint,
    Conversation,
    ConversationMemory,
    ConversationMemoryEntry,
    Dataset,
    Message,
    Run,
    RunStatus,
    SubTask,
    Task,
    TaskStatus,
    TokenUsage,
    ToolCall,
    ToolExecutionStatus,
    ToolResult,
    ToolStatus,
    TraceEvent,
    User,
    UserMemory,
    UserMemoryFact,
    UserProfile,
    UserSession,
    utc_now,
)
from app.core.tokens import estimate_tokens

T = TypeVar("T")
CHECKPOINT_COMPRESSION_LEVEL = 6

SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    user_id TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS conversation_memories (
    conversation_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS conversation_tool_states (
    conversation_id TEXT PRIMARY KEY,
    discovered_names_json TEXT NOT NULL DEFAULT '[]',
    used_names_json TEXT NOT NULL DEFAULT '[]',
    updated_at TEXT NOT NULL,
    FOREIGN KEY(conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS messages (
    id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    run_id TEXT,
    dataset_ids_json TEXT NOT NULL DEFAULT '[]',
    token_estimate INTEGER,
    created_at TEXT NOT NULL,
    FOREIGN KEY(conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS tasks (
    id TEXT PRIMARY KEY,
    conversation_id TEXT,
    goal TEXT,
    status TEXT,
    result TEXT,
    created_at TEXT,
    payload_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS subtasks (
    id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    FOREIGN KEY(task_id) REFERENCES tasks(id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    conversation_id TEXT,
    task_id TEXT,
    parent_run_id TEXT,
    agent_id TEXT,
    status TEXT,
    started_at TEXT,
    finished_at TEXT,
    error TEXT,
    turn_count INTEGER,
    tool_call_count INTEGER,
    metadata_json TEXT,
    payload_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS tool_calls (
    id TEXT PRIMARY KEY,
    run_id TEXT,
    name TEXT NOT NULL,
    arguments_json TEXT NOT NULL,
    status TEXT,
    result_json TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT
);
CREATE TABLE IF NOT EXISTS delegations (
    id TEXT PRIMARY KEY,
    parent_run_id TEXT NOT NULL,
    call_id TEXT NOT NULL UNIQUE,
    payload_json TEXT NOT NULL,
    FOREIGN KEY(parent_run_id) REFERENCES runs(id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS checkpoints (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    phase TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS datasets (
    id TEXT PRIMARY KEY,
    owner_user_id TEXT,
    created_by_run_id TEXT,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS dataset_lineage (
    id TEXT PRIMARY KEY,
    run_id TEXT,
    operation TEXT NOT NULL,
    input_dataset_ids_json TEXT NOT NULL,
    output_dataset_id TEXT NOT NULL,
    tool_call_id TEXT,
    parameters_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS artifacts (
    id TEXT PRIMARY KEY,
    owner_user_id TEXT,
    run_id TEXT,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY,
    username TEXT NOT NULL UNIQUE,
    email TEXT UNIQUE,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    token_hash TEXT NOT NULL UNIQUE,
    payload_json TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    created_at TEXT NOT NULL,
    last_seen_at TEXT
);
CREATE TABLE IF NOT EXISTS user_profiles (
    user_id TEXT PRIMARY KEY,
    payload_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS user_memories (
    user_id TEXT PRIMARY KEY,
    version INTEGER NOT NULL,
    payload_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS user_memory_events (
    user_id TEXT NOT NULL,
    event_id TEXT NOT NULL,
    conversation_id TEXT NOT NULL,
    result_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY(user_id, event_id),
    FOREIGN KEY(conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS planning_sessions (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    conversation_id TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS approvals (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    source_run_id TEXT NOT NULL,
    status TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS trace_events (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    sequence INTEGER NOT NULL,
    payload_json TEXT NOT NULL,
    UNIQUE(run_id, sequence)
);
CREATE INDEX IF NOT EXISTS idx_messages_conversation ON messages(conversation_id, created_at);
CREATE INDEX IF NOT EXISTS idx_runs_updated ON runs(updated_at);
CREATE INDEX IF NOT EXISTS idx_trace_run ON trace_events(run_id, sequence);
CREATE INDEX IF NOT EXISTS idx_lineage_output ON dataset_lineage(output_dataset_id);
CREATE INDEX IF NOT EXISTS idx_planning_sessions_user ON planning_sessions(user_id, updated_at);
CREATE INDEX IF NOT EXISTS idx_planning_sessions_conversation ON planning_sessions(conversation_id, updated_at);
CREATE INDEX IF NOT EXISTS idx_approvals_user ON approvals(user_id, updated_at);
CREATE INDEX IF NOT EXISTS idx_approvals_run ON approvals(source_run_id, status);
"""


class StateStore:
    """保存 GeoAgent 的可恢复事实和派生索引。"""

    def __init__(self, database_path: str | Path) -> None:
        self.database_path = Path(database_path).expanduser().resolve()

    def initialize(self) -> None:
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.executescript(SCHEMA)
            self._migrate_schema(db)
            self._ensure_message_fts(db)
            db.commit()

    @staticmethod
    def _ensure_message_fts(db: sqlite3.Connection) -> None:
        try:
            db.execute(
                """CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
                    message_id UNINDEXED, conversation_id UNINDEXED, role UNINDEXED, content,
                    tokenize='trigram'
                )"""
            )
            db.execute(
                """INSERT INTO messages_fts(message_id,conversation_id,role,content)
                SELECT m.id,m.conversation_id,m.role,m.content FROM messages m
                WHERE NOT EXISTS (SELECT 1 FROM messages_fts f WHERE f.message_id=m.id)"""
            )
        except sqlite3.OperationalError as exc:
            if "fts5" not in str(exc).casefold() and "trigram" not in str(exc).casefold():
                raise

    @staticmethod
    def _migrate_schema(db: sqlite3.Connection) -> None:
        """兼容已有 SQLite；检查点仅保留每个 Run 的最新完整快照。"""

        conversation_columns = {row[1] for row in db.execute("PRAGMA table_info(conversations)").fetchall()}
        if "user_id" not in conversation_columns:
            db.execute("ALTER TABLE conversations ADD COLUMN user_id TEXT")
        message_columns = {row[1] for row in db.execute("PRAGMA table_info(messages)").fetchall()}
        if "dataset_ids_json" not in message_columns:
            db.execute("ALTER TABLE messages ADD COLUMN dataset_ids_json TEXT NOT NULL DEFAULT '[]'")
        if "token_estimate" not in message_columns:
            db.execute("ALTER TABLE messages ADD COLUMN token_estimate INTEGER")
        StateStore._add_columns(
            db,
            "tasks",
            {
                "conversation_id": "TEXT",
                "goal": "TEXT",
                "status": "TEXT",
                "result": "TEXT",
                "created_at": "TEXT",
            },
        )
        StateStore._add_columns(
            db,
            "runs",
            {
                "conversation_id": "TEXT",
                "task_id": "TEXT",
                "parent_run_id": "TEXT",
                "agent_id": "TEXT",
                "status": "TEXT",
                "started_at": "TEXT",
                "finished_at": "TEXT",
                "error": "TEXT",
                "turn_count": "INTEGER",
                "tool_call_count": "INTEGER",
                "metadata_json": "TEXT",
            },
        )
        StateStore._add_columns(db, "tool_calls", {"status": "TEXT", "updated_at": "TEXT", "attempt": "INTEGER NOT NULL DEFAULT 1"})
        StateStore._add_columns(db, "datasets", {"owner_user_id": "TEXT", "created_by_run_id": "TEXT"})
        StateStore._add_columns(db, "artifacts", {"owner_user_id": "TEXT", "run_id": "TEXT"})
        if db.execute("SELECT 1 FROM sqlite_master WHERE type='index' AND name='idx_checkpoints_run'").fetchone() is None:
            db.execute(
                """DELETE FROM checkpoints WHERE rowid NOT IN (
                    SELECT rowid FROM (
                        SELECT rowid, ROW_NUMBER() OVER (
                            PARTITION BY run_id ORDER BY created_at DESC, rowid DESC
                        ) AS position FROM checkpoints
                    ) WHERE position=1
                )"""
            )
            db.execute("CREATE UNIQUE INDEX idx_checkpoints_run ON checkpoints(run_id)")
        StateStore._backfill_core_columns(db)
        db.execute("CREATE INDEX IF NOT EXISTS idx_conversations_user ON conversations(user_id, updated_at)")
        db.execute("CREATE INDEX IF NOT EXISTS idx_sessions_token ON sessions(token_hash)")
        db.execute("CREATE INDEX IF NOT EXISTS idx_runs_conversation_updated ON runs(conversation_id, updated_at)")
        db.execute("CREATE INDEX IF NOT EXISTS idx_runs_task ON runs(task_id, updated_at)")
        db.execute("CREATE INDEX IF NOT EXISTS idx_tasks_conversation_updated ON tasks(conversation_id, updated_at)")
        db.execute("CREATE INDEX IF NOT EXISTS idx_datasets_owner ON datasets(owner_user_id, created_at)")
        db.execute("CREATE INDEX IF NOT EXISTS idx_artifacts_owner_run ON artifacts(owner_user_id, run_id, created_at)")
        db.execute("CREATE INDEX IF NOT EXISTS idx_tool_calls_run_status ON tool_calls(run_id, status, updated_at)")
        for row in db.execute("SELECT id, payload_json FROM runs").fetchall():
            payload = json.loads(row[1])
            if "replan_count" not in payload:
                continue
            payload.pop("replan_count", None)
            db.execute(
                "UPDATE runs SET payload_json=? WHERE id=?",
                (json.dumps(payload, ensure_ascii=False, separators=(",", ":")), row[0]),
            )

    @staticmethod
    def _add_columns(db: sqlite3.Connection, table: str, columns: dict[str, str]) -> None:
        existing = {row[1] for row in db.execute(f"PRAGMA table_info({table})").fetchall()}
        for name, definition in columns.items():
            if name not in existing:
                db.execute(f"ALTER TABLE {table} ADD COLUMN {name} {definition}")

    @staticmethod
    def _backfill_core_columns(db: sqlite3.Connection) -> None:
        for row in db.execute("SELECT id, payload_json FROM tasks").fetchall():
            payload = json.loads(row[1])
            db.execute(
                """UPDATE tasks SET conversation_id=?, goal=?, status=?, result=?, created_at=?
                WHERE id=? AND (conversation_id IS NULL OR goal IS NULL OR status IS NULL OR created_at IS NULL)""",
                (payload.get("conversation_id"), payload.get("goal"), payload.get("status", "PENDING"), payload.get("result"), payload.get("created_at"), row[0]),
            )
        for row in db.execute("SELECT id, payload_json FROM runs").fetchall():
            payload = json.loads(row[1])
            db.execute(
                """UPDATE runs SET conversation_id=?, task_id=?, parent_run_id=?, agent_id=?, status=?,
                started_at=?, finished_at=?, error=?, turn_count=?, tool_call_count=?, metadata_json=?
                WHERE id=? AND (conversation_id IS NULL OR agent_id IS NULL OR status IS NULL OR metadata_json IS NULL)""",
                (
                    payload.get("conversation_id"),
                    payload.get("task_id"),
                    payload.get("parent_run_id"),
                    payload.get("agent_id", "main"),
                    payload.get("status", "CREATED"),
                    payload.get("started_at"),
                    payload.get("finished_at"),
                    payload.get("error"),
                    payload.get("turn_count", 0),
                    payload.get("tool_call_count", 0),
                    json.dumps(payload.get("metadata") or {}, ensure_ascii=False, separators=(",", ":")),
                    row[0],
                ),
            )
        for row in db.execute("SELECT id, payload_json FROM datasets").fetchall():
            payload = json.loads(row[1])
            db.execute(
                "UPDATE datasets SET owner_user_id=?, created_by_run_id=? WHERE id=? AND (owner_user_id IS NULL AND created_by_run_id IS NULL)",
                (payload.get("owner_user_id"), payload.get("created_by_run_id"), row[0]),
            )
        for row in db.execute("SELECT id, payload_json FROM artifacts").fetchall():
            payload = json.loads(row[1])
            db.execute(
                "UPDATE artifacts SET owner_user_id=?, run_id=? WHERE id=? AND (owner_user_id IS NULL AND run_id IS NULL)",
                (payload.get("owner_user_id"), payload.get("run_id"), row[0]),
            )
        for row in db.execute("SELECT id, result_json FROM tool_calls WHERE status IS NULL").fetchall():
            status = ToolExecutionStatus.COMPLETED.value if row[1] else ToolExecutionStatus.PENDING.value
            db.execute("UPDATE tool_calls SET status=?, updated_at=created_at WHERE id=?", (status, row[0]))

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.database_path, timeout=30, check_same_thread=False)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        db.execute("PRAGMA journal_mode = WAL")
        db.execute("PRAGMA busy_timeout = 30000")
        try:
            yield db
        finally:
            db.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """提供跨实体原子提交边界；业务层不得自行开启第二个连接。"""

        with self._connect() as db:
            try:
                yield db
                db.commit()
            except Exception:
                db.rollback()
                raise

    @staticmethod
    def _json(value: Any) -> str:
        if hasattr(value, "model_dump"):
            value = value.model_dump(mode="json")
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)

    @staticmethod
    def _model(model_type: type[T], value: str) -> T:
        model = model_type.model_validate_json(value)  # type: ignore[attr-defined]
        if isinstance(model, Run) and isinstance(result := model.metadata.get("subagent_result"), dict):
            # 只兼容已知旧子结果快照；不清洗其他元数据或放宽严格模型。
            result.pop("memory_delta", None)
        return model

    def save_user(self, user: User) -> None:
        with self._connect() as db:
            db.execute(
                """INSERT OR REPLACE INTO users(id,username,email,payload_json,created_at,updated_at)
                VALUES(?,?,?,?,?,?)""",
                (user.id, user.username, user.email, user.model_dump_json(), user.created_at.isoformat(), user.updated_at.isoformat()),
            )
            db.commit()

    def count_users(self) -> int:
        with self._connect() as db:
            row = db.execute("SELECT COUNT(*) FROM users").fetchone()
        return int(row[0])

    def get_user(self, user_id: str) -> User | None:
        with self._connect() as db:
            row = db.execute("SELECT payload_json FROM users WHERE id=?", (user_id,)).fetchone()
        return self._model(User, row[0]) if row else None

    def get_user_by_username(self, username: str) -> User | None:
        with self._connect() as db:
            row = db.execute("SELECT payload_json FROM users WHERE username=?", (username.casefold(),)).fetchone()
        return self._model(User, row[0]) if row else None

    def get_user_by_email(self, email: str) -> User | None:
        with self._connect() as db:
            row = db.execute("SELECT payload_json FROM users WHERE email=?", (email.casefold(),)).fetchone()
        return self._model(User, row[0]) if row else None

    def save_session(self, session: UserSession) -> None:
        with self._connect() as db:
            db.execute(
                """INSERT OR REPLACE INTO sessions(id,user_id,token_hash,payload_json,expires_at,created_at,last_seen_at)
                VALUES(?,?,?,?,?,?,?)""",
                (session.id, session.user_id, session.token_hash, session.model_dump_json(), session.expires_at.isoformat(), session.created_at.isoformat(), session.last_seen_at.isoformat() if session.last_seen_at else None),
            )
            db.commit()

    def get_session(self, token_hash: str) -> UserSession | None:
        with self._connect() as db:
            row = db.execute("SELECT payload_json FROM sessions WHERE token_hash=?", (token_hash,)).fetchone()
        return self._model(UserSession, row[0]) if row else None

    def touch_session(self, session_id: str, timestamp) -> None:
        with self._connect() as db:
            row = db.execute("SELECT payload_json FROM sessions WHERE id=?", (session_id,)).fetchone()
            if row:
                session = self._model(UserSession, row[0]).model_copy(update={"last_seen_at": timestamp})
                db.execute("UPDATE sessions SET payload_json=?, last_seen_at=? WHERE id=?", (session.model_dump_json(), timestamp.isoformat(), session_id))
                db.commit()

    def delete_session(self, session_id: str) -> bool:
        with self._connect() as db:
            cursor = db.execute("DELETE FROM sessions WHERE id=?", (session_id,))
            db.commit()
        return cursor.rowcount > 0

    def delete_session_by_token(self, token_hash: str) -> bool:
        with self._connect() as db:
            cursor = db.execute("DELETE FROM sessions WHERE token_hash=?", (token_hash,))
            db.commit()
        return cursor.rowcount > 0

    def save_user_profile(self, profile: UserProfile) -> None:
        with self._connect() as db:
            db.execute(
                """INSERT INTO user_profiles(user_id,payload_json,updated_at) VALUES(?,?,?)
                ON CONFLICT(user_id) DO UPDATE SET payload_json=excluded.payload_json,
                updated_at=excluded.updated_at""",
                (profile.user_id, profile.model_dump_json(), profile.updated_at.isoformat()),
            )
            db.commit()

    def get_user_profile(self, user_id: str) -> UserProfile | None:
        with self._connect() as db:
            row = db.execute("SELECT payload_json FROM user_profiles WHERE user_id=?", (user_id,)).fetchone()
        return self._model(UserProfile, row[0]) if row else None

    def get_user_memory(self, user_id: str) -> UserMemory:
        """清理过期条目；读取不会延长任何一条记忆的有效期。"""
        now = utc_now()
        with self.transaction() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT payload_json FROM user_memories WHERE user_id=?", (user_id,)).fetchone()
            memory = self._model(UserMemory, row[0]) if row else UserMemory(user_id=user_id)
            live = [entry for entry in memory.entries if entry.expires_at > now]
            if len(live) != len(memory.entries):
                memory = memory.model_copy(update={"entries": live, "version": memory.version + 1})
                self._save_user_memory(db, memory)
            return memory

    @staticmethod
    def _save_user_memory(db: sqlite3.Connection, memory: UserMemory) -> None:
        db.execute(
            """INSERT INTO user_memories(user_id,version,payload_json) VALUES(?,?,?)
            ON CONFLICT(user_id) DO UPDATE SET version=excluded.version,payload_json=excluded.payload_json""",
            (memory.user_id, memory.version, memory.model_dump_json()),
        )

    def claim_user_memory_event(self, user_id: str, conversation_id: str, event_id: str) -> tuple[bool, dict]:
        """先持久化调用意图；恢复时复用结果或报告中断，不重复发起模型判断。"""
        with self.transaction() as db:
            db.execute("BEGIN IMMEDIATE")
            owner = db.execute("SELECT user_id FROM conversations WHERE id=?", (conversation_id,)).fetchone()
            if owner is None or owner[0] != user_id:
                raise PermissionError("当前用户无权更新该会话的长期记忆")
            pending = {"status": "pending", "message": "该记忆判断已开始；恢复时不重复调用，尚不能确认保存。"}
            inserted = db.execute(
                """INSERT INTO user_memory_events(user_id,event_id,conversation_id,result_json,created_at)
                VALUES(?,?,?,?,?) ON CONFLICT(user_id,event_id) DO NOTHING""",
                (user_id, event_id, conversation_id, self._json(pending), utc_now().isoformat()),
            ).rowcount
            row = db.execute(
                "SELECT result_json FROM user_memory_events WHERE user_id=? AND event_id=?", (user_id, event_id),
            ).fetchone()
            return bool(inserted), json.loads(row[0])

    def finish_user_memory_event(
        self, user_id: str, event_id: str, result: dict, *, memory: UserMemory | None = None,
    ) -> dict:
        """记忆 CAS 与事件结果在同一事务提交；冲突时保留其他聊天的写入。"""
        with self.transaction() as db:
            db.execute("BEGIN IMMEDIATE")
            event = db.execute(
                "SELECT result_json FROM user_memory_events WHERE user_id=? AND event_id=?", (user_id, event_id),
            ).fetchone()
            if event is None:
                raise KeyError(event_id)
            previous = json.loads(event[0])
            if previous["status"] != "pending":
                return previous
            if memory is not None:
                if memory.user_id != user_id:
                    raise ValueError("长期记忆用户不匹配")
                row = db.execute("SELECT payload_json FROM user_memories WHERE user_id=?", (user_id,)).fetchone()
                current = self._model(UserMemory, row[0]) if row else UserMemory(user_id=user_id)
                if current.version != memory.version:
                    result = {"status": "conflict", "message": "其他聊天已更新记忆，本次修改未覆盖新版本。"}
                elif current.entries != memory.entries:
                    self._save_user_memory(db, memory.model_copy(update={"version": current.version + 1}))
            db.execute(
                "UPDATE user_memory_events SET result_json=? WHERE user_id=? AND event_id=?",
                (self._json(result), user_id, event_id),
            )
            return result

    def snapshot_user_memory(
        self, conversation_id: str, user_id: str, entries: list[UserMemoryFact],
    ) -> list[UserMemoryFact]:
        """首个请求冻结快照，包括空快照；会话摘要更新不能重新加载用户记忆。"""
        with self.transaction() as db:
            db.execute("BEGIN IMMEDIATE")
            owner = db.execute("SELECT user_id FROM conversations WHERE id=?", (conversation_id,)).fetchone()
            if owner is None or owner[0] != user_id:
                raise PermissionError("当前用户无权访问该会话")
            row = db.execute(
                "SELECT payload_json FROM conversation_memories WHERE conversation_id=? AND user_id=?",
                (conversation_id, user_id),
            ).fetchone()
            current = self._model(ConversationMemory, row[0]) if row else ConversationMemory(conversation_id=conversation_id, user_id=user_id)
            if current.user_memory_snapshot is not None:
                return current.user_memory_snapshot
            updated = current.model_copy(update={"user_memory_snapshot": entries})
            db.execute(
                """INSERT INTO conversation_memories(conversation_id,user_id,payload_json,updated_at) VALUES(?,?,?,?)
                ON CONFLICT(conversation_id) DO UPDATE SET payload_json=excluded.payload_json""",
                (conversation_id, user_id, updated.model_dump_json(), updated.updated_at.isoformat()),
            )
            return entries

    def upsert_conversation(self, conversation_id: str, title: str, timestamp: str, user_id: str | None = None) -> None:
        with self._connect() as db:
            db.execute(
                """INSERT INTO conversations(id,title,user_id,created_at,updated_at) VALUES(?,?,?,?,?)
                ON CONFLICT(id) DO UPDATE SET title=excluded.title,
                user_id=COALESCE(conversations.user_id, excluded.user_id), updated_at=excluded.updated_at""",
                (conversation_id, title, user_id, timestamp, timestamp),
            )
            db.commit()

    def create_conversation(self, title: str = "新对话", *, user_id: str | None = None) -> Conversation:
        conversation = Conversation(title=title, user_id=user_id)
        self.upsert_conversation(conversation.id, conversation.title, conversation.created_at.isoformat(), user_id)
        return conversation

    def list_conversations(self, limit: int = 50, *, user_id: str | None = None) -> list[Conversation]:
        query = "SELECT * FROM conversations"
        args: tuple[Any, ...] = ()
        if user_id is not None:
            query += " WHERE user_id=?"
            args = (user_id,)
        query += " ORDER BY updated_at DESC LIMIT ?"
        args += (max(1, limit),)
        with self._connect() as db:
            rows = db.execute(query, args).fetchall()
        return [Conversation.model_validate(dict(row)) for row in rows]

    def get_conversation(self, conversation_id: str) -> Conversation | None:
        with self._connect() as db:
            row = db.execute("SELECT * FROM conversations WHERE id=?", (conversation_id,)).fetchone()
        return Conversation.model_validate(dict(row)) if row else None

    def get_conversation_for_user(self, conversation_id: str, user_id: str) -> Conversation | None:
        with self._connect() as db:
            row = db.execute("SELECT * FROM conversations WHERE id=? AND user_id=?", (conversation_id, user_id)).fetchone()
        return Conversation.model_validate(dict(row)) if row else None

    def remember_conversation_tools(
        self,
        conversation_id: str,
        *,
        discovered_names: list[str] | tuple[str, ...] = (),
        used_names: list[str] | tuple[str, ...] = (),
    ) -> None:
        """按最近出现顺序保存会话工具目录；完整 Schema 始终由当前 Provider 重新物化。"""

        discovered = [name for name in discovered_names if isinstance(name, str) and name]
        used = [name for name in used_names if isinstance(name, str) and name]
        if not discovered and not used:
            return
        timestamp = utc_now().isoformat()
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT 1 FROM conversations WHERE id=?", (conversation_id,)).fetchone() is None:
                db.rollback()
                return
            row = db.execute(
                "SELECT discovered_names_json,used_names_json FROM conversation_tool_states WHERE conversation_id=?",
                (conversation_id,),
            ).fetchone()
            current_discovered = json.loads(row[0]) if row else []
            current_used = json.loads(row[1]) if row else []
            _append_recent_names(current_discovered, discovered)
            _append_recent_names(current_used, used)
            db.execute(
                """INSERT INTO conversation_tool_states
                (conversation_id,discovered_names_json,used_names_json,updated_at) VALUES(?,?,?,?)
                ON CONFLICT(conversation_id) DO UPDATE SET
                discovered_names_json=excluded.discovered_names_json,
                used_names_json=excluded.used_names_json,
                updated_at=excluded.updated_at""",
                (conversation_id, self._json(current_discovered), self._json(current_used), timestamp),
            )
            db.commit()

    def get_conversation_tool_state(
        self,
        conversation_id: str,
        *,
        user_id: str | None = None,
    ) -> tuple[list[str], list[str]]:
        query = (
            "SELECT s.discovered_names_json,s.used_names_json "
            "FROM conversation_tool_states s JOIN conversations c ON c.id=s.conversation_id "
            "WHERE s.conversation_id=?"
        )
        args: tuple[Any, ...] = (conversation_id,)
        if user_id is not None:
            query += " AND c.user_id=?"
            args += (user_id,)
        with self._connect() as db:
            row = db.execute(query, args).fetchone()
        return (json.loads(row[0]), json.loads(row[1])) if row else ([], [])

    def delete_conversation(self, conversation_id: str, *, user_id: str | None = None) -> bool:
        with self._connect() as db:
            query = "SELECT id FROM conversations WHERE id=?"
            args: tuple[str, ...] = (conversation_id,)
            if user_id is not None:
                query += " AND user_id=?"
                args += (user_id,)
            if db.execute(query, args).fetchone() is None:
                return False

            legacy_memory_table = db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='working_memories'"
            ).fetchone() is not None
            run_ids, task_ids = self._conversation_run_and_task_ids(db, conversation_id)
            self._preserve_user_resources(db, run_ids)
            if run_ids:
                placeholders = ",".join("?" for _ in run_ids)
                run_args = tuple(run_ids)
                db.execute(f"DELETE FROM trace_events WHERE run_id IN ({placeholders})", run_args)
                db.execute(f"DELETE FROM checkpoints WHERE run_id IN ({placeholders})", run_args)
                db.execute(f"DELETE FROM tool_calls WHERE run_id IN ({placeholders})", run_args)
                db.execute(f"DELETE FROM dataset_lineage WHERE run_id IN ({placeholders})", run_args)
                db.execute(
                    f"DELETE FROM approvals WHERE source_run_id IN ({placeholders}) "
                    f"OR json_extract(payload_json, '$.continuation_run_id') IN ({placeholders})",
                    (*run_args, *run_args),
                )
                db.execute(f"DELETE FROM runs WHERE id IN ({placeholders})", run_args)
            db.execute("DELETE FROM approvals WHERE json_extract(payload_json, '$.conversation_id')=?", (conversation_id,))
            if _has_message_fts(db):
                db.execute("DELETE FROM messages_fts WHERE conversation_id=?", (conversation_id,))
            db.execute("DELETE FROM messages WHERE conversation_id=?", (conversation_id,))
            db.execute("DELETE FROM conversation_memories WHERE conversation_id=?", (conversation_id,))
            db.execute("DELETE FROM conversation_tool_states WHERE conversation_id=?", (conversation_id,))
            db.execute("DELETE FROM planning_sessions WHERE conversation_id=?", (conversation_id,))
            if legacy_memory_table:
                db.execute("DELETE FROM working_memories WHERE conversation_id=?", (conversation_id,))
            if task_ids:
                placeholders = ",".join("?" for _ in task_ids)
                task_args = tuple(task_ids)
                db.execute(f"DELETE FROM subtasks WHERE task_id IN ({placeholders})", task_args)
                if legacy_memory_table:
                    db.execute(f"DELETE FROM working_memories WHERE task_id IN ({placeholders})", task_args)
                db.execute(f"DELETE FROM tasks WHERE id IN ({placeholders})", task_args)
            cursor = db.execute("DELETE FROM conversations WHERE id=?", (conversation_id,))
            db.commit()
        return cursor.rowcount > 0

    def _conversation_run_and_task_ids(self, db: sqlite3.Connection, conversation_id: str) -> tuple[list[str], list[str]]:
        run_ids = {
            row[0]
            for row in db.execute(
                "SELECT id FROM runs WHERE conversation_id=?",
                (conversation_id,),
            ).fetchall()
        }
        while run_ids:
            placeholders = ",".join("?" for _ in run_ids)
            child_ids = {
                row[0]
                for row in db.execute(
                    f"SELECT id FROM runs WHERE parent_run_id IN ({placeholders})",
                    tuple(run_ids),
                ).fetchall()
            }
            if child_ids.issubset(run_ids):
                break
            run_ids.update(child_ids)
        task_ids = {
            row[0]
            for row in db.execute(
                "SELECT id FROM tasks WHERE conversation_id=?",
                (conversation_id,),
            ).fetchall()
        }
        if run_ids:
            placeholders = ",".join("?" for _ in run_ids)
            task_ids.update(
                row[0]
                for row in db.execute(
                    f"SELECT DISTINCT task_id FROM runs "
                    f"WHERE id IN ({placeholders}) AND task_id IS NOT NULL",
                    tuple(run_ids),
                ).fetchall()
            )
        return list(run_ids), list(task_ids)

    def _preserve_user_resources(self, db: sqlite3.Connection, run_ids: list[str]) -> None:
        """删除会话事实前解除其派生资源的 Run 引用，不触碰实体文件。"""

        if not run_ids:
            return
        run_id_set = set(run_ids)
        for row in db.execute("SELECT id,payload_json FROM datasets").fetchall():
            dataset = self._model(Dataset, row[1])
            if dataset.created_by_run_id in run_id_set:
                preserved = dataset.model_copy(update={"created_by_run_id": None})
                db.execute("UPDATE datasets SET created_by_run_id=NULL, payload_json=? WHERE id=?", (preserved.model_dump_json(), row[0]))
        for row in db.execute("SELECT id,payload_json FROM artifacts").fetchall():
            artifact = self._model(Artifact, row[1])
            if artifact.run_id in run_id_set:
                preserved = artifact.model_copy(update={"run_id": None})
                db.execute("UPDATE artifacts SET run_id=NULL, payload_json=? WHERE id=?", (preserved.model_dump_json(), row[0]))

    def save_conversation_memory(self, memory: ConversationMemory) -> None:
        """写结构化记忆时保留并发产生的摘要游标与摘要内容。"""

        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT payload_json FROM conversation_memories WHERE conversation_id=?",
                (memory.conversation_id,),
            ).fetchone()
            if row is not None:
                current = self._model(ConversationMemory, row[0])
                memory = memory.model_copy(
                    update={
                        "summary": current.summary,
                        "summary_version": current.summary_version,
                        "summarized_through_message_id": current.summarized_through_message_id,
                        "summary_updated_at": current.summary_updated_at,
                        "user_memory_snapshot": current.user_memory_snapshot,
                        "key_facts": _merge_conversation_entries(current.key_facts, memory.key_facts),
                        "decisions": _merge_conversation_entries(current.decisions, memory.decisions),
                        "important_references": _merge_conversation_entries(current.important_references, memory.important_references),
                    }
                )
            db.execute(
                """INSERT INTO conversation_memories(conversation_id,user_id,payload_json,updated_at) VALUES(?,?,?,?)
                ON CONFLICT(conversation_id) DO UPDATE SET user_id=excluded.user_id,
                payload_json=excluded.payload_json, updated_at=excluded.updated_at""",
                (memory.conversation_id, memory.user_id, memory.model_dump_json(), memory.updated_at.isoformat()),
            )
            db.commit()

    def commit_conversation_summary(
        self,
        *,
        conversation_id: str,
        user_id: str,
        expected_version: int,
        expected_through_message_id: str | None,
        through_message_id: str,
        summary: str,
        key_facts: list[ConversationMemoryEntry],
        decisions: list[ConversationMemoryEntry],
        important_references: list[ConversationMemoryEntry],
        unresolved_topics: list[ConversationMemoryEntry],
    ) -> bool:
        """CAS 摘要提交；与普通结构化记忆更新串行合并，避免互相覆盖。"""

        now = utc_now()
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT payload_json FROM conversation_memories WHERE conversation_id=? AND user_id=?",
                (conversation_id, user_id),
            ).fetchone()
            if row is None:
                db.rollback()
                return False
            current = self._model(ConversationMemory, row[0])
            if (
                current.summary_version != expected_version
                or current.summarized_through_message_id != expected_through_message_id
            ):
                db.rollback()
                return False
            updated = current.model_copy(
                update={
                    "summary": summary,
                    # 摘要模型返回的是本次合并后的当前视图；允许清除已被替代或已解决的旧条目。
                    "key_facts": key_facts[-20:],
                    "decisions": decisions[-20:],
                    "important_references": important_references[-20:],
                    "unresolved_topics": unresolved_topics[-20:],
                    "summary_version": current.summary_version + 1,
                    "summarized_through_message_id": through_message_id,
                    "summary_updated_at": now,
                    "updated_at": now,
                }
            )
            db.execute(
                "UPDATE conversation_memories SET payload_json=?,updated_at=? WHERE conversation_id=? AND user_id=?",
                (updated.model_dump_json(), now.isoformat(), conversation_id, user_id),
            )
            db.commit()
            return True

    def get_conversation_memory_for_user(self, conversation_id: str, user_id: str) -> ConversationMemory | None:
        with self._connect() as db:
            row = db.execute("SELECT payload_json FROM conversation_memories WHERE conversation_id=? AND user_id=?", (conversation_id, user_id)).fetchone()
        return self._model(ConversationMemory, row[0]) if row else None

    def save_message(self, message: Message) -> None:
        token_estimate = estimate_tokens(message.content)
        with self._connect() as db:
            db.execute(
                """INSERT OR REPLACE INTO messages
                (id,conversation_id,role,content,run_id,dataset_ids_json,token_estimate,created_at) VALUES(?,?,?,?,?,?,?,?)""",
                (
                    message.id,
                    message.conversation_id,
                    message.role,
                    message.content,
                    message.run_id,
                    self._json(list(dict.fromkeys(message.dataset_ids))),
                    token_estimate,
                    message.created_at.isoformat(),
                ),
            )
            if _has_message_fts(db):
                db.execute("DELETE FROM messages_fts WHERE message_id=?", (message.id,))
                db.execute(
                    "INSERT INTO messages_fts(message_id,conversation_id,role,content) VALUES(?,?,?,?)",
                    (message.id, message.conversation_id, message.role, message.content),
                )
            db.execute("UPDATE conversations SET updated_at=? WHERE id=?", (message.created_at.isoformat(), message.conversation_id))
            db.commit()

    def get_message(self, conversation_id: str, message_id: str) -> Message | None:
        """按真实来源读取单条消息，不跨会话查找。"""
        with self._connect() as db:
            row = db.execute("SELECT * FROM messages WHERE conversation_id=? AND id=?", (conversation_id, message_id)).fetchone()
        return self._message_from_row(row) if row is not None else None

    def latest_user_message_id(self, conversation_id: str) -> str | None:
        with self._connect() as db:
            row = db.execute(
                "SELECT id FROM messages WHERE conversation_id=? AND role='user' ORDER BY rowid DESC LIMIT 1",
                (conversation_id,),
            ).fetchone()
        return str(row[0]) if row is not None else None

    def list_messages(self, conversation_id: str, limit: int = 100) -> list[Message]:
        with self._connect() as db:
            rows = db.execute(
                """SELECT * FROM (
                    SELECT rowid AS _rowid, * FROM messages
                    WHERE conversation_id=?
                    ORDER BY created_at DESC, rowid DESC
                    LIMIT ?
                ) ORDER BY created_at ASC, _rowid ASC""",
                (conversation_id, max(1, limit)),
            ).fetchall()
        return [self._message_from_row(row) for row in rows]

    def list_messages_after(self, conversation_id: str, message_id: str | None) -> list[Message]:
        """按 SQLite 顺序分批读取摘要游标之后的消息；游标失效时明确报错。"""

        return [message for page in self.iter_message_pages_after(conversation_id, message_id) for message in page]

    def iter_message_pages_after(
        self, conversation_id: str, message_id: str | None, *, page_size: int = 128
    ) -> Iterator[list[Message]]:
        """渐进读取历史，并为旧消息懒回填本地 Token 估算。"""

        with self._connect() as db:
            cursor_rowid = 0
            if message_id is not None:
                cursor = db.execute(
                    "SELECT rowid FROM messages WHERE id=? AND conversation_id=?",
                    (message_id, conversation_id),
                ).fetchone()
                if cursor is None:
                    raise ValueError("会话摘要游标对应的原始消息不存在")
                cursor_rowid = int(cursor[0])
            while True:
                rows = db.execute(
                    "SELECT rowid AS _rowid,* FROM messages WHERE conversation_id=? AND rowid>? ORDER BY rowid LIMIT ?",
                    (conversation_id, cursor_rowid, max(1, page_size)),
                ).fetchall()
                if not rows:
                    return
                page: list[Message] = []
                for row in rows:
                    token_estimate = row["token_estimate"]
                    if token_estimate is None:
                        token_estimate = estimate_tokens(row["content"])
                        db.execute(
                            "UPDATE messages SET token_estimate=? WHERE id=? AND token_estimate IS NULL",
                            (token_estimate, row["id"]),
                        )
                        payload = dict(row)
                        payload["token_estimate"] = token_estimate
                        page.append(self._message_from_row(payload))
                    else:
                        page.append(self._message_from_row(row))
                db.commit()
                cursor_rowid = int(rows[-1]["_rowid"])
                yield page

    def message_token_estimate_total_after(self, conversation_id: str, message_id: str | None) -> int:
        """返回缓存估算总量；只用于读取预检查，不替代所选模型分词器。"""

        return sum(
            message.token_estimate or 0
            for page in self.iter_message_pages_after(conversation_id, message_id)
            for message in page
        )

    def message_exists(self, conversation_id: str, message_id: str) -> bool:
        with self._connect() as db:
            return db.execute(
                "SELECT 1 FROM messages WHERE conversation_id=? AND id=?", (conversation_id, message_id)
            ).fetchone() is not None

    def search_messages(
        self,
        conversation_id: str,
        query: str,
        *,
        limit: int = 5,
        exclude_message_ids: set[str] | None = None,
    ) -> list[Message]:
        """限定单个会话的全文检索；FTS 不可用或无命中时回退到 LIKE。"""

        text = re.sub(r"\s+", " ", query).strip()
        if not text:
            return []
        excluded = sorted(exclude_message_ids or ())
        exclusion_sql = f" AND m.id NOT IN ({','.join('?' for _ in excluded)})" if excluded else ""
        with self._connect() as db:
            rows = []
            if _has_message_fts(db) and len(text) >= 3:
                terms = _trigram_terms(text)
                match_query = " OR ".join(f'"{term.replace(chr(34), chr(34) * 2)}"' for term in terms)
                if match_query:
                    try:
                        rows = db.execute(
                            f"""SELECT m.rowid AS _rowid,m.* FROM messages_fts f
                            JOIN messages m ON m.id=f.message_id
                            WHERE messages_fts MATCH ? AND f.conversation_id=?{exclusion_sql}
                            ORDER BY bm25(messages_fts),m.rowid DESC LIMIT ?""",
                            (match_query, conversation_id, *excluded, max(1, limit)),
                        ).fetchall()
                    except sqlite3.OperationalError:
                        rows = []
            if not rows:
                rows = db.execute(
                    f"""SELECT rowid AS _rowid,* FROM messages m
                    WHERE conversation_id=? AND content LIKE ?{exclusion_sql}
                    ORDER BY rowid DESC LIMIT ?""",
                    (conversation_id, f"%{text}%", *excluded, max(1, limit)),
                ).fetchall()
        messages = [self._message_from_row(row) for row in rows]
        messages.reverse()
        return messages

    @staticmethod
    def _message_from_row(row: sqlite3.Row) -> Message:
        payload = dict(row)
        payload.pop("_rowid", None)
        raw_dataset_ids = payload.pop("dataset_ids_json", "[]")
        try:
            dataset_ids = json.loads(raw_dataset_ids)
        except (TypeError, json.JSONDecodeError):
            dataset_ids = []
        payload["dataset_ids"] = [item for item in dataset_ids if isinstance(item, str)] if isinstance(dataset_ids, list) else []
        return Message.model_validate(payload)

    def save_task(self, task: Task) -> None:
        with self._connect() as db:
            self._save_task(db, task)
            db.commit()

    @staticmethod
    def _save_task(db: sqlite3.Connection, task: Task) -> None:
        db.execute(
            """INSERT INTO tasks
            (id,conversation_id,goal,status,result,created_at,payload_json,updated_at)
            VALUES(?,?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET
            conversation_id=excluded.conversation_id,goal=excluded.goal,status=excluded.status,
            result=excluded.result,payload_json=excluded.payload_json,updated_at=excluded.updated_at""",
            (task.id, task.conversation_id, task.goal, task.status.value, task.result, task.created_at.isoformat(), task.model_dump_json(), task.updated_at.isoformat()),
        )

    def save_run_and_task(self, run: Run, task: Task | None = None, *, checkpoint: Checkpoint | None = None) -> None:
        """原子保存执行状态；收尾时连同最新恢复快照一起提交。"""

        with self.transaction() as db:
            db.execute("BEGIN IMMEDIATE")
            self._save_run(db, run)
            if task is not None:
                existing = db.execute("SELECT payload_json FROM tasks WHERE id=?", (task.id,)).fetchone()
                latest_run_id = self._model(Task, existing[0]).latest_run_id if existing else task.latest_run_id
                if latest_run_id is not None and latest_run_id != run.id:
                    raise ValueError("该任务已有新的主运行，不能恢复或用旧运行覆盖任务状态")
                self._save_task(db, task)
            if checkpoint is not None:
                if checkpoint.run_id != run.id:
                    raise ValueError("Checkpoint 必须属于当前 Run")
                self._save_checkpoint(db, checkpoint)

    def get_task(self, task_id: str) -> Task | None:
        with self._connect() as db:
            row = db.execute("SELECT payload_json FROM tasks WHERE id=?", (task_id,)).fetchone()
        return self._model(Task, row[0]) if row else None

    def list_runs_for_task(self, task_id: str) -> list[Run]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT payload_json FROM runs WHERE task_id=? ORDER BY updated_at DESC", (task_id,)
            ).fetchall()
        return [self._model(Run, row[0]) for row in rows]

    def run_for_message(self, message: Message) -> Run | None:
        """历史用户消息未直接挂 Run 时，通过已保存的原请求 ID 精确反查。"""
        with self._connect() as db:
            row = db.execute(
                """SELECT payload_json FROM runs WHERE conversation_id=?
                AND (id=? OR json_extract(metadata_json,'$.original_request_message_id')=?)
                ORDER BY CASE WHEN id=? THEN 0 ELSE 1 END, rowid LIMIT 1""",
                (message.conversation_id, message.run_id, message.id, message.run_id),
            ).fetchone()
        return self._model(Run, row[0]) if row else None

    def associate_task(
        self, run_id: str, *, relation: str = "new", task_id: str | None = None,
        source_run_id: str | None = None, user_id: str | None = None,
    ) -> Run:
        """原子确定主 Run 的任务归属；关联不是恢复或执行授权。"""
        from app.run.lifecycle import task_status_for_run
        from app.run.predicates import is_cancellable_run

        if relation not in {"new", "continue", "reference"}:
            raise ValueError("无效的任务关联类型")
        if relation == "new" and (task_id or source_run_id):
            raise ValueError("新任务不接受旧任务标识")
        if relation != "new" and bool(task_id) == bool(source_run_id):
            raise ValueError("关联旧任务必须提供 task_id 或 source_run_id 中的一个")
        with self.transaction() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT payload_json FROM runs WHERE id=?", (run_id,)).fetchone()
            if row is None:
                raise KeyError(run_id)
            current = self._model(Run, row[0])
            if current.parent_run_id:
                raise ValueError("子运行不能改变主任务归属")
            if user_id is not None and db.execute(
                "SELECT 1 FROM conversations WHERE id=? AND user_id=?", (current.conversation_id, user_id)
            ).fetchone() is None:
                raise PermissionError("当前用户无权关联此运行")
            if current.task_id:
                same_target = (task_id == current.task_id if relation == "continue"
                               else task_id == current.metadata.get("related_task_id"))
                same_source = source_run_id and source_run_id == current.metadata.get("task_source_run_id")
                if current.metadata.get("task_relation") == relation and (relation == "new" or same_target or same_source):
                    return current
                raise ValueError("本次运行已确定任务归属，不能中途切换任务")
            if current.status in {RunStatus.COMPLETED, RunStatus.PARTIAL_COMPLETED, RunStatus.CANCELLED}:
                raise ValueError("已结束的运行不能再关联任务")
            source = None
            target = None
            if source_run_id:
                row = db.execute("SELECT payload_json FROM runs WHERE id=?", (source_run_id,)).fetchone()
                source = self._model(Run, row[0]) if row else None
                if source is None or source.id == current.id or source.parent_run_id or source.conversation_id != current.conversation_id:
                    raise ValueError("来源运行不存在或不属于当前会话的历史主运行")
                task_id = source.task_id
                if not task_id:
                    goal = source.metadata.get("original_request")
                    if not goal:
                        snapshot = db.execute("SELECT payload_json FROM checkpoints WHERE run_id=?", (source.id,)).fetchone()
                        saved_request = self._decode_checkpoint(snapshot[0]).state.get("request", {}) if snapshot else {}
                        if saved_request.get("conversation_id") == source.conversation_id:
                            goal = saved_request.get("user_input")
                    if not isinstance(goal, str) or not goal.strip():
                        raise ValueError("来源运行没有可确认的原目标，请明确新任务目标")
                    target = Task(
                        goal=goal, conversation_id=source.conversation_id,
                        status=task_status_for_run(source), status_reason=source.error,
                        source_message_id=source.metadata.get("original_request_message_id"),
                        latest_run_id=source.id,
                        result=(source.metadata.get("result") or {}).get("summary"),
                        progress_run_id=source.id if source.metadata.get("completion_review") else None,
                    )
                    source = source.model_copy(update={"task_id": target.id})
                    self._save_task(db, target)
                    self._save_run(db, source)
            if task_id:
                row = db.execute("SELECT payload_json FROM tasks WHERE id=?", (task_id,)).fetchone()
                target = self._model(Task, row[0]) if row else None
            if relation != "new" and (target is None or target.conversation_id != current.conversation_id):
                raise ValueError("任务不存在或不属于当前会话")
            metadata = {**current.metadata, "task_relation": relation}
            if source is not None:
                metadata["task_source_run_id"] = source.id
            if relation == "continue":
                if target.status in {TaskStatus.SUCCEEDED, TaskStatus.CANCELLED}:
                    raise ValueError("已完成或已取消任务不能隐式重开；请新建任务或只引用旧结果")
                rows = db.execute("SELECT payload_json FROM runs WHERE task_id=?", (target.id,)).fetchall()
                related = [self._model(Run, row[0]) for row in rows]
                if any(item.status is RunStatus.CREATED or is_cancellable_run(item) for item in related):
                    raise ValueError("该任务仍在执行或等待输入，请使用原运行的补充或恢复入口")
                uncertain = db.execute(
                    "SELECT 1 FROM tool_calls t JOIN runs r ON r.id=t.run_id WHERE r.task_id=? AND t.status=? LIMIT 1",
                    (target.id, ToolExecutionStatus.RUNNING.value),
                ).fetchone()
                if uncertain or any(item.error == "SIDE_EFFECT_UNCERTAIN" for item in related):
                    raise ValueError("原任务存在未确认的执行结果，不能通过新运行重复操作")
                metadata["automatic_retries"] = max((item.metadata.get("automatic_retries", 0) for item in related), default=0)
                task = target.model_copy(update={"status": TaskStatus.RUNNING, "status_reason": None,
                                                 "latest_run_id": current.id, "updated_at": utc_now()})
            else:
                if target is not None:
                    metadata["related_task_id"] = target.id
                task = Task(
                    goal=str(current.metadata.get("original_request") or ""),
                    conversation_id=current.conversation_id, status=TaskStatus.RUNNING,
                    source_message_id=current.metadata.get("original_request_message_id"),
                    latest_run_id=current.id,
                )
            updated = current.model_copy(update={"task_id": task.id, "metadata": metadata})
            self._save_task(db, task)
            self._save_run(db, updated)
            return updated

    def list_tasks(self, conversation_id: str | None = None, limit: int = 50) -> list[Task]:
        query = "SELECT payload_json FROM tasks"
        args: tuple[Any, ...] = ()
        if conversation_id:
            query += " WHERE conversation_id=?"
            args = (conversation_id,)
        query += " ORDER BY updated_at DESC LIMIT ?"
        args += (max(1, limit),)
        with self._connect() as db:
            rows = db.execute(query, args).fetchall()
        return [self._model(Task, row[0]) for row in rows]

    def save_subtask(self, task_id: str, subtask: SubTask) -> None:
        with self._connect() as db:
            db.execute(
                "INSERT OR REPLACE INTO subtasks(id,task_id,payload_json) VALUES(?,?,?)",
                (subtask.id, task_id, subtask.model_dump_json()),
            )
            db.commit()

    def get_subtask(self, task_id: str, subtask_id: str) -> SubTask | None:
        with self._connect() as db:
            row = db.execute("SELECT payload_json FROM subtasks WHERE task_id=? AND id=?", (task_id, subtask_id)).fetchone()
        return self._model(SubTask, row[0]) if row else None

    def create_delegation(self, state: dict[str, Any], parent: Run, task: Task,
                          subtasks: list[SubTask], children: list[Run]) -> bool:
        """计划、稳定子身份和父 Task 关联先原子保存，之后才能启动执行。"""

        with self.transaction() as db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT 1 FROM delegations WHERE call_id=?", (state["call_id"],)).fetchone():
                return False
            self._save_task(db, task)
            self._save_run(db, parent)
            for subtask, child in zip(subtasks, children, strict=True):
                db.execute("INSERT INTO subtasks(id,task_id,payload_json) VALUES(?,?,?)",
                           (subtask.id, task.id, subtask.model_dump_json()))
                self._save_run(db, child)
            db.execute("INSERT INTO delegations(id,parent_run_id,call_id,payload_json) VALUES(?,?,?,?)",
                       (state["id"], parent.id, state["call_id"], self._json(state)))
        return True

    def get_delegation(self, call_id: str) -> dict[str, Any] | None:
        with self._connect() as db:
            row = db.execute("SELECT payload_json FROM delegations WHERE call_id=?", (call_id,)).fetchone()
        return self._decode_delegation(row[0]) if row else None

    def list_delegations(self, parent_run_id: str) -> list[dict[str, Any]]:
        with self._connect() as db:
            rows = db.execute("SELECT payload_json FROM delegations WHERE parent_run_id=? ORDER BY rowid", (parent_run_id,)).fetchall()
        return [self._decode_delegation(row[0]) for row in rows]

    @staticmethod
    def _decode_delegation(value: str) -> dict[str, Any]:
        """在旧委派加载边界移除已废弃字段，其他字段仍交给严格模型校验。"""

        state = json.loads(value)
        state.pop("merged", None)
        for result in state["results"].values():
            result.pop("memory_delta", None)
        if state.get("result") is not None:
            for result in state["result"]["subtasks"]:
                result.pop("memory_delta", None)
        return state

    def save_delegation(self, state: dict[str, Any]) -> None:
        """先原子提交结构化委派结果，再向模型发布观察。"""

        with self.transaction() as db:
            db.execute("UPDATE delegations SET payload_json=? WHERE id=?", (self._json(state), state["id"]))

    def list_tool_call_states(self, run_id: str) -> list[tuple[str, str, ToolExecutionStatus, int]]:
        """预算和审核入口只读状态，不反复解码可能很大的工具结果。"""
        with self._connect() as db:
            rows = db.execute("SELECT id,name,status,attempt FROM tool_calls WHERE run_id=?", (run_id,)).fetchall()
        return [(row[0], row[1], ToolExecutionStatus(row[2]), row[3]) for row in rows]

    def list_tool_calls(self, run_id: str) -> list[tuple[ToolCall, ToolExecutionStatus, ToolResult | None]]:
        with self._connect() as db:
            rows = db.execute("SELECT * FROM tool_calls WHERE run_id=? ORDER BY created_at,id", (run_id,)).fetchall()
        return [(ToolCall(id=row["id"], name=row["name"], arguments=json.loads(row["arguments_json"]), run_id=run_id, attempt=row["attempt"]),
                 ToolExecutionStatus(row["status"]), self._model(ToolResult, row["result_json"]) if row["result_json"] else None)
                for row in rows]

    def save_run(self, run: Run) -> None:
        with self._connect() as db:
            self._save_run(db, run)
            db.commit()

    def add_run_token_usage(self, run_id: str, delta: TokenUsage) -> list[Run]:
        """在同一事务累计当前运行和父运行；不重写状态，也不丢失并行子任务计数。"""
        updated = []
        with self.transaction() as db:
            db.execute("BEGIN IMMEDIATE")
            while run_id is not None:
                row = db.execute("SELECT payload_json FROM runs WHERE id=?", (run_id,)).fetchone()
                if row is None:
                    raise KeyError(run_id)
                run = self._model(Run, row[0])
                previous = run.token_usage or TokenUsage()
                usage = TokenUsage(**{key: value + getattr(delta, key) for key, value in previous.model_dump().items()})
                db.execute(
                    "UPDATE runs SET payload_json=json_set(payload_json,'$.token_usage',json(?)),updated_at=? WHERE id=?",
                    (usage.model_dump_json(), utc_now().isoformat(), run.id),
                )
                updated.append(run.model_copy(update={"token_usage": usage}))
                run_id = run.parent_run_id
        return updated

    @staticmethod
    def _save_run(db: sqlite3.Connection, run: Run) -> None:
        previous = db.execute("SELECT metadata_json FROM runs WHERE id=?", (run.id,)).fetchone()
        if previous is not None:
            retries = json.loads(previous[0] or "{}").get("automatic_retries", 0)
            if retries > run.metadata.get("automatic_retries", 0):
                run = run.model_copy(update={"metadata": {**run.metadata, "automatic_retries": retries}})
        db.execute(
            """INSERT INTO runs
            (id,conversation_id,task_id,parent_run_id,agent_id,status,started_at,finished_at,error,
             turn_count,tool_call_count,metadata_json,payload_json,updated_at)
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET
            conversation_id=excluded.conversation_id,task_id=excluded.task_id,parent_run_id=excluded.parent_run_id,
            agent_id=excluded.agent_id,status=excluded.status,started_at=excluded.started_at,
            finished_at=excluded.finished_at,error=excluded.error,turn_count=excluded.turn_count,
            tool_call_count=excluded.tool_call_count,metadata_json=excluded.metadata_json,
            payload_json=CASE WHEN json_type(runs.payload_json,'$.token_usage')='object'
                THEN json_set(excluded.payload_json,'$.token_usage',json_extract(runs.payload_json,'$.token_usage'))
                ELSE excluded.payload_json END,updated_at=excluded.updated_at""",
            (
                run.id,
                run.conversation_id,
                run.task_id,
                run.parent_run_id,
                run.agent_id,
                run.status.value,
                run.started_at.isoformat() if run.started_at else None,
                run.finished_at.isoformat() if run.finished_at else None,
                run.error,
                run.turn_count,
                run.tool_call_count,
                StateStore._json(run.metadata),
                run.model_dump_json(),
                utc_now().isoformat(),
            ),
        )

    def get_run(self, run_id: str) -> Run | None:
        with self._connect() as db:
            row = db.execute("SELECT payload_json FROM runs WHERE id=?", (run_id,)).fetchone()
        return self._model(Run, row[0]) if row else None

    def list_child_runs(self, parent_run_id: str) -> list[Run]:
        with self._connect() as db:
            rows = db.execute("SELECT payload_json FROM runs WHERE parent_run_id=? ORDER BY updated_at", (parent_run_id,)).fetchall()
        return [self._model(Run, row[0]) for row in rows]

    def run_belongs_to_user(self, run_id: str, user_id: str) -> bool:
        with self._connect() as db:
            row = db.execute(
                """SELECT 1 FROM runs r JOIN conversations c
                ON r.conversation_id=c.id
                WHERE r.id=? AND c.user_id=?""",
                (run_id, user_id),
            ).fetchone()
        return row is not None

    def user_id_for_run(self, run_id: str) -> str | None:
        with self._connect() as db:
            row = db.execute(
                """SELECT c.user_id FROM runs r JOIN conversations c
                ON r.conversation_id=c.id
                WHERE r.id=?""",
                (run_id,),
            ).fetchone()
        return row[0] if row else None

    def list_runs(self, limit: int = 50, *, user_id: str | None = None) -> list[Run]:
        query = "SELECT r.payload_json FROM runs r"
        args: tuple[Any, ...] = ()
        if user_id is not None:
            query += " JOIN conversations c ON r.conversation_id=c.id WHERE c.user_id=?"
            args = (user_id,)
        query += " ORDER BY r.updated_at DESC LIMIT ?"
        args += (max(1, limit),)
        with self._connect() as db:
            rows = db.execute(query, args).fetchall()
        return [self._model(Run, row[0]) for row in rows]

    def list_runs_for_conversation(self, conversation_id: str, limit: int = 10000) -> list[Run]:
        """读取单个 Conversation 的运行记录，供生命周期保护和按需详情使用。"""

        with self._connect() as db:
            rows = db.execute(
                """SELECT payload_json FROM runs
                WHERE conversation_id=?
                ORDER BY updated_at DESC LIMIT ?""",
                (conversation_id, max(1, limit)),
            ).fetchall()
        return [self._model(Run, row[0]) for row in rows]

    def delete_run(self, run_id: str) -> bool:
        return bool(self.delete_runs([run_id]))

    def delete_runs(self, run_ids: list[str]) -> list[str]:
        deleted: list[str] = []
        task_ids: set[str] = set()
        with self._connect() as db:
            legacy_memory_table = db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='working_memories'"
            ).fetchone() is not None
            for run_id in dict.fromkeys(run_ids):
                row = db.execute("SELECT payload_json FROM runs WHERE id=?", (run_id,)).fetchone()
                if row is None:
                    continue
                run = self._model(Run, row[0])
                self._preserve_user_resources(db, [run_id])
                db.execute("DELETE FROM trace_events WHERE run_id=?", (run_id,))
                db.execute("DELETE FROM checkpoints WHERE run_id=?", (run_id,))
                db.execute("DELETE FROM tool_calls WHERE run_id=?", (run_id,))
                db.execute("DELETE FROM dataset_lineage WHERE run_id=?", (run_id,))
                db.execute("DELETE FROM approvals WHERE source_run_id=? OR json_extract(payload_json, '$.continuation_run_id')=?", (run_id, run_id))
                if run.task_id:
                    task_ids.add(run.task_id)
                db.execute("DELETE FROM runs WHERE id=?", (run_id,))
                deleted.append(run_id)
            for task_id in task_ids:
                remaining = db.execute("SELECT 1 FROM runs WHERE task_id=? LIMIT 1", (task_id,)).fetchone()
                if remaining is None:
                    db.execute("DELETE FROM subtasks WHERE task_id=?", (task_id,))
                    if legacy_memory_table:
                        db.execute("DELETE FROM working_memories WHERE task_id=?", (task_id,))
                    db.execute("DELETE FROM tasks WHERE id=?", (task_id,))
            db.commit()
        return deleted

    def save_approval(self, approval: ApprovalRequest) -> None:
        with self._connect() as db:
            self._save_approval(db, approval)
            db.commit()

    @staticmethod
    def _save_approval(db: sqlite3.Connection, approval: ApprovalRequest) -> None:
        db.execute(
            """INSERT OR REPLACE INTO approvals(id,user_id,source_run_id,status,payload_json,created_at,updated_at)
            VALUES(?,?,?,?,?,?,?)""",
            (approval.id, approval.user_id, approval.source_run_id, approval.status.value, approval.model_dump_json(), approval.created_at.isoformat(), utc_now().isoformat()),
        )

    def save_approval_and_run(self, approval: ApprovalRequest, run: Run, task: Task | None = None) -> None:
        """原子保存审批决定及其对应的 Run/Task 状态。"""

        with self.transaction() as db:
            self._save_approval(db, approval)
            self._save_run(db, run)
            if task is not None:
                self._save_task(db, task)

    def get_approval(self, approval_id: str, *, user_id: str | None = None) -> ApprovalRequest | None:
        query = "SELECT payload_json FROM approvals WHERE id=?"
        args: tuple[Any, ...] = (approval_id,)
        if user_id is not None:
            query += " AND user_id=?"
            args += (user_id,)
        with self._connect() as db:
            row = db.execute(query, args).fetchone()
        return self._model(ApprovalRequest, row[0]) if row else None

    def list_approvals(self, user_id: str, *, status: ApprovalStatus | None = None, limit: int = 50) -> list[ApprovalRequest]:
        query = "SELECT payload_json FROM approvals WHERE user_id=?"
        args: list[Any] = [user_id]
        if status is not None:
            query += " AND status=?"
            args.append(status.value)
        query += " ORDER BY created_at DESC LIMIT ?"
        args.append(max(1, limit))
        with self._connect() as db:
            rows = db.execute(query, tuple(args)).fetchall()
        return [self._model(ApprovalRequest, row[0]) for row in rows]

    def update_approval(self, approval: ApprovalRequest) -> None:
        self.save_approval(approval)

    def find_pending_approval(self, *, user_id: str, source_run_id: str, tool_name: str, argument_fingerprint: str) -> ApprovalRequest | None:
        with self._connect() as db:
            rows = db.execute(
                "SELECT payload_json FROM approvals WHERE user_id=? AND source_run_id=? AND status=? ORDER BY created_at DESC",
                (user_id, source_run_id, ApprovalStatus.PENDING.value),
            ).fetchall()
        for row in rows:
            approval = self._model(ApprovalRequest, row[0])
            if approval.tool_name == tool_name and approval.argument_fingerprint == argument_fingerprint:
                return approval
        return None

    def consume_approval(
        self,
        *,
        approval_id: str,
        user_id: str,
        run_id: str | None = None,
        continuation_run_id: str | None = None,
        tool_name: str,
        argument_fingerprint: str,
    ) -> ApprovalRequest | None:
        now = utc_now()
        expected_run_id = run_id or continuation_run_id
        with self._connect() as db:
            row = db.execute("SELECT payload_json FROM approvals WHERE id=? AND user_id=?", (approval_id, user_id)).fetchone()
            if row is None:
                return None
            approval = self._model(ApprovalRequest, row[0])
            if approval.status is not ApprovalStatus.APPROVED or expected_run_id is None or approval.source_run_id != expected_run_id and approval.continuation_run_id != expected_run_id or approval.tool_name != tool_name or approval.argument_fingerprint != argument_fingerprint:
                return None
            consumed = approval.model_copy(update={"status": ApprovalStatus.CONSUMED, "consumed_at": now})
            db.execute("UPDATE approvals SET status=?,payload_json=?,updated_at=? WHERE id=? AND status=?", (consumed.status.value, consumed.model_dump_json(), now.isoformat(), approval_id, ApprovalStatus.APPROVED.value))
            if db.total_changes != 1:
                return None
            db.commit()
        return consumed

    def save_tool_call(self, call: ToolCall, result: ToolResult | None = None) -> None:
        status = (_tool_execution_status(result) if result is not None else ToolExecutionStatus.PENDING).value
        timestamp = utc_now().isoformat()
        with self._connect() as db:
            db.execute(
                """INSERT INTO tool_calls
                (id,run_id,name,arguments_json,status,result_json,created_at,updated_at)
                VALUES(?,?,?,?,?,?,?,?)
                ON CONFLICT(id) DO UPDATE SET
                run_id=excluded.run_id,
                name=excluded.name,
                arguments_json=excluded.arguments_json,
                status=excluded.status,
                result_json=COALESCE(excluded.result_json, tool_calls.result_json),
                updated_at=excluded.updated_at""",
                (call.id, call.run_id, call.name, self._json(call.arguments), status, result.model_dump_json() if result else None, timestamp, timestamp),
            )
            db.commit()

    def get_tool_call(self, call_id: str) -> tuple[ToolExecutionStatus, ToolResult | None] | None:
        with self._connect() as db:
            row = db.execute("SELECT status,result_json FROM tool_calls WHERE id=?", (call_id,)).fetchone()
        if row is None:
            return None
        result = self._model(ToolResult, row[1]) if row[1] else None
        return ToolExecutionStatus(row[0]), result

    def get_tool_call_record(self, call_id: str) -> tuple[ToolCall, ToolResult | None] | None:
        with self._connect() as db:
            row = db.execute(
                "SELECT id,run_id,name,arguments_json,result_json,attempt FROM tool_calls WHERE id=?",
                (call_id,),
            ).fetchone()
        if row is None:
            return None
        call = ToolCall(id=row[0], run_id=row[1], name=row[2], arguments=json.loads(row[3]), attempt=row[5])
        return call, self._model(ToolResult, row[4]) if row[4] else None

    def list_tool_result_ids(self, run_id: str) -> set[str]:
        """仅列出当前 Run 已落库结果的 ID，供模型视图生成精确回读引用。"""
        with self._connect() as db:
            rows = db.execute(
                "SELECT id FROM tool_calls WHERE run_id=? AND result_json IS NOT NULL",
                (run_id,),
            ).fetchall()
        return {row[0] for row in rows}

    def list_tool_results_for_conversation(
        self,
        conversation_id: str,
        *,
        limit: int,
        user_id: str | None = None,
        exclude_run_id: str | None = None,
        task_id: str | None = None,
        run_id: str | None = None,
    ) -> list[tuple[ToolCall, ToolResult]]:
        query = (
            "SELECT tc.id,tc.run_id,tc.name,tc.arguments_json,tc.result_json,tc.attempt "
            "FROM tool_calls tc JOIN runs r ON r.id=tc.run_id "
            "JOIN conversations c ON c.id=r.conversation_id "
            "WHERE r.conversation_id=? AND tc.result_json IS NOT NULL"
        )
        args: tuple[Any, ...] = (conversation_id,)
        if user_id is not None:
            query += " AND c.user_id=?"
            args += (user_id,)
        if exclude_run_id is not None:
            query += " AND tc.run_id<>?"
            args += (exclude_run_id,)
        if run_id is not None:
            query += " AND tc.run_id=?"
            args += (run_id,)
        if task_id is not None:
            query += " AND r.task_id=?"
            args += (task_id,)
        query += " ORDER BY COALESCE(tc.updated_at,tc.created_at) DESC LIMIT ?"
        args += (max(1, limit),)
        with self._connect() as db:
            rows = db.execute(query, args).fetchall()
        records = []
        for row in rows:
            call = ToolCall(id=row[0], run_id=row[1], name=row[2], arguments=json.loads(row[3]), attempt=row[5])
            records.append((call, self._model(ToolResult, row[4])))
        return records

    def mark_tool_call_running(self, call: ToolCall) -> bool:
        timestamp = utc_now().isoformat()
        with self._connect() as db:
            row = db.execute("SELECT status FROM tool_calls WHERE id=?", (call.id,)).fetchone()
            if row is None:
                db.execute(
                    """INSERT INTO tool_calls(id,run_id,name,arguments_json,status,created_at,updated_at)
                    VALUES(?,?,?,?,?,?,?)""",
                    (call.id, call.run_id, call.name, self._json(call.arguments), ToolExecutionStatus.RUNNING.value, timestamp, timestamp),
                )
                db.commit()
                return True
            current = ToolExecutionStatus(row[0])
            if current is ToolExecutionStatus.RUNNING:
                return False
            if current is ToolExecutionStatus.COMPLETED:
                return False
            db.execute(
                "UPDATE tool_calls SET status=?, run_id=?, name=?, arguments_json=?, updated_at=? WHERE id=?",
                (ToolExecutionStatus.RUNNING.value, call.run_id, call.name, self._json(call.arguments), timestamp, call.id),
            )
            db.commit()
            return True

    def save_tool_call_result(self, call_id: str, result: ToolResult) -> None:
        status = _tool_execution_status(result)
        with self._connect() as db:
            db.execute("UPDATE tool_calls SET status=?, result_json=?, updated_at=? WHERE id=?", (status.value, result.model_dump_json(), utc_now().isoformat(), call_id))
            db.commit()

    def save_checkpoint(self, checkpoint: Checkpoint) -> Checkpoint:
        with self.transaction() as db:
            db.execute("BEGIN IMMEDIATE")
            return self._save_checkpoint(db, checkpoint)

    def _save_checkpoint(self, db: sqlite3.Connection, checkpoint: Checkpoint) -> Checkpoint:
        previous = db.execute(
            "SELECT id,created_at,payload_json FROM checkpoints WHERE run_id=?", (checkpoint.run_id,)
        ).fetchone()
        if previous is not None:
            # 保持原有“最新快照”语义，晚到的旧快照不能使恢复位置倒退。
            if checkpoint.created_at.isoformat() < previous["created_at"]:
                return self._decode_checkpoint(previous["payload_json"])
            checkpoint = checkpoint.model_copy(update={"id": previous["id"]})
        payload = zlib.compress(
            checkpoint.model_dump_json().encode("utf-8"), level=CHECKPOINT_COMPRESSION_LEVEL
        )
        db.execute(
            """INSERT INTO checkpoints(id,run_id,phase,payload_json,created_at) VALUES(?,?,?,?,?)
            ON CONFLICT(run_id) DO UPDATE SET
                phase=excluded.phase, payload_json=excluded.payload_json, created_at=excluded.created_at""",
            (checkpoint.id, checkpoint.run_id, checkpoint.phase, payload, checkpoint.created_at.isoformat()),
        )
        return checkpoint

    def latest_checkpoint(self, run_id: str) -> Checkpoint | None:
        with self._connect() as db:
            row = db.execute(
                "SELECT payload_json FROM checkpoints WHERE run_id=?", (run_id,)
            ).fetchone()
        return self._decode_checkpoint(row[0]) if row else None

    @staticmethod
    def _write_checkpoint(db: sqlite3.Connection, checkpoint: Checkpoint) -> None:
        db.execute(
            "UPDATE checkpoints SET phase=?,payload_json=?,created_at=? WHERE run_id=?",
            (checkpoint.phase, zlib.compress(checkpoint.model_dump_json().encode("utf-8"),
                                            level=CHECKPOINT_COMPRESSION_LEVEL),
             checkpoint.created_at.isoformat(), checkpoint.run_id),
        )

    def update_recovery(self, run_id: str, recovery: dict[str, Any] | None) -> None:
        """只原子更新最新快照的恢复块，不用旧协议快照覆盖其他状态。"""
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT payload_json FROM checkpoints WHERE run_id=?", (run_id,)).fetchone()
            if row is None:
                raise ValueError("自动恢复需要当前 Run 的 Checkpoint")
            checkpoint = self._decode_checkpoint(row[0])
            state = {**checkpoint.state, "recovery": recovery}
            self._write_checkpoint(db, checkpoint.model_copy(update={"state": state, "created_at": utc_now()}))
            db.commit()

    def reserve_recovery_retry(
        self, run_id: str, *, recovery: dict[str, Any], max_retries: int,
        max_run_retries: int, max_tool_calls: int,
    ) -> bool:
        """原子预占尝试次数、根 Run 总额度以及工具实际执行额度。"""
        from app.run.predicates import is_execution_inflight

        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            checkpoint_row = db.execute("SELECT payload_json FROM checkpoints WHERE run_id=?", (run_id,)).fetchone()
            run_row = db.execute("SELECT payload_json FROM runs WHERE id=?", (run_id,)).fetchone()
            if checkpoint_row is None or run_row is None:
                return False
            checkpoint = self._decode_checkpoint(checkpoint_row[0])
            previous = checkpoint.state.get("recovery") or {}
            if previous.get("operation_id") != recovery["operation_id"] or previous.get("scope") != recovery["scope"]:
                return False
            if previous.get("status") != "failed" or previous.get("retries_used", 0) >= max_retries:
                return False
            run = self._model(Run, run_row[0])
            root = run
            while root.parent_run_id:
                row = db.execute("SELECT payload_json FROM runs WHERE id=?", (root.parent_run_id,)).fetchone()
                if row is None:
                    return False
                root = self._model(Run, row[0])
            if not is_execution_inflight(run) or not is_execution_inflight(root):
                return False
            used = root.metadata.get("automatic_retries", 0)
            if used >= max_run_retries:
                return False
            if recovery["scope"] == "tool":
                if run.tool_call_count >= max_tool_calls:
                    return False
                changed = db.execute(
                    "UPDATE tool_calls SET attempt=attempt+1 WHERE id=? AND run_id=? AND status=?",
                    (recovery["operation_id"], run_id, ToolExecutionStatus.FAILED.value),
                )
                if changed.rowcount != 1:
                    return False
                run = run.model_copy(update={"tool_call_count": run.tool_call_count + 1})
            if root.id == run.id:
                run = run.model_copy(update={"metadata": {**run.metadata, "automatic_retries": used + 1}})
            else:
                self._save_run(db, root.model_copy(update={"metadata": {**root.metadata, "automatic_retries": used + 1}}))
            self._save_run(db, run)
            state = {**checkpoint.state, "recovery": recovery}
            self._write_checkpoint(db, checkpoint.model_copy(update={"state": state, "created_at": utc_now()}))
            db.commit()
            return True

    @staticmethod
    def _decode_checkpoint(payload: str | bytes) -> Checkpoint:
        # SQLite 保留实际存储类型：旧快照为 TEXT，新快照为 zlib BLOB。
        if isinstance(payload, bytes):
            payload = zlib.decompress(payload)
        return Checkpoint.model_validate_json(payload)

    def save_dataset(self, dataset: Dataset) -> None:
        with self._connect() as db:
            db.execute(
                "INSERT OR REPLACE INTO datasets(id,owner_user_id,created_by_run_id,payload_json,created_at) VALUES(?,?,?,?,?)",
                (dataset.id, dataset.owner_user_id, dataset.created_by_run_id, dataset.model_dump_json(), dataset.created_at.isoformat()),
            )
            db.commit()

    def get_dataset(self, dataset_id: str) -> Dataset | None:
        with self._connect() as db:
            row = db.execute("SELECT payload_json FROM datasets WHERE id=?", (dataset_id,)).fetchone()
        return self._model(Dataset, row[0]) if row else None

    def get_dataset_for_user(self, dataset_id: str, user_id: str) -> Dataset | None:
        with self._connect() as db:
            row = db.execute("SELECT payload_json FROM datasets WHERE id=? AND (owner_user_id IS NULL OR owner_user_id=?)", (dataset_id, user_id)).fetchone()
        return self._model(Dataset, row[0]) if row else None

    def list_datasets(self, kind: str | None = None) -> list[Dataset]:
        query = "SELECT payload_json FROM datasets"
        args: tuple[Any, ...] = ()
        if kind:
            query += " WHERE json_extract(payload_json, '$.kind')=?"
            args = (kind,)
        query += " ORDER BY created_at DESC"
        with self._connect() as db:
            rows = db.execute(query, args).fetchall()
        return [self._model(Dataset, row[0]) for row in rows]

    def list_datasets_for_user(self, user_id: str, kind: str | None = None) -> list[Dataset]:
        query = "SELECT payload_json FROM datasets WHERE (owner_user_id IS NULL OR owner_user_id=?)"
        args: list[Any] = [user_id]
        if kind:
            query += " AND json_extract(payload_json, '$.kind')=?"
            args.append(kind)
        query += " ORDER BY created_at DESC"
        with self._connect() as db:
            rows = db.execute(query, tuple(args)).fetchall()
        return [self._model(Dataset, row[0]) for row in rows]

    def save_lineage(
        self,
        *,
        lineage_id: str,
        run_id: str | None,
        operation: str,
        input_dataset_ids: list[str],
        output_dataset_id: str,
        tool_call_id: str | None,
        parameters: dict[str, Any],
        created_at: str,
    ) -> None:
        with self._connect() as db:
            db.execute(
                """INSERT OR REPLACE INTO dataset_lineage
                (id,run_id,operation,input_dataset_ids_json,output_dataset_id,tool_call_id,parameters_json,created_at)
                VALUES(?,?,?,?,?,?,?,?)""",
                (lineage_id, run_id, operation, self._json(input_dataset_ids), output_dataset_id, tool_call_id, self._json(parameters), created_at),
            )
            db.commit()

    def list_lineage(self, output_dataset_id: str | None = None) -> list[dict[str, Any]]:
        query = "SELECT * FROM dataset_lineage"
        args: tuple[Any, ...] = ()
        if output_dataset_id:
            query += " WHERE output_dataset_id=?"
            args = (output_dataset_id,)
        query += " ORDER BY created_at"
        with self._connect() as db:
            rows = db.execute(query, args).fetchall()
        return [
            {
                "id": row["id"],
                "run_id": row["run_id"],
                "operation": row["operation"],
                "input_dataset_ids": json.loads(row["input_dataset_ids_json"]),
                "output_dataset_id": row["output_dataset_id"],
                "tool_call_id": row["tool_call_id"],
                "parameters": json.loads(row["parameters_json"]),
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    def save_artifact(self, artifact: Artifact) -> None:
        with self._connect() as db:
            db.execute(
                "INSERT OR REPLACE INTO artifacts(id,owner_user_id,run_id,payload_json,created_at) VALUES(?,?,?,?,?)",
                (artifact.id, artifact.owner_user_id, artifact.run_id, artifact.model_dump_json(), artifact.created_at.isoformat()),
            )
            db.commit()

    def list_artifacts_for_user(self, user_id: str, run_id: str | None = None) -> list[Artifact]:
        query = "SELECT payload_json FROM artifacts WHERE (owner_user_id IS NULL OR owner_user_id=?)"
        args: list[Any] = [user_id]
        if run_id is not None:
            query += " AND run_id=?"
            args.append(run_id)
        query += " ORDER BY created_at DESC"
        with self._connect() as db:
            rows = db.execute(query, tuple(args)).fetchall()
        return [self._model(Artifact, row[0]) for row in rows]

    def get_artifact(self, artifact_id: str) -> Artifact | None:
        with self._connect() as db:
            row = db.execute("SELECT payload_json FROM artifacts WHERE id=?", (artifact_id,)).fetchone()
        return self._model(Artifact, row[0]) if row else None

    def get_artifact_for_user(self, artifact_id: str, user_id: str) -> Artifact | None:
        with self._connect() as db:
            row = db.execute("SELECT payload_json FROM artifacts WHERE id=? AND (owner_user_id IS NULL OR owner_user_id=?)", (artifact_id, user_id)).fetchone()
        return self._model(Artifact, row[0]) if row else None

    def record_event(self, event: TraceEvent) -> TraceEvent:
        with self._connect() as db:
            row = db.execute("SELECT COALESCE(MAX(sequence), -1) FROM trace_events WHERE run_id=?", (event.run_id,)).fetchone()
            sequence = max(event.sequence, int(row[0]) + 1)
            event = event.model_copy(update={"sequence": sequence})
            db.execute(
                "INSERT OR IGNORE INTO trace_events(id,run_id,sequence,payload_json) VALUES(?,?,?,?)",
                (event.id, event.run_id, event.sequence, event.model_dump_json()),
            )
            db.commit()
        return event

    def list_events(self, run_id: str) -> list[TraceEvent]:
        with self._connect() as db:
            rows = db.execute("SELECT payload_json FROM trace_events WHERE run_id=? ORDER BY sequence", (run_id,)).fetchall()
        return [self._model(TraceEvent, row[0]) for row in rows]


def _append_recent_names(current: list[str], incoming: list[str]) -> None:
    for name in incoming:
        if name in current:
            current.remove(name)
        current.append(name)


def _tool_execution_status(result: ToolResult) -> ToolExecutionStatus:
    if result.status is ToolStatus.BLOCKED:
        return ToolExecutionStatus.BLOCKED
    if result.status in {ToolStatus.SUCCESS, ToolStatus.PARTIAL_SUCCESS}:
        return ToolExecutionStatus.COMPLETED
    return ToolExecutionStatus.FAILED

def _has_message_fts(db: sqlite3.Connection) -> bool:
    return db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='messages_fts'").fetchone() is not None


def _trigram_terms(text: str, *, limit: int = 48) -> list[str]:
    terms: list[str] = []
    for word in re.findall(r"[\w]+", text, flags=re.UNICODE):
        if len(word) < 3:
            continue
        for index in range(len(word) - 2):
            term = word[index : index + 3]
            if term not in terms:
                terms.append(term)
            if len(terms) >= limit:
                return terms
    return terms


def _merge_conversation_entries(
    current: list[ConversationMemoryEntry],
    incoming: list[ConversationMemoryEntry],
    *,
    limit: int = 20,
) -> list[ConversationMemoryEntry]:
    result = list(current)
    seen = {
        (item.reference_type, item.reference_id)
        if item.reference_type and item.reference_id
        else (item.content.casefold(), item.source_message_id)
        for item in result
    }
    for item in incoming:
        key = (
            (item.reference_type, item.reference_id)
            if item.reference_type and item.reference_id
            else (item.content.casefold(), item.source_message_id)
        )
        if item.content.strip() and key not in seen:
            result.append(item)
            seen.add(key)
    return result[-limit:]


__all__ = ["StateStore"]
