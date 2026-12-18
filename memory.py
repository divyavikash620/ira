"""Persistent SQLite Long-Term Memory and Task Manager for Ira Voice Assistant.

Provides long-term storage for user preferences, personal facts, notes,
and a to-do list manager stored locally in an SQLite database.
"""
import sqlite3
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

logger = logging.getLogger("VoiceAssistantMemory")

# Default database file path in the workspace root
DEFAULT_DB_PATH = Path(__file__).parent / "ira_memory.db"
_current_db_path: Path = DEFAULT_DB_PATH


def get_db_path() -> Path:
    """Returns the currently active SQLite database path."""
    if _current_db_path == DEFAULT_DB_PATH:
        try:
            import config
            cfg_db = getattr(config, "MEMORY_DB_PATH", None)
            if cfg_db:
                return Path(cfg_db)
        except Exception:
            pass
    return _current_db_path


def set_db_path(path: Union[str, Path]) -> None:
    """Sets an injectable database path (primarily used for unit testing)."""
    global _current_db_path
    _current_db_path = Path(path)


def get_connection(db_path: Optional[Union[str, Path]] = None) -> sqlite3.Connection:
    """Creates a connection to the SQLite database and ensures schema initialization."""
    target_path = Path(db_path) if db_path is not None else get_db_path()
    # Ensure parent directory exists if using a custom path
    if target_path.parent:
        target_path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(target_path), timeout=10.0)
    conn.row_factory = sqlite3.Row
    init_db(conn)
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    """Initializes SQLite database tables for memories and tasks if they do not exist."""
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                key TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS tasks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                status TEXT DEFAULT 'pending',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS reminders (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                message TEXT NOT NULL,
                due_at REAL NOT NULL,
                status TEXT DEFAULT 'pending',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS preferences (
                key TEXT PRIMARY KEY,
                category TEXT NOT NULL DEFAULT 'general',
                value TEXT NOT NULL,
                source TEXT DEFAULT 'user_explicit',
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.commit()
    except Exception as e:
        logger.error(f"Failed to initialize memory tables: {e}")
        raise


def save_memory(
    topic: str,
    detail: str,
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Saves a permanent fact, note, or preference to SQLite storage.

    Args:
        topic: The category or subject key (e.g. 'user_name', 'favorite_beverage', 'wifi_password').
        detail: The factual detail or note content to preserve.
        db_path: Optional database path override.

    Returns:
        Dict with status, saved record ID, and descriptive message.
    """
    clean_topic = topic.strip() if topic else ""
    clean_detail = detail.strip() if detail else ""

    if not clean_topic or not clean_detail:
        err_msg = "Both 'topic' and 'detail' must be non-empty strings to save a memory."
        logger.warning(err_msg)
        return {"status": "error", "message": err_msg}

    conn = None
    try:
        conn = get_connection(db_path)
        cursor = conn.cursor()
        now_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        cursor.execute(
            "INSERT INTO memories (key, content, created_at) VALUES (?, ?, ?)",
            (clean_topic, clean_detail, now_ts),
        )
        conn.commit()
        memory_id = cursor.lastrowid
        logger.info(f"Saved memory ID {memory_id} under topic '{clean_topic}'.")

        return {
            "status": "success",
            "id": memory_id,
            "topic": clean_topic,
            "detail": clean_detail,
            "created_at": now_ts,
            "message": f"Saved memory for '{clean_topic}': {clean_detail} (ID: {memory_id}).",
        }
    except Exception as e:
        err_msg = f"Failed to save memory: {type(e).__name__} - {str(e)}"
        logger.error(err_msg)
        return {"status": "error", "message": err_msg}
    finally:
        if conn:
            conn.close()


def recall_memory(
    search_query: str = "",
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Searches saved memories using LIKE matching on topic or content.

    If search_query is empty, returns the most recent memories.

    Args:
        search_query: Search term or keyword.
        db_path: Optional database path override.

    Returns:
        Dict with status, matched memories list, count, and descriptive message.
    """
    clean_query = search_query.strip() if search_query else ""
    conn = None
    try:
        conn = get_connection(db_path)
        cursor = conn.cursor()

        if clean_query:
            pattern = f"%{clean_query}%"
            cursor.execute(
                """
                SELECT id, key, content, created_at FROM memories
                WHERE key LIKE ? OR content LIKE ?
                ORDER BY id DESC LIMIT 10
                """,
                (pattern, pattern),
            )
        else:
            cursor.execute(
                """
                SELECT id, key, content, created_at FROM memories
                ORDER BY id DESC LIMIT 10
                """
            )

        rows = cursor.fetchall()
        memories = [
            {
                "id": r["id"],
                "topic": r["key"],
                "detail": r["content"],
                "created_at": r["created_at"],
            }
            for r in rows
        ]

        logger.info(f"Recalled {len(memories)} memories for query '{clean_query}'.")
        return {
            "status": "success",
            "query": clean_query,
            "count": len(memories),
            "memories": memories,
            "message": f"Found {len(memories)} matching memory records." if memories else "No memories found matching your query.",
        }
    except Exception as e:
        err_msg = f"Failed to recall memories: {type(e).__name__} - {str(e)}"
        logger.error(err_msg)
        return {"status": "error", "message": err_msg}
    finally:
        if conn:
            conn.close()


def manage_todo(
    action: str,
    task_title: str = "",
    task_id: int = 0,
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Manages tasks in the persistent to-do list.

    Supports actions: 'add', 'list', 'complete', and 'delete'.

    Args:
        action: 'add', 'list', 'complete', or 'delete'.
        task_title: Title or description of the task (required for 'add', optional for 'complete'/'delete').
        task_id: Task ID (required for 'complete' and 'delete' unless title matches).
        db_path: Optional database path override.

    Returns:
        Dict with status, action, task data, and descriptive message.
    """
    clean_action = action.strip().lower() if action else ""
    clean_title = task_title.strip() if task_title else ""
    conn = None

    try:
        conn = get_connection(db_path)
        cursor = conn.cursor()
        now_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        if clean_action == "add":
            if not clean_title:
                return {
                    "status": "error",
                    "message": "Task title cannot be empty for 'add' action.",
                }
            cursor.execute(
                "INSERT INTO tasks (title, status, created_at) VALUES (?, 'pending', ?)",
                (clean_title, now_ts),
            )
            conn.commit()
            tid = cursor.lastrowid
            logger.info(f"Added task {tid}: '{clean_title}'.")
            return {
                "status": "success",
                "action": "add",
                "task_id": tid,
                "title": clean_title,
                "task_status": "pending",
                "message": f"Added task '{clean_title}' with ID {tid}.",
            }

        elif clean_action == "list":
            cursor.execute(
                "SELECT id, title, status, created_at FROM tasks ORDER BY id ASC"
            )
            rows = cursor.fetchall()
            tasks = [
                {
                    "id": r["id"],
                    "title": r["title"],
                    "status": r["status"],
                    "created_at": r["created_at"],
                }
                for r in rows
            ]
            logger.info(f"Listed {len(tasks)} tasks.")
            return {
                "status": "success",
                "action": "list",
                "count": len(tasks),
                "tasks": tasks,
                "message": f"Found {len(tasks)} tasks." if tasks else "Your to-do list is empty.",
            }

        elif clean_action == "complete":
            target_id = int(task_id) if task_id else 0
            if target_id <= 0 and clean_title:
                # Find by title
                cursor.execute(
                    "SELECT id FROM tasks WHERE title LIKE ? AND status != 'completed' ORDER BY id ASC LIMIT 1",
                    (f"%{clean_title}%",),
                )
                match = cursor.fetchone()
                if match:
                    target_id = match["id"]

            if target_id <= 0:
                return {
                    "status": "error",
                    "message": "A valid task_id (or matching task_title) is required to complete a task.",
                }

            cursor.execute(
                "UPDATE tasks SET status = 'completed' WHERE id = ?",
                (target_id,),
            )
            conn.commit()
            if cursor.rowcount == 0:
                return {
                    "status": "error",
                    "message": f"Task with ID {target_id} not found.",
                }

            logger.info(f"Marked task {target_id} as completed.")
            return {
                "status": "success",
                "action": "complete",
                "task_id": target_id,
                "message": f"Marked task {target_id} as completed.",
            }

        elif clean_action == "delete":
            target_id = int(task_id) if task_id else 0
            if target_id <= 0 and clean_title:
                cursor.execute(
                    "SELECT id FROM tasks WHERE title LIKE ? ORDER BY id ASC LIMIT 1",
                    (f"%{clean_title}%",),
                )
                match = cursor.fetchone()
                if match:
                    target_id = match["id"]

            if target_id <= 0:
                return {
                    "status": "error",
                    "message": "A valid task_id (or matching task_title) is required to delete a task.",
                }

            cursor.execute("DELETE FROM tasks WHERE id = ?", (target_id,))
            conn.commit()
            if cursor.rowcount == 0:
                return {
                    "status": "error",
                    "message": f"Task with ID {target_id} not found.",
                }

            logger.info(f"Deleted task {target_id}.")
            return {
                "status": "success",
                "action": "delete",
                "task_id": target_id,
                "message": f"Deleted task {target_id}.",
            }

        else:
            err_msg = f"Unsupported action '{clean_action}'. Allowed actions are: 'add', 'list', 'complete', 'delete'."
            logger.warning(err_msg)
            return {"status": "error", "message": err_msg}

    except Exception as e:
        err_msg = f"Failed to manage to-do list: {type(e).__name__} - {str(e)}"
        logger.error(err_msg)
        return {"status": "error", "message": err_msg}
    finally:
        if conn:
            conn.close()


def add_reminder(
    message: str,
    due_at: float,
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Schedules a persistent timer or reminder in SQLite storage."""
    clean_msg = message.strip() if message else ""
    if not clean_msg:
        return {"status": "error", "message": "Reminder message cannot be empty."}

    conn = None
    try:
        conn = get_connection(db_path)
        cursor = conn.cursor()
        now_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cursor.execute(
            "INSERT INTO reminders (message, due_at, status, created_at) VALUES (?, ?, 'pending', ?)",
            (clean_msg, float(due_at), now_ts),
        )
        conn.commit()
        rid = cursor.lastrowid
        due_str = datetime.fromtimestamp(float(due_at)).strftime("%I:%M:%S %p")
        logger.info(f"Scheduled reminder {rid} for {due_str}: '{clean_msg}'")
        return {
            "status": "success",
            "id": rid,
            "message": f"Scheduled '{clean_msg}' for {due_str} (ID: {rid}).",
            "reminder_text": clean_msg,
            "due_at": float(due_at),
            "due_time_str": due_str,
        }
    except Exception as e:
        err_msg = f"Failed to schedule reminder: {type(e).__name__} - {str(e)}"
        logger.error(err_msg)
        return {"status": "error", "message": err_msg}
    finally:
        if conn:
            conn.close()


def list_reminders(
    include_triggered: bool = False,
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Lists pending (or all) scheduled reminders and timers."""
    conn = None
    try:
        conn = get_connection(db_path)
        cursor = conn.cursor()
        if include_triggered:
            cursor.execute("SELECT id, message, due_at, status, created_at FROM reminders ORDER BY due_at ASC")
        else:
            cursor.execute(
                "SELECT id, message, due_at, status, created_at FROM reminders WHERE status = 'pending' ORDER BY due_at ASC"
            )
        rows = cursor.fetchall()
        items = [
            {
                "id": r["id"],
                "message": r["message"],
                "due_at": r["due_at"],
                "due_time_str": datetime.fromtimestamp(float(r["due_at"])).strftime("%I:%M:%S %p"),
                "status": r["status"],
                "created_at": r["created_at"],
            }
            for r in rows
        ]
        return {
            "status": "success",
            "count": len(items),
            "reminders": items,
            "message": f"You have {len(items)} active reminder(s)." if items else "No active reminders or timers.",
        }
    except Exception as e:
        err_msg = f"Failed to list reminders: {type(e).__name__} - {str(e)}"
        logger.error(err_msg)
        return {"status": "error", "message": err_msg, "reminders": []}
    finally:
        if conn:
            conn.close()


def get_due_reminders(
    now_ts: Optional[float] = None,
    db_path: Optional[Union[str, Path]] = None,
) -> List[Dict[str, Any]]:
    """Returns pending reminders whose due_at <= now_ts."""
    target_now = float(now_ts if now_ts is not None else datetime.now().timestamp())
    conn = None
    try:
        conn = get_connection(db_path)
        cursor = conn.cursor()
        cursor.execute(
            "SELECT id, message, due_at FROM reminders WHERE status = 'pending' AND due_at <= ? ORDER BY due_at ASC",
            (target_now,),
        )
        rows = cursor.fetchall()
        return [{"id": r["id"], "message": r["message"], "due_at": r["due_at"]} for r in rows]
    except Exception as e:
        logger.debug(f"get_due_reminders error: {e}")
        return []
    finally:
        if conn:
            conn.close()


def mark_reminder_triggered(
    reminder_id: int,
    db_path: Optional[Union[str, Path]] = None,
) -> bool:
    """Marks a reminder as triggered so it does not fire again."""
    conn = None
    try:
        conn = get_connection(db_path)
        cursor = conn.cursor()
        cursor.execute("UPDATE reminders SET status = 'triggered' WHERE id = ?", (int(reminder_id),))
        conn.commit()
        return cursor.rowcount > 0
    except Exception as e:
        logger.debug(f"mark_reminder_triggered error: {e}")
        return False
    finally:
        if conn:
            conn.close()


def cancel_reminder(
    reminder_id: int = 0,
    query: str = "",
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Cancels a pending reminder by ID or text match (or cancels all if query == 'all')."""
    conn = None
    try:
        conn = get_connection(db_path)
        cursor = conn.cursor()
        clean_query = query.strip().lower() if query else ""

        if clean_query == "all":
            cursor.execute("UPDATE reminders SET status = 'cancelled' WHERE status = 'pending'")
            conn.commit()
            return {"status": "success", "cancelled_count": cursor.rowcount, "message": f"Cancelled {cursor.rowcount} pending reminder(s)."}

        target_id = int(reminder_id) if reminder_id else 0
        if target_id <= 0 and clean_query:
            cursor.execute(
                "SELECT id FROM reminders WHERE status = 'pending' AND LOWER(message) LIKE ? ORDER BY due_at ASC LIMIT 1",
                (f"%{clean_query}%",),
            )
            match = cursor.fetchone()
            if match:
                target_id = match["id"]
        elif target_id <= 0:
            cursor.execute("SELECT id FROM reminders WHERE status = 'pending' ORDER BY due_at ASC LIMIT 1")
            match = cursor.fetchone()
            if match:
                target_id = match["id"]

        if target_id <= 0:
            return {"status": "error", "message": "No matching pending reminder found to cancel."}

        cursor.execute("UPDATE reminders SET status = 'cancelled' WHERE id = ? AND status = 'pending'", (target_id,))
        conn.commit()
        if cursor.rowcount == 0:
            return {"status": "error", "message": f"Pending reminder ID {target_id} not found."}
        return {"status": "success", "id": target_id, "message": f"Cancelled reminder {target_id}."}
    except Exception as e:
        return {"status": "error", "message": f"Failed to cancel reminder: {e}"}
    finally:
        if conn:
            conn.close()


_FORBIDDEN_PREF_TERMS = (
    "password", "passwd", "pwd", "cookie", "cookies", "credential",
    "api_key", "apikey", "access_token", "refresh_token", "client_secret",
    "private_key", "ssn", "credit_card", "bearer ", "auth_token",
    "passcode", "banking_pin", "atm_pin", "pin_code", "secret", "cvv",
)


def _is_sensitive_preference(key: str, value: str) -> Optional[str]:
    """Blocks storing credentials, cookies, tokens, or sensitive secrets in preferences."""
    import re
    combined = f"{key} {value}".lower()
    for term in _FORBIDDEN_PREF_TERMS:
        if term in combined:
            return f"Refusing to store sensitive credential/secret data matching '{term.strip()}'."
    if re.search(r"\b(?:pin|otp|token|secret)\b", combined):
        return "Refusing to store sensitive PIN, OTP, token, or secret in personal preferences."
    try:
        import safety_policy
        redacted = safety_policy.redact_sensitive_text(value)
        if redacted != value:
            return "Refusing to store token or secret value inside personal preferences."
    except Exception:
        pass
    return None


def set_preference(
    key: str,
    value: str,
    category: str = "general",
    source: str = "user_explicit",
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Stores or updates an explicitly approved personal preference cleanly."""
    clean_key = (key or "").strip().lower()
    clean_val = (value or "").strip()
    clean_cat = (category or "general").strip().lower()
    if not clean_key or not clean_val:
        return {"status": "error", "message": "Preference key and value must be non-empty."}

    blocked_reason = _is_sensitive_preference(clean_key, clean_val)
    if blocked_reason:
        logger.warning(f"[PREF BLOCKED] key='{clean_key}': {blocked_reason}")
        return {"status": "denied", "error_code": "PERMISSION_DENIED", "message": blocked_reason}

    conn = None
    try:
        conn = get_connection(db_path)
        cursor = conn.cursor()
        now_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cursor.execute(
            """
            INSERT INTO preferences (key, category, value, source, updated_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET
                category = excluded.category,
                value = excluded.value,
                source = excluded.source,
                updated_at = excluded.updated_at
            """,
            (clean_key, clean_cat, clean_val, source, now_ts),
        )
        conn.commit()
        logger.info(f"[PREF SAVED] {clean_key} ({clean_cat}) = {clean_val}")
        return {
            "status": "success",
            "action": "set",
            "key": clean_key,
            "category": clean_cat,
            "value": clean_val,
            "updated_at": now_ts,
            "message": f"Saved preference '{clean_key}' as '{clean_val}'.",
        }
    except Exception as e:
        return {"status": "error", "message": f"Failed to save preference: {type(e).__name__} - {e}"}
    finally:
        if conn:
            conn.close()


def get_preference(
    key: str,
    default: Optional[str] = None,
    db_path: Optional[Union[str, Path]] = None,
) -> Optional[str]:
    """Retrieves a saved preference value by key, or default if absent."""
    clean_key = (key or "").strip().lower()
    if not clean_key:
        return default
    conn = None
    try:
        conn = get_connection(db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT value FROM preferences WHERE key = ?", (clean_key,))
        row = cursor.fetchone()
        return str(row["value"]) if row else default
    except Exception as e:
        logger.debug(f"get_preference error for '{clean_key}': {e}")
        return default
    finally:
        if conn:
            conn.close()


def list_preferences(
    category: Optional[str] = None,
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Lists stored non-sensitive personal preferences, optionally filtered by category."""
    conn = None
    try:
        conn = get_connection(db_path)
        cursor = conn.cursor()
        if category:
            cursor.execute(
                "SELECT key, category, value, source, updated_at FROM preferences WHERE category = ? ORDER BY key ASC",
                (category.strip().lower(),),
            )
        else:
            cursor.execute(
                "SELECT key, category, value, source, updated_at FROM preferences ORDER BY category ASC, key ASC"
            )
        rows = cursor.fetchall()
        items = [
            {
                "key": r["key"],
                "category": r["category"],
                "value": r["value"],
                "source": r["source"],
                "updated_at": r["updated_at"],
            }
            for r in rows
        ]
        return {
            "status": "success",
            "count": len(items),
            "preferences": items,
            "as_dict": {item["key"]: item["value"] for item in items},
            "message": f"Found {len(items)} saved preference(s)." if items else "No personal preferences saved yet.",
        }
    except Exception as e:
        return {"status": "error", "count": 0, "preferences": [], "as_dict": {}, "message": f"Failed to list preferences: {e}"}
    finally:
        if conn:
            conn.close()


def delete_preference(
    key: str,
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Deletes a saved personal preference cleanly by exact key or partial match."""
    clean_key = (key or "").strip().lower()
    if not clean_key:
        return {"status": "error", "message": "Preference key cannot be empty."}
    conn = None
    try:
        conn = get_connection(db_path)
        cursor = conn.cursor()
        cursor.execute("DELETE FROM preferences WHERE key = ?", (clean_key,))
        if cursor.rowcount == 0:
            # Allow forgetting alias prefixes cleanly (e.g. "coding folder" -> "folder_alias:coding folder")
            cursor.execute(
                "DELETE FROM preferences WHERE LOWER(key) LIKE ?",
                (f"%{clean_key}%",),
            )
        deleted = cursor.rowcount
        conn.commit()
        if deleted > 0:
            return {"status": "success", "deleted": deleted, "key": clean_key, "message": f"Forgot preference matching '{clean_key}'."}
        return {"status": "error", "error_code": "NOT_FOUND", "message": f"No preference matched '{clean_key}'."}
    except Exception as e:
        return {"status": "error", "message": f"Failed to delete preference: {e}"}
    finally:
        if conn:
            conn.close()


def get_profile_summary(db_path: Optional[Union[str, Path]] = None) -> str:
    """Formats a compact, non-sensitive summary of user preferences for agent context."""
    res = list_preferences(db_path=db_path)
    items = res.get("preferences") or []
    if not items:
        return ""
    lines = [f"- {it['key']} ({it['category']}): {it['value']}" for it in items[:25]]
    return "\n".join(lines)
