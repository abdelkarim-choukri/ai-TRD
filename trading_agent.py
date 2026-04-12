#!/usr/bin/env python3
"""
Trading AI Coding Agent v2 — GLM-5 + Mem0 memory + Rich diff preview
======================================================================
New in v2:
  - Mem0 memory layer: agent remembers across sessions (what was done,
    confidence scores, which files were edited, sprint progress)
  - Rich diff preview: shows colored before/after diff and asks y/n
    before ANY file is modified — no more silent overwrites
  - /memory command to inspect what the agent remembers
  - /remember <text> to manually add a memory

Setup:
    pip install mem0ai rich gitpython
    export BIGMODEL_API_KEY="your_key_here"
    cd ~/crypto-trading-ai
    python3 trading_agent_v2.py
"""

import difflib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

# ── Required: requests ────────────────────────────────────────────────────────
try:
    import requests
except ImportError:
    print("pip install requests"); sys.exit(1)

# ── Optional: rich (graceful fallback if not installed) ───────────────────────
try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.text import Text
    from rich.syntax import Syntax
    HAS_RICH = True
    console = Console()
except ImportError:
    HAS_RICH = False
    console = None

# ── Optional: Mem0 (graceful fallback to JSON file) ───────────────────────────
try:
    from mem0 import Memory as Mem0Memory
    HAS_MEM0 = True
except ImportError:
    HAS_MEM0 = False

# ── Config ────────────────────────────────────────────────────────────────────
API_KEY      = os.environ.get("BIGMODEL_API_KEY", "")
BASE_URL     = "https://open.bigmodel.cn/api/paas/v4/chat/completions"
EMBED_URL    = "https://open.bigmodel.cn/api/paas/v4"  # OpenAI-compat base
MODEL        = os.environ.get("TRADING_AGENT_MODEL", "glm-4.7-flash")
MEM_MODEL    = "glm-4.7-flash"   # free model for memory extraction
MAX_ITER     = 30
WORK_DIR     = os.getcwd()
RETRY_DELAYS = [5, 15, 30]
MEMORY_FILE  = Path(WORK_DIR) / ".agent_memory.json"  # fallback when no Mem0
USER_ID      = "trading_agent"   # Mem0 user namespace
DRY_RUN      = os.environ.get("AGENT_DRY_RUN", "").lower() == "true"

# Colors (terminal fallback when rich not available)
R="\033[0m"; BOLD="\033[1m"; CYAN="\033[36m"; GREEN="\033[32m"
YELLOW="\033[33m"; RED="\033[31m"; GRAY="\033[90m"; BLUE="\033[34m"
MAGENTA="\033[35m"; DIM="\033[2m"

# ── Memory layer ──────────────────────────────────────────────────────────────

_mem0_instance = None

def _init_mem0() -> object | None:
    """
    Initialize Mem0 using BigModel as the LLM backend (OpenAI-compatible).
    Falls back gracefully if Mem0 isn't installed or config fails.
    """
    global _mem0_instance
    if _mem0_instance is not None:
        return _mem0_instance
    if not HAS_MEM0:
        return None
    try:
        config = {
            "llm": {
                "provider": "openai",
                "config": {
                    "model": MEM_MODEL,
                    "api_key": API_KEY,
                    "openai_base_url": EMBED_URL,
                }
            },
            "embedder": {
                "provider": "openai",
                "config": {
                    "model": "embedding-2",   # BigModel embedding model
                    "api_key": API_KEY,
                    "openai_base_url": EMBED_URL,
                }
            },
            # Uses local ChromaDB by default — no extra setup needed
            # If you want Redis vector store instead, uncomment:
            # "vector_store": {
            #     "provider": "redis",
            #     "config": {"host": "localhost", "port": 6380, "index_name": "agent_mem"}
            # }
        }
        _mem0_instance = Mem0Memory.from_config(config)
        return _mem0_instance
    except Exception as e:
        print(f"  {YELLOW}Mem0 init failed ({e}), using file-based memory{R}")
        return None


def mem_save(content: str, metadata: dict = None) -> None:
    """Save a memory. Uses Mem0 if available, else JSON file."""
    mem = _init_mem0()
    if mem:
        try:
            meta = metadata or {}
            meta["project"] = "crypto-trading-ai"
            mem.add(content, user_id=USER_ID, metadata=meta)
            return
        except Exception as e:
            print(f"  {YELLOW}Mem0 save failed: {e}{R}")

    # Fallback: JSON file
    memories = _load_json_memory()
    entry = {
        "ts": time.strftime("%Y-%m-%d %H:%M"),
        "text": content,
        "meta": metadata or {}
    }
    memories.append(entry)
    # Keep last 200 entries
    if len(memories) > 200:
        memories = memories[-200:]
    MEMORY_FILE.write_text(json.dumps(memories, indent=2))


def mem_search(query: str, limit: int = 5) -> list[str]:
    """Search memories relevant to a query. Returns list of memory strings."""
    mem = _init_mem0()
    if mem:
        try:
            results = mem.search(query=query, user_id=USER_ID, limit=limit)
            return [r["memory"] for r in results.get("results", [])]
        except Exception as e:
            print(f"  {YELLOW}Mem0 search failed: {e}{R}")

    # Fallback: keyword search over JSON file
    memories = _load_json_memory()
    q = query.lower()
    matches = [m["text"] for m in memories if q in m["text"].lower()]
    return matches[-limit:]  # most recent matches


def mem_get_all(limit: int = 20) -> list[dict]:
    """Get all memories (for /memory command)."""
    mem = _init_mem0()
    if mem:
        try:
            results = mem.get_all(user_id=USER_ID)
            items = results.get("results", [])[-limit:]
            return [{"ts": r.get("created_at", "")[:16], "text": r["memory"]} for r in items]
        except Exception as e:
            pass

    memories = _load_json_memory()
    return [{"ts": m["ts"], "text": m["text"]} for m in memories[-limit:]]


def _load_json_memory() -> list:
    if MEMORY_FILE.exists():
        try:
            return json.loads(MEMORY_FILE.read_text())
        except Exception:
            pass
    return []


def build_memory_context(task: str) -> str:
    """Search memory for context relevant to this task, return injected text."""
    memories = mem_search(task, limit=6)
    if not memories:
        return ""
    lines = "\n".join(f"  - {m}" for m in memories)
    return f"\n== RELEVANT MEMORY FROM PAST SESSIONS ==\n{lines}\n"


def save_task_memory(task: str, outcome: str) -> None:
    """Save what was accomplished in this task to memory."""
    # Save both the task and its outcome as a single memory
    content = f"Task: {task[:120]} | Outcome: {outcome[:200]}"
    mem_save(content, metadata={"type": "task_outcome"})


# ── Rich diff preview ─────────────────────────────────────────────────────────

def _make_unified_diff(old_text: str, new_text: str, filename: str) -> str:
    """Generate unified diff string between old and new content."""
    old_lines = old_text.splitlines(keepends=True)
    new_lines = new_text.splitlines(keepends=True)
    diff = difflib.unified_diff(
        old_lines, new_lines,
        fromfile=f"a/{filename}",
        tofile=f"b/{filename}",
        lineterm=""
    )
    return "\n".join(diff)


def _print_diff_rich(diff_str: str, filename: str) -> None:
    """Print a colored diff using Rich."""
    if not diff_str.strip():
        console.print(f"  [dim]No changes detected[/dim]")
        return

    text = Text()
    for line in diff_str.split("\n"):
        if line.startswith("+++") or line.startswith("---"):
            text.append(line + "\n", style="bold blue")
        elif line.startswith("@@"):
            text.append(line + "\n", style="bold cyan")
        elif line.startswith("+"):
            text.append(line + "\n", style="bold green")
        elif line.startswith("-"):
            text.append(line + "\n", style="bold red")
        else:
            text.append(line + "\n", style="dim")

    console.print(Panel(text, title=f"[bold]Diff: {filename}[/bold]",
                        border_style="yellow", padding=(0, 1)))


def _print_diff_plain(diff_str: str) -> None:
    """Print diff without Rich (plain terminal colors)."""
    for line in diff_str.split("\n"):
        if line.startswith("+") and not line.startswith("+++"):
            print(f"{GREEN}{line}{R}")
        elif line.startswith("-") and not line.startswith("---"):
            print(f"{RED}{line}{R}")
        elif line.startswith("@@"):
            print(f"{CYAN}{line}{R}")
        else:
            print(f"{DIM}{line}{R}")


def show_diff_and_confirm(old_content: str, new_content: str, filepath: str) -> bool:
    """
    Show a colored diff of changes and ask the user to confirm.
    Returns True if user approves (or DRY_RUN=false and auto-approve set).
    Returns False if user rejects — the file will NOT be written.
    """
    diff_str = _make_unified_diff(old_content, new_content, filepath)

    print(f"\n{YELLOW}{'─'*60}{R}")

    if HAS_RICH:
        _print_diff_rich(diff_str, filepath)
    else:
        _print_diff_plain(diff_str)

    print(f"{YELLOW}{'─'*60}{R}")

    if DRY_RUN:
        print(f"{YELLOW}DRY RUN — not applying.{R}\n")
        return False

    # Count lines changed
    added   = sum(1 for l in diff_str.split("\n") if l.startswith("+") and not l.startswith("+++"))
    removed = sum(1 for l in diff_str.split("\n") if l.startswith("-") and not l.startswith("---"))
    print(f"  {GREEN}+{added}{R} lines added  {RED}-{removed}{R} lines removed")

    try:
        answer = input(f"\n  Apply this change to {BOLD}{filepath}{R}? [{GREEN}y{R}/{RED}N{R}] ").strip().lower()
    except (KeyboardInterrupt, EOFError):
        print(f"\n{YELLOW}Cancelled.{R}")
        return False

    return answer in ("y", "yes")


# ── Project knowledge (system prompt) ─────────────────────────────────────────

SYSTEM_BASE = f"""You are an expert coding agent for a crypto trading AI system.
You have deep knowledge of this codebase and make precise, safe edits.

== PROJECT LOCATION ==
Root: {WORK_DIR}
Virtual env: trading_env/bin/activate (Linux/WSL) or trading_env\\Scripts\\Activate.ps1 (Windows)
Always run Python as: python -m src.module.name  (NEVER python src/module/name.py)

== TECH STACK ==
Python 3.11 | LightGBM | TimescaleDB (PostgreSQL port 5432) | Redis port 6380
HTTP: requests + asyncio.to_thread() — NEVER aiohttp (Windows SSL bug in China)
Indicators: ta==0.11.0 — NEVER pandas-ta
Exchange: HTX (Huobi) via direct REST — NEVER ccxt.load_markets()
Async: asyncio — NOT threading

== ARCHITECTURE ==
Data pipeline → 6 Specialist models → Meta-model (Arbiter) → Trade Agent → Risk wrapper
Specialists: Trend(25%) Momentum(20%) Volatility(20%) Volume(15%) Sentiment(10%) OnChain(10%)
Meta-model: v1 weighted average + v2 LightGBM stacker (auto-fallback)
Current phase: Phase 2 complete. Sprint 10 goal: MTF features + adaptive confidence → 0.70

== CURRENT STATE (Sprint 9 complete) ==
- 6 specialists × 4 pairs = 24 trained LightGBM models, 177 features
- Combined confidence: BTC=0.619 ETH=0.495 SOL=0.449 BNB=0.631 (goal: 0.70)
- 637 tests passing | models/ has .pkl + .json per specialist per pair

== TRADING PAIRS ==
BTC/USDT, ETH/USDT, SOL/USDT, BNB/USDT
Primary: 1h | Secondary: 4h | Macro: 1d

== KEY FILES ==
src/data/exchange_client.py  src/data/database.py  src/data/cache.py  src/data/pipeline.py
src/models/features.py       src/models/meta_model.py   src/models/meta_stacker.py
src/models/live_signal.py    src/models/live_forecast.py
src/agent/trade_agent.py     src/agent/paper_trader.py

== CODE STANDARDS (enforce on every edit) ==
1. Module docstring at top | 2. Type hints + docstrings | 3. Log errors, never swallow
4. Config from .env via os.getenv() | 5. Run as: python -m src.module | 6. No aiohttp/threading/pandas-ta

== YOUR BEHAVIOR ==
- ALWAYS read_file before editing — never guess at existing code
- Use patch_file for small targeted changes, write_file only for new files
- After edits, run relevant tests to verify
- Explain your reasoning before making changes
"""


def build_system_prompt(task: str) -> str:
    """Inject relevant memories into system prompt for this task."""
    memory_context = build_memory_context(task)
    return SYSTEM_BASE + memory_context


# ── Tools definition ──────────────────────────────────────────────────────────

TOOLS = [
    {"type": "function", "function": {
        "name": "read_file",
        "description": "Read file contents with line numbers. ALWAYS do this before editing.",
        "parameters": {"type": "object",
            "properties": {"path": {"type": "string", "description": "Path relative to project root"}},
            "required": ["path"]}
    }},
    {"type": "function", "function": {
        "name": "patch_file",
        "description": "Surgical edit: replace exact text in a file. Shows diff and asks user to confirm before applying. Read the file first to get exact text.",
        "parameters": {"type": "object",
            "properties": {
                "path": {"type": "string"},
                "old_text": {"type": "string", "description": "Exact text to find (must be unique in file)"},
                "new_text": {"type": "string", "description": "Replacement text"}
            },
            "required": ["path", "old_text", "new_text"]}
    }},
    {"type": "function", "function": {
        "name": "write_file",
        "description": "Create a new file or fully overwrite an existing one. Shows diff for existing files and asks for confirmation.",
        "parameters": {"type": "object",
            "properties": {
                "path": {"type": "string"},
                "content": {"type": "string", "description": "Full file content"}
            },
            "required": ["path", "content"]}
    }},
    {"type": "function", "function": {
        "name": "list_files",
        "description": "List files in a directory.",
        "parameters": {"type": "object",
            "properties": {
                "directory": {"type": "string"},
                "extension": {"type": "string", "description": "Filter by extension e.g. .py"}
            },
            "required": ["directory"]}
    }},
    {"type": "function", "function": {
        "name": "search_in_files",
        "description": "Search for text across .py files. Use to find where functions/classes are defined.",
        "parameters": {"type": "object",
            "properties": {
                "query": {"type": "string"},
                "directory": {"type": "string", "description": "Where to search (default: src)"}
            },
            "required": ["query"]}
    }},
    {"type": "function", "function": {
        "name": "run_command",
        "description": "Run a shell command (pytest, python -m module, pip install).",
        "parameters": {"type": "object",
            "properties": {
                "command": {"type": "string"},
                "timeout": {"type": "integer", "description": "Seconds (default 120)"}
            },
            "required": ["command"]}
    }},
    {"type": "function", "function": {
        "name": "query_redis",
        "description": "Query the live Redis cache (port 6380) for signals, prices, or OHLCV.",
        "parameters": {"type": "object",
            "properties": {
                "what": {"type": "string", "enum": ["ticker","signals","forecast","all_keys","ohlcv"]},
                "pair": {"type": "string", "description": "e.g. BTC/USDT"}
            },
            "required": ["what"]}
    }},
    {"type": "function", "function": {
        "name": "query_db",
        "description": "Query TimescaleDB for OHLCV row counts, latest candle timestamps, or samples.",
        "parameters": {"type": "object",
            "properties": {
                "query_type": {"type": "string", "enum": ["row_counts","latest_candle","ohlcv_sample","table_list"]},
                "pair": {"type": "string"},
                "timeframe": {"type": "string", "description": "e.g. 1h 4h 1d"}
            },
            "required": ["query_type"]}
    }},
    {"type": "function", "function": {
        "name": "check_models",
        "description": "Check trained model files in models/ — shows CV accuracy, overfit gap, feature count.",
        "parameters": {"type": "object",
            "properties": {"specialist": {"type": "string", "description": "trend/momentum/volatility/volume/sentiment/onchain or 'all'"}},
            "required": ["specialist"]}
    }},
    {"type": "function", "function": {
        "name": "run_forecast",
        "description": "Run a one-shot live forecast for all pairs using current models.",
        "parameters": {"type": "object",
            "properties": {"pair": {"type": "string", "description": "Specific pair or empty for all"}}}
    }},
    {"type": "function", "function": {
        "name": "validate_sprint",
        "description": "Run the test suite for a specific sprint.",
        "parameters": {"type": "object",
            "properties": {
                "sprint": {"type": "integer"},
                "verbose": {"type": "boolean"}
            },
            "required": ["sprint"]}
    }},
    {"type": "function", "function": {
        "name": "save_sprint_report",
        "description": "Generate and save an HTML sprint completion report.",
        "parameters": {"type": "object",
            "properties": {
                "sprint": {"type": "integer"},
                "title": {"type": "string"},
                "summary": {"type": "string"},
                "stats": {"type": "object"},
                "results": {"type": "object"}
            },
            "required": ["sprint", "title", "summary"]}
    }},
    {"type": "function", "function": {
        "name": "remember",
        "description": "Save an important fact or decision to long-term memory so it's available in future sessions.",
        "parameters": {"type": "object",
            "properties": {
                "fact": {"type": "string", "description": "The fact or decision to remember"},
                "category": {"type": "string", "description": "Category: decision/progress/bug/config/architecture"}
            },
            "required": ["fact"]}
    }},
]

# ── Tool implementations ──────────────────────────────────────────────────────

def tool_read_file(path: str) -> str:
    full = Path(WORK_DIR) / path
    if not full.exists():
        return f"ERROR: Not found: {path}"
    try:
        lines = full.read_text(encoding="utf-8").split("\n")
        numbered = "\n".join(f"{i+1:4d} | {l}" for i, l in enumerate(lines))
        return f"=== {path} ({len(lines)} lines) ===\n{numbered}"
    except Exception as e:
        return f"ERROR: {e}"


def tool_patch_file(path: str, old_text: str, new_text: str) -> str:
    full = Path(WORK_DIR) / path
    if not full.exists():
        return f"ERROR: Not found: {path}"

    content = full.read_text(encoding="utf-8")
    count = content.count(old_text)
    if count == 0:
        snippet = old_text.strip().split("\n")[0][:70]
        return f"ERROR: Text not found. First line searched: '{snippet}'\nTip: use read_file to get exact text."
    if count > 1:
        return f"ERROR: Found {count} times — make old_text more specific."

    new_content = content.replace(old_text, new_text, 1)

    # ── Diff preview + confirmation ───────────────────────────────────────────
    approved = show_diff_and_confirm(content, new_content, path)
    if not approved:
        return f"SKIPPED: User rejected change to {path}"

    full.with_suffix(full.suffix + ".bak").write_text(content)
    full.write_text(new_content, encoding="utf-8")

    # Save to memory
    lines_changed = sum(1 for l in _make_unified_diff(content, new_content, path).split("\n")
                       if l.startswith(("+","-")) and not l.startswith(("+++","---")))
    mem_save(f"Patched {path}: replaced text (~{lines_changed} lines changed)",
             metadata={"type": "file_edit", "file": path})

    return f"OK: Patched {path}  (backup: {path}.bak)"


def tool_write_file(path: str, content: str) -> str:
    full = Path(WORK_DIR) / path
    full.parent.mkdir(parents=True, exist_ok=True)

    if full.exists():
        # Show diff for existing files
        old_content = full.read_text(encoding="utf-8", errors="replace")
        approved = show_diff_and_confirm(old_content, content, path)
        if not approved:
            return f"SKIPPED: User rejected overwrite of {path}"
        full.with_suffix(full.suffix + ".bak").write_text(old_content)
    else:
        # New file — show preview, always confirm
        print(f"\n{YELLOW}{'─'*60}{R}")
        if HAS_RICH:
            console.print(f"  [bold green]New file:[/bold green] {path}  ({content.count(chr(10))+1} lines)")
        else:
            print(f"  {GREEN}New file:{R} {path}  ({content.count(chr(10))+1} lines)")
        print(f"{YELLOW}{'─'*60}{R}")
        try:
            answer = input(f"  Create {BOLD}{path}{R}? [{GREEN}y{R}/{RED}N{R}] ").strip().lower()
        except (KeyboardInterrupt, EOFError):
            return "SKIPPED: Cancelled"
        if answer not in ("y", "yes"):
            return f"SKIPPED: User rejected creation of {path}"

    full.write_text(content, encoding="utf-8")
    mem_save(f"Created/wrote file {path} ({content.count(chr(10))+1} lines)",
             metadata={"type": "file_create", "file": path})
    return f"OK: Wrote {content.count(chr(10))+1} lines to {path}"


def tool_list_files(directory: str, extension: str = None) -> str:
    full = Path(WORK_DIR) / directory
    if not full.exists():
        return f"ERROR: Not found: {directory}"
    files = [
        f"  {p.relative_to(WORK_DIR)}  ({p.stat().st_size:,}b)"
        for p in sorted(full.rglob("*"))
        if p.is_file() and (not extension or p.suffix == extension)
    ]
    return f"{directory}:\n" + "\n".join(files) if files else f"No files in {directory}"


def tool_search_in_files(query: str, directory: str = "src") -> str:
    full = Path(WORK_DIR) / directory
    if not full.exists():
        return f"ERROR: Not found: {directory}"
    results = []
    for p in sorted(full.rglob("*.py")):
        try:
            for i, line in enumerate(p.read_text(errors="ignore").split("\n"), 1):
                if query.lower() in line.lower():
                    results.append(f"  {p.relative_to(WORK_DIR)}:{i}  {line.strip()}")
        except Exception:
            pass
    return (f"Matches for '{query}':\n" + "\n".join(results[:60])) if results else f"No matches for '{query}'"


def tool_run_command(command: str, timeout: int = 120) -> str:
    try:
        r = subprocess.run(command, shell=True, capture_output=True, text=True,
                           timeout=timeout, cwd=WORK_DIR)
        out = (r.stdout or "")[-4000:]
        err = (r.stderr or "")[-2000:]
        parts = []
        if out.strip(): parts.append(f"STDOUT:\n{out.strip()}")
        if err.strip(): parts.append(f"STDERR:\n{err.strip()}")
        parts.append(f"Exit: {r.returncode}")
        return "\n".join(parts)
    except subprocess.TimeoutExpired:
        return f"ERROR: Timed out after {timeout}s"
    except Exception as e:
        return f"ERROR: {e}"


def tool_query_redis(what: str, pair: str = None) -> str:
    redis_cmd = "redis-cli -p 6380"
    pair_key = (pair or "BTC/USDT").replace("/", "_").lower()
    scripts = {
        "all_keys":  f'{redis_cmd} KEYS "*"',
        "ticker":    f'{redis_cmd} GET "ticker:{pair_key}"',
        "signals":   f'{redis_cmd} KEYS "signal:*" && {redis_cmd} GET "signal:{pair_key}"',
        "forecast":  f'{redis_cmd} KEYS "forecast:*" && {redis_cmd} GET "forecast:{pair_key}"',
        "ohlcv":     f'{redis_cmd} GET "ohlcv:{pair_key}:1h"',
    }
    result = tool_run_command(scripts.get(what, scripts["all_keys"]), timeout=10)
    if "ERROR" in result or "not found" in result.lower():
        py_script = f"""
import sys; sys.path.insert(0, '{WORK_DIR}')
try:
    import redis
    r = redis.Redis(host='localhost', port=6380, db=0, decode_responses=True)
    if '{what}' == 'all_keys':
        keys = sorted(r.keys('*'))
        print(f'{{len(keys)}} keys:')
        for k in keys[:30]: print(f'  {{k}}')
    else:
        keys = r.keys('{what}:*') or ['{what}:{pair_key}']
        for k in keys[:3]:
            v = r.get(k)
            print(f'{{k}}: {{str(v)[:300] if v else "None"}}')
except Exception as e: print(f'Redis error: {{e}}')
"""
        result = tool_run_command(f'python3 -c """{py_script}"""', timeout=10)
    return result


def tool_query_db(query_type: str, pair: str = None, timeframe: str = "1h") -> str:
    pair_filter = f"AND symbol = '{pair}'" if pair else ""
    queries = {
        "row_counts": """
import sys; sys.path.insert(0, '{wd}')
from dotenv import load_dotenv; load_dotenv()
import psycopg2, os
conn = psycopg2.connect(host='localhost', port=5432, dbname='crypto_trading',
    user='postgres', password=os.getenv('DB_PASSWORD','postgres'))
cur = conn.cursor()
cur.execute("SELECT symbol, timeframe, COUNT(*) FROM ohlcv GROUP BY symbol, timeframe ORDER BY symbol, timeframe")
print("OHLCV row counts:")
for r in cur.fetchall(): print(f"  {{r[0]}} {{r[1]}}: {{r[2]:,}} rows")
conn.close()
""",
        "latest_candle": """
import sys; sys.path.insert(0, '{wd}')
from dotenv import load_dotenv; load_dotenv()
import psycopg2, os
conn = psycopg2.connect(host='localhost', port=5432, dbname='crypto_trading',
    user='postgres', password=os.getenv('DB_PASSWORD','postgres'))
cur = conn.cursor()
cur.execute("SELECT symbol, timeframe, MAX(timestamp) FROM ohlcv {pf} GROUP BY symbol, timeframe ORDER BY symbol")
print("Latest candles:")
for r in cur.fetchall(): print(f"  {{r[0]}} {{r[1]}}: {{r[2]}}")
conn.close()
""",
        "ohlcv_sample": """
import sys; sys.path.insert(0, '{wd}')
from dotenv import load_dotenv; load_dotenv()
import psycopg2, os
conn = psycopg2.connect(host='localhost', port=5432, dbname='crypto_trading',
    user='postgres', password=os.getenv('DB_PASSWORD','postgres'))
cur = conn.cursor()
cur.execute("SELECT timestamp, open, high, low, close, volume FROM ohlcv WHERE symbol='{p}' AND timeframe='{tf}' ORDER BY timestamp DESC LIMIT 5")
print(f"Latest 5 candles {p} {tf}:")
for r in cur.fetchall(): print(f"  {{r[0]}} C={{r[4]:.2f}} V={{r[5]:.0f}}")
conn.close()
""",
    }
    script = queries.get(query_type, queries["row_counts"])
    script = script.format(wd=WORK_DIR, pf=pair_filter,
                           p=pair or "BTC/USDT", tf=timeframe)
    return tool_run_command(f'python3 -c """{script}"""', timeout=20)


def tool_check_models(specialist: str = "all") -> str:
    models_dir = Path(WORK_DIR) / "models"
    if not models_dir.exists():
        return "ERROR: models/ directory not found"
    specialists = ["trend","momentum","volatility","volume","sentiment","onchain"] \
        if specialist == "all" else [specialist]
    results = ["Model stats:\n"]
    for spec in specialists:
        jsons = sorted(models_dir.glob(f"{spec}_params_*.json"))
        pkls  = sorted(models_dir.glob(f"{spec}_model_*.pkl"))
        results.append(f"\n{spec.upper()} ({len(pkls)} models):")
        for j in jsons:
            try:
                data = json.loads(j.read_text())
                s = data.get("stats", {})
                pair  = s.get("pair", j.stem.replace(f"{spec}_params_","").replace("_","/").upper())
                cv    = s.get("cv_accuracy", "?")
                gap   = s.get("overfit_gap", "?")
                nfeat = s.get("n_features", "?")
                sprint= s.get("sprint", "?")
                mtf   = " +MTF" if s.get("includes_mtf") else ""
                results.append(f"  {pair}: CV={cv:.3f} gap={gap:.3f} feat={nfeat} sprint={sprint}{mtf}")
            except Exception:
                results.append(f"  {j.name}: (unreadable)")
    return "\n".join(results)


def tool_run_forecast(pair: str = None) -> str:
    target = f'"{pair}"' if pair else "None"
    script = f"""
import sys, asyncio; sys.path.insert(0, '{WORK_DIR}')
from dotenv import load_dotenv; load_dotenv()
try:
    from src.models.live_forecast import generate_all_forecasts
    forecasts = asyncio.run(generate_all_forecasts())
    for p, f in forecasts.items():
        if {target} is None or p == {target}:
            conf = f.get('confidence', 0)
            ok = '✓ ACTIONABLE' if conf >= 0.70 else '✗ below 0.70'
            print(f"{{p}}: {{f.get('direction','?')}} conf={{conf:.3f}} {{ok}}")
except Exception as e:
    import traceback; traceback.print_exc()
"""
    return tool_run_command(f'python3 -c """{script}"""', timeout=60)


def tool_validate_sprint(sprint: int, verbose: bool = False) -> str:
    test_files = [
        f"tests/models/test_sprint{sprint}.py",
        f"tests/agent/test_sprint{sprint}.py",
        f"tests/data/test_sprint{sprint}.py",
    ]
    existing = [f for f in test_files if (Path(WORK_DIR) / f).exists()]
    if not existing:
        return f"No test files found for sprint {sprint}."
    flags = "-v" if verbose else "-q"
    return tool_run_command(f"python -m pytest {' '.join(existing)} {flags} --tb=short", timeout=300)


def tool_save_sprint_report(sprint: int, title: str, summary: str,
                             stats: dict = None, results: dict = None) -> str:
    stats = stats or {}
    results = results or {}
    report_path = Path(WORK_DIR) / f"sprint{sprint}_report.html"
    pairs_html = "".join(
        f"<tr><td>{p}</td><td>{d.get('cv_accuracy','')}</td>"
        f"<td>{d.get('overfit_gap','')}</td><td>{d.get('combined_conf','')}</td></tr>"
        for p, d in results.items()
    )
    stats_html = "".join(
        f"<div class='stat'><span class='val'>{v}</span><span class='lbl'>{k}</span></div>"
        for k, v in stats.items()
    )
    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<title>Sprint {sprint} — Crypto Trading AI</title>
<style>body{{font-family:system-ui,sans-serif;max-width:900px;margin:40px auto;padding:0 20px}}
h1{{font-size:1.6rem}}h2{{color:#555;font-weight:400;margin-top:0}}
.stats{{display:flex;gap:20px;flex-wrap:wrap;margin:20px 0}}
.stat{{background:#f5f5f5;padding:14px 20px;border-radius:8px;text-align:center}}
.val{{display:block;font-size:2rem;font-weight:700}}.lbl{{font-size:.8rem;color:#888}}
table{{width:100%;border-collapse:collapse;margin:12px 0}}th{{text-align:left;padding:8px 12px;background:#f5f5f5}}
td{{padding:8px 12px;border-bottom:1px solid #eee}}
.summary{{background:#fffbe6;border-left:4px solid #f5a623;padding:14px;margin:16px 0;border-radius:4px}}
</style></head><body>
<h1>Sprint {sprint} Completion Report — Crypto Trading AI</h1>
<h2>{title}</h2>
<div class="stats">{stats_html}</div>
<div class="summary">{summary}</div>
{"<table><tr><th>Pair</th><th>CV</th><th>Gap</th><th>Conf</th></tr>"+pairs_html+"</table>" if pairs_html else ""}
</body></html>"""
    report_path.write_text(html, encoding="utf-8")
    mem_save(f"Sprint {sprint} report saved: {title}. {summary[:100]}",
             metadata={"type": "sprint_report", "sprint": sprint})
    return f"OK: Report saved → {report_path}"


def tool_remember(fact: str, category: str = "general") -> str:
    """Explicitly save a fact to memory."""
    mem_save(fact, metadata={"type": "explicit", "category": category})
    return f"OK: Remembered — '{fact[:80]}'"


# ── Dispatch ──────────────────────────────────────────────────────────────────

def dispatch(name: str, args: dict) -> str:
    try:
        if name == "read_file":          return tool_read_file(args["path"])
        if name == "patch_file":         return tool_patch_file(args["path"], args["old_text"], args["new_text"])
        if name == "write_file":         return tool_write_file(args["path"], args["content"])
        if name == "list_files":         return tool_list_files(args["directory"], args.get("extension"))
        if name == "search_in_files":    return tool_search_in_files(args["query"], args.get("directory","src"))
        if name == "run_command":        return tool_run_command(args["command"], args.get("timeout",120))
        if name == "query_redis":        return tool_query_redis(args["what"], args.get("pair"))
        if name == "query_db":           return tool_query_db(args["query_type"], args.get("pair"), args.get("timeframe","1h"))
        if name == "check_models":       return tool_check_models(args.get("specialist","all"))
        if name == "run_forecast":       return tool_run_forecast(args.get("pair"))
        if name == "validate_sprint":    return tool_validate_sprint(args["sprint"], args.get("verbose",False))
        if name == "save_sprint_report": return tool_save_sprint_report(
            args["sprint"], args["title"], args["summary"], args.get("stats"), args.get("results"))
        if name == "remember":           return tool_remember(args["fact"], args.get("category","general"))
        return f"ERROR: Unknown tool: {name}"
    except KeyError as e:
        return f"ERROR: Missing argument {e}"
    except Exception as e:
        return f"ERROR in {name}: {e}"


# ── GLM API call ──────────────────────────────────────────────────────────────

def call_glm(messages: list) -> dict:
    for attempt, delay in enumerate([0] + RETRY_DELAYS):
        if delay:
            print(f"  {YELLOW}Rate limited — waiting {delay}s (retry {attempt}/{len(RETRY_DELAYS)})...{R}")
            time.sleep(delay)
        try:
            r = requests.post(BASE_URL,
                headers={"Content-Type": "application/json",
                         "Authorization": f"Bearer {API_KEY}"},
                json={"model": MODEL, "messages": messages,
                      "tools": TOOLS, "temperature": 0.1},
                timeout=120)
            if r.status_code == 429:
                if attempt < len(RETRY_DELAYS):
                    continue
                raise requests.HTTPError("429 — all retries exhausted")
            r.raise_for_status()
            return r.json()
        except requests.exceptions.Timeout:
            if attempt < len(RETRY_DELAYS):
                print(f"  {YELLOW}Timeout, retrying...{R}")
                continue
            raise
    raise RuntimeError("All retries failed")


# ── Agentic loop ──────────────────────────────────────────────────────────────

TOOL_ICONS = {
    "read_file":"📄", "patch_file":"✏️", "write_file":"📝",
    "query_redis":"🔴", "query_db":"🗄️", "check_models":"📊",
    "run_forecast":"🎯", "validate_sprint":"✅", "save_sprint_report":"📋",
    "run_command":"⚡", "list_files":"📁", "search_in_files":"🔍",
    "remember":"🧠",
}


def run_task(task: str) -> None:
    print(f"\n{BOLD}{BLUE}Task:{R} {task}\n")

    # Build system prompt enriched with relevant memories
    system = build_system_prompt(task)

    messages = [
        {"role": "system", "content": system},
        {"role": "user",   "content": task}
    ]
    iterations = 0
    last_response_text = ""

    while iterations < MAX_ITER:
        iterations += 1
        try:
            response = call_glm(messages)
        except Exception as e:
            print(f"{RED}API error: {e}{R}"); break

        choice = response["choices"][0]
        msg    = choice["message"]
        messages.append(msg)

        text = (msg.get("content") or "").strip()
        if text:
            print(f"\n{CYAN}GLM:{R} {text}\n")
            last_response_text = text

        if choice.get("finish_reason") == "stop" or not msg.get("tool_calls"):
            break

        for tc in msg.get("tool_calls", []):
            name = tc["function"]["name"]
            try:
                args = json.loads(tc["function"]["arguments"])
            except json.JSONDecodeError:
                args = {}

            icon    = TOOL_ICONS.get(name, "🔧")
            arg_str = ", ".join(f"{k}={repr(v)[:50]}" for k, v in args.items())
            print(f"  {YELLOW}{icon} {name}({arg_str}){R}")

            result = dispatch(name, args)

            if result.startswith("ERROR"):
                print(f"  {RED}✗ {result[:200]}{R}")
            elif result.startswith("OK:"):
                print(f"  {GREEN}✓ {result}{R}")
            elif result.startswith("SKIPPED:"):
                print(f"  {YELLOW}⏭ {result}{R}")
            else:
                lines   = result.split("\n")
                preview = "\n    ".join(lines[:8])
                suffix  = f"\n    {GRAY}... ({len(lines)} lines total){R}" if len(lines) > 8 else ""
                print(f"  {GRAY}{preview}{suffix}{R}")

            messages.append({
                "role": "tool",
                "tool_call_id": tc["id"],
                "content": result
            })

    if iterations >= MAX_ITER:
        print(f"\n{YELLOW}Max iterations ({MAX_ITER}) reached.{R}")

    # Save task + outcome to memory
    if last_response_text:
        save_task_memory(task, last_response_text)


# ── REPL ──────────────────────────────────────────────────────────────────────

def show_help():
    mem_status = f"{GREEN}Mem0 active{R}" if (HAS_MEM0 and _init_mem0()) else f"{YELLOW}file-based memory{R}"
    rich_status = f"{GREEN}Rich active{R}" if HAS_RICH else f"{YELLOW}plain terminal{R}"
    dry_status  = f"{RED}DRY RUN ON{R}" if DRY_RUN else f"{GREEN}live edits{R}"

    print(f"""
{BOLD}Trading AI Agent v2{R}  {GRAY}{MODEL} | {WORK_DIR}{R}
  Memory: {mem_status}  |  Diff UI: {rich_status}  |  Mode: {dry_status}

{YELLOW}Shortcuts:{R}
  /models [specialist]   — model stats (CV, gap, features)
  /forecast [pair]       — live forecast
  /redis [what] [pair]   — query Redis
  /db [query_type]       — query DB (row_counts/latest_candle/ohlcv_sample)
  /test <sprint>         — run sprint tests
  /memory                — show remembered facts
  /remember <text>       — manually save a memory
  /dry                   — toggle dry-run mode (show diffs but don't write)
  /ls [dir]              — list files
  /find <text>           — search in code
  /run <cmd>             — run shell command
  help                   — this screen
  exit                   — quit

{YELLOW}Example tasks:{R}
  > Read meta_model.py and add the adaptive confidence import and call
  > Check BTC confidence and tell me if we're close to 0.70
  > Run sprint 10 tests and fix any failures
  > Add 4h data fetching to live_signal.py then retrain trend model
""")


def cmd_show_memory():
    memories = mem_get_all(limit=25)
    if not memories:
        print(f"  {GRAY}No memories yet.{R}")
        return
    print(f"\n{BOLD}Agent memory ({len(memories)} entries):{R}")
    for m in memories:
        ts = m.get("ts", "")[:16]
        print(f"  {GRAY}{ts}{R}  {m['text'][:100]}")
    print()


def main():
    global DRY_RUN

    if not API_KEY:
        print(f"{RED}Set BIGMODEL_API_KEY:{R}  export BIGMODEL_API_KEY='your_key'")
        sys.exit(1)

    # Warm up Mem0 on startup (silent)
    _init_mem0()

    show_help()

    while True:
        try:
            task = input(f"{GREEN}Task:{R} ").strip()
        except (KeyboardInterrupt, EOFError):
            print(f"\n{GRAY}Bye!{R}"); break

        if not task:
            continue
        if task.lower() in ("exit", "quit"):
            break
        if task.lower() in ("help", "?"):
            show_help(); continue

        parts = task.split()
        cmd   = parts[0].lower()

        if cmd == "/models":
            print(tool_check_models(parts[1] if len(parts) > 1 else "all"))
        elif cmd == "/forecast":
            print(tool_run_forecast(parts[1] if len(parts) > 1 else None))
        elif cmd == "/redis":
            print(tool_query_redis(parts[1] if len(parts) > 1 else "all_keys",
                                   parts[2] if len(parts) > 2 else None))
        elif cmd == "/db":
            print(tool_query_db(parts[1] if len(parts) > 1 else "row_counts"))
        elif cmd == "/test":
            sprint = int(parts[1]) if len(parts) > 1 else 10
            print(tool_validate_sprint(sprint, verbose=True))
        elif cmd == "/memory":
            cmd_show_memory()
        elif cmd == "/remember":
            text = " ".join(parts[1:])
            if text:
                print(tool_remember(text))
            else:
                print(f"  {YELLOW}Usage: /remember <text>{R}")
        elif cmd == "/dry":
            DRY_RUN = not DRY_RUN
            state = f"{RED}ON — diffs shown but files NOT modified{R}" if DRY_RUN else f"{GREEN}OFF — live edits{R}"
            print(f"  Dry-run mode: {state}")
        elif cmd == "/ls":
            print(tool_list_files(parts[1] if len(parts) > 1 else "src", ".py"))
        elif cmd == "/find":
            print(tool_search_in_files(" ".join(parts[1:])))
        elif cmd == "/run":
            print(tool_run_command(" ".join(parts[1:])))
        else:
            run_task(task)


if __name__ == "__main__":
    main()