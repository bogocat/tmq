"""Prior-attempt discovery — point a fresh dispatch at a dead one's trail.

When a dispatched session dies mid-work (quota burn, hang, operator cull) the
next dispatch to the same ticket starts fresh: its prompt is built from the
issue/PR body alone, so the new agent has no idea a prior attempt existed or
where its trail lives (tmq#27). Everything needed is still on disk:

- the pi transcript under ``~/.pi/agent/sessions/--<cwd-slug>--/<ts>_<uuid>.jsonl``
  in the checkout the attempt ran in (the ledger row's ``worktree`` column —
  shared main checkout for fix/chore, per-ticket worktree for feature), matched
  to the ticket by the dispatch prompt's ``Issue: <gh>#<n>`` header and to the
  ledger row by session-start time (never by list position: the ledger is
  ordered by dispatch time, transcripts by last write);
- per-AC evidence under ``~/.tms/evidence/<session-name>/``;
- leftover checkout state (commits ahead of the resolved base ref + `git status`);
- the dispatch ledger (``tms_review.events``) telling us which attempts existed.

This module turns that into a **pointer** block for the prompt. Never transcript
content — transcripts run 100 KB to several MB.
"""

from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from tmq import events

MAX_ATTEMPTS = 3
TRANSCRIPT_SCAN_BYTES = 256 * 1024
MAX_STATUS_LINES = 20
MAX_LOG_LINES = 10
MAX_GIT_LINE_CHARS = 120
PAIR_WINDOW_SECONDS = 12 * 3600
GIT_TIMEOUT_SECONDS = 3.0

MAX_EVIDENCE_NAMES = 12

DEFAULT_EVIDENCE_ROOT = Path.home() / ".tms" / "evidence"
DISPATCH_PROMPT_MARK = "You are a dispatched coding agent."
GIT_BASE_CANDIDATES = ("origin/main", "origin/master", "main", "master")

_SESSION_STAMP = re.compile(r"^(\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2}-\d{3}Z)_")
_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")

JQ_RECIPE = (
    'jq -r \'select(.type=="message" and .message.role=="assistant")'
    '|(.message.content//[])[]?|select(.type=="text")|.text\' <transcript> | tail -40'
)

PRIOR_HEADER = """\
## Prior attempts on this ticket

A previous dispatch to this ticket is on record (its outcome is not recorded
here). Its trail still exists on disk — read it before planning, and do not
re-derive what it already established. The prior transcript holds whatever
plan it wrote and the hypotheses it ruled out; its proof artifacts are in the
evidence directory.
"""


@dataclass(frozen=True)
class Attempt:
    """One prior dispatch row, with whatever trail could be resolved for it."""

    created_at: object
    session: str
    model: str
    worktree: str = ""
    transcript: Path | None = None
    transcript_stats: str = ""
    evidence: tuple[str, ...] = ()


def _agent_dir() -> Path:
    """pi's agent dir: ``PI_CODING_AGENT_DIR`` when set, else ``~/.pi/agent``."""
    env = os.environ.get("PI_CODING_AGENT_DIR", "").strip()
    return Path(env) if env else Path.home() / ".pi" / "agent"


def session_dir_for(cwd: str, *, sessions_root: Path | None = None) -> Path:
    """Return the pi per-cwd session directory for ``cwd``.

    Mirrors pi's ``getDefaultSessionDirPath``: resolve the path (normalises
    trailing slashes / ``..``), strip one leading separator, map every ``/``,
    ``\\`` and ``:`` to ``-``, wrap in ``--…--``, under
    ``<agent-dir>/sessions``. Note ``PI_CODING_AGENT_SESSION_DIR`` is not used:
    it replaces the whole directory (no per-cwd slug) for ``--session-dir``.
    """
    root = sessions_root or (_agent_dir() / "sessions")
    resolved = os.path.abspath(cwd)  # noqa: PTH100 - lexical like node path.resolve; Path.resolve() follows symlinks
    slug = re.sub(r"^[/\\]", "", resolved)
    slug = re.sub(r"[/\\:]", "-", slug)
    return root / f"--{slug}--"


def _mentions_issue(text: str, gh_slug: str, number: int) -> bool:
    """True when ``text`` carries the dispatch header ``Issue: <gh>#<n>``.

    The negative lookahead keeps ``#27`` from matching ``#270`` / ``#2710``.
    """
    return re.search(rf"Issue: {re.escape(gh_slug)}#{number}(?!\d)", text) is not None


def _transcript_mentions_issue(path: Path, gh_slug: str, number: int) -> bool:
    """True when the transcript's dispatch prompt names this ticket.

    Anchored on the dispatch prompt line itself (``You are a dispatched coding
    agent.`` + the ``Issue:`` header in the same JSONL entry), not on any
    mention anywhere in the head — an agent that quotes another ticket's
    header in its own transcript must not be attributed to that ticket.
    """
    issue_re = re.compile(rf"Issue: {re.escape(gh_slug)}#{number}(?!\d)")
    try:
        remaining = TRANSCRIPT_SCAN_BYTES
        with open(path, encoding="utf-8", errors="replace") as fh:
            while remaining > 0:
                line = fh.readline()
                if not line:
                    break
                remaining -= len(line)
                if DISPATCH_PROMPT_MARK in line and issue_re.search(line):
                    return True
    except OSError:
        return False
    return False


def _mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def matching_transcripts(
    cwd: str,
    gh_slug: str,
    number: int,
    *,
    sessions_root: Path | None = None,
) -> list[Path]:
    """Transcripts in ``cwd``'s session dir that belong to this ticket, newest first."""
    directory = session_dir_for(cwd, sessions_root=sessions_root)
    if not directory.is_dir():
        return []
    return [
        path
        for path in sorted(directory.glob("*.jsonl"), key=_mtime, reverse=True)
        if _transcript_mentions_issue(path, gh_slug, number)
    ]


def _parse_time(value: object) -> datetime | None:
    """Parse a ledger timestamp (ISO string or datetime) into aware UTC."""
    if isinstance(value, datetime):
        parsed = value
    else:
        text = str(value or "").strip()
        if not text:
            return None
        normalized = f"{text[:-1]}+00:00" if text.endswith("Z") else text
        try:
            parsed = datetime.fromisoformat(normalized)
        except ValueError:
            return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _transcript_start(path: Path) -> datetime | None:
    """Session-start time from the filename stamp, falling back to mtime."""
    match = _SESSION_STAMP.match(path.name)
    if match:
        try:
            return datetime.strptime(match.group(1), "%Y-%m-%dT%H-%M-%S-%fZ").replace(tzinfo=timezone.utc)
        except ValueError:
            pass
    try:
        return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
    except OSError:
        return None


def _transcript_stats(path: Path) -> str:
    """``"<lines> lines, <size> MB"`` — streams in 1 MiB chunks."""
    try:
        size = path.stat().st_size
        lines = 0
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                lines += chunk.count(b"\n")
    except OSError:
        return ""
    return f"{lines} lines, {size / (1024 * 1024):.1f} MB"


def _evidence_files(session: str, *, evidence_root: Path | None = None) -> list[str]:
    """File names under ``~/.tms/evidence/<session>/`` (empty when absent)."""
    if not session:
        return []
    root = evidence_root or DEFAULT_EVIDENCE_ROOT
    directory = root / session
    try:
        if not directory.is_dir():
            return []
        names = sorted(p.name for p in directory.iterdir())
    except OSError:
        return []
    return names[:MAX_EVIDENCE_NAMES]


def _clean(line: str) -> str:
    """Strip control characters and cap length before embedding git output."""
    return _CONTROL_CHARS.sub(" ", line)[:MAX_GIT_LINE_CHARS]


def _git(cwd: str, argv: list[str]) -> str:
    """Run a read-only git command in ``cwd``; ``""`` on any failure."""
    try:
        proc = subprocess.run(
            ["git", "-C", cwd, *argv],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            timeout=GIT_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    if proc.returncode != 0:
        return ""
    return (proc.stdout or "").strip()


def _base_ref(cwd: str) -> str:
    """Resolve the base ref to compare HEAD against (``""`` when unknown)."""
    head = _git(cwd, ["symbolic-ref", "--short", "refs/remotes/origin/HEAD"])
    if head:
        return head
    for candidate in GIT_BASE_CANDIDATES:
        if _git(cwd, ["rev-parse", "--verify", "--quiet", f"{candidate}^{{commit}}"]):
            return candidate
    return ""


def worktree_state(cwd: str) -> str:
    """Leftover work in the dispatch checkout; ``""`` when nothing to report.

    A cwd that is missing or not a git work tree (e.g. a pruned worktree from
    an old attempt) yields ``""`` rather than a misleading "base ref
    unavailable" line.
    """
    if _git(cwd, ["rev-parse", "--is-inside-work-tree"]) != "true":
        return ""
    lines: list[str] = []
    base = _base_ref(cwd)
    if base:
        ahead = _git(cwd, ["rev-list", "--count", f"{base}..HEAD"])
        if ahead and ahead != "0":
            log = _git(cwd, ["log", "--oneline", f"{base}..HEAD", "-n", str(MAX_LOG_LINES)])
            lines.append(f"{ahead} commit(s) ahead of {base}:")
            lines.extend(f"  {_clean(line)}" for line in log.splitlines() if line.strip())
    else:
        lines.append("base ref unavailable (no origin/HEAD, origin/main, main) — commits ahead unknown")
    status = _git(cwd, ["status", "--short"])
    if status:
        changed = [_clean(line) for line in status.splitlines() if line.strip()]
        shown = changed[:MAX_STATUS_LINES]
        lines.append(f"uncommitted changes ({len(changed)}):")
        lines.extend(f"  {line}" for line in shown)
        if len(changed) > len(shown):
            lines.append(f"  ... {len(changed) - len(shown)} more")
    return "\n".join(lines)


def _short_time(raw: object) -> str:
    """Render a ledger timestamp as ``2026-12-16 13:37 UTC`` (best effort)."""
    parsed = _parse_time(raw)
    if parsed is None:
        return str(raw or "").strip()
    return parsed.strftime("%Y-%m-%d %H:%M UTC")


def _closest_transcript(
    cwd: str,
    gh_slug: str,
    number: int,
    row_time: datetime | None,
    claimed: set[Path],
    *,
    sessions_root: Path | None,
) -> Path | None:
    """Pick the unclaimed transcript whose session start is nearest ``row_time``."""
    candidates = [
        path for path in matching_transcripts(cwd, gh_slug, number, sessions_root=sessions_root) if path not in claimed
    ]
    if not candidates:
        return None
    if row_time is None:
        return candidates[0]
    best: Path | None = None
    best_delta: float | None = None
    for path in candidates:
        start = _transcript_start(path)
        if start is None:
            continue
        delta = abs((start - row_time).total_seconds())
        if delta > PAIR_WINDOW_SECONDS:
            continue
        if best_delta is None or delta < best_delta:
            best, best_delta = path, delta
    return best


def resolve_attempts(
    *,
    repo: str,
    issue: int,
    gh_slug: str,
    cwd: str,
    dsn: str = "",
    limit: int = MAX_ATTEMPTS,
    sessions_root: Path | None = None,
    evidence_root: Path | None = None,
) -> list[Attempt]:
    """Join the dispatch ledger with the on-disk trail, newest attempt first.

    Each ledger row names the checkout its session ran in (``worktree``), so
    that checkout — not only the current dispatch's cwd — is scanned; a
    review in the main checkout and a fix-review in a worktree are different
    session dirs. A transcript is paired with the row whose dispatch time is
    nearest its session-start stamp (bounded window), never by list index.
    """
    rows = events.dispatch_history(repo=repo, issue=issue, limit=limit, dsn=dsn)
    if not rows:
        return []
    claimed: set[Path] = set()
    attempts: list[Attempt] = []
    for row in rows:
        session = str(row.get("session") or "")
        row_cwd = str(row.get("worktree") or cwd)
        row_time_raw = row.get("created_at") or row.get("event_timestamp") or ""
        transcript = _closest_transcript(
            row_cwd, gh_slug, issue, _parse_time(row_time_raw), claimed, sessions_root=sessions_root
        )
        if transcript is not None:
            claimed.add(transcript)
        attempts.append(
            Attempt(
                created_at=row_time_raw,
                session=session,
                model=str(row.get("model") or ""),
                worktree=row_cwd,
                transcript=transcript,
                transcript_stats=_transcript_stats(transcript) if transcript is not None else "",
                evidence=tuple(_evidence_files(session, evidence_root=evidence_root)),
            )
        )
    return attempts


def render_block(attempts: list[Attempt], *, worktree: str = "", shared_checkout: bool = False, cwd: str = "") -> str:
    """Render the pointer block; ``""`` when there is nothing to point at."""
    if not attempts:
        return ""
    lines = [PRIOR_HEADER]
    for number, attempt in enumerate(attempts, start=1):
        bits = [attempt.session or "(unknown session)"]
        when = _short_time(attempt.created_at)
        if when:
            bits.append(when)
        if attempt.model:
            bits.append(attempt.model)
        lines.append(f"{number}. " + " · ".join(bits))
        if attempt.worktree and cwd and attempt.worktree != cwd:
            lines.append(f"   - checkout: `{attempt.worktree}` (different from this dispatch's cwd)")
        if attempt.transcript is not None:
            stats = f" ({attempt.transcript_stats})" if attempt.transcript_stats else ""
            lines.append(f"   - transcript: `{attempt.transcript}`{stats}")
        else:
            lines.append("   - transcript: none found in that checkout's session directory")
        if attempt.evidence:
            names = ", ".join(attempt.evidence)
            lines.append(f"   - evidence: `~/.tms/evidence/{attempt.session}/` — {names}")
    if worktree:
        lines.append("")
        if shared_checkout:
            lines.append("Checkout state (shared main checkout — may include other agents' work):")
        else:
            lines.append("Worktree state (this checkout):")
        lines.extend(f"  {line}" for line in worktree.splitlines())
    lines.append("")
    lines.append("Read the last assistant turns of a transcript before planning:")
    lines.append(f"    {JQ_RECIPE}")
    lines.append("")
    lines.append("---")
    lines.append("")
    return "\n".join(lines)


def collect_block(
    *,
    repo: str,
    issue: int,
    gh_slug: str,
    cwd: str,
    dsn: str = "",
    limit: int = MAX_ATTEMPTS,
    shared_checkout: bool = False,
    sessions_root: Path | None = None,
    evidence_root: Path | None = None,
) -> str:
    """Best-effort prior-attempts block for a dispatch prompt.

    Returns ``""`` when there is no prior attempt or when the lookup fails —
    a history lookup must never fail a dispatch.
    """
    try:
        attempts = resolve_attempts(
            repo=repo,
            issue=issue,
            gh_slug=gh_slug,
            cwd=cwd,
            dsn=dsn,
            limit=limit,
            sessions_root=sessions_root,
            evidence_root=evidence_root,
        )
        if not attempts:
            return ""
    except Exception as exc:
        events.warn(f"prior-attempt lookup failed (continuing without it): {exc}")
        return ""
    try:
        worktree = worktree_state(cwd)
    except Exception:
        worktree = ""
    return render_block(attempts, worktree=worktree, shared_checkout=shared_checkout, cwd=cwd)
