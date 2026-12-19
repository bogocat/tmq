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
MAX_TRANSCRIPT_FILES = 200
TRANSCRIPT_SCAN_BYTES = 256 * 1024
HEADER_WINDOW_CHARS = 1200
PAIR_BACKWARD_SKEW_SECONDS = 300
STATS_READ_CAP_BYTES = 64 * 1024 * 1024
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

Earlier dispatches for this ticket are on record (up to the three most recent;
the dispatch ledger is not a status log). Below is whatever trail the lookup
resolved on disk — transcripts, evidence directories, and this dispatch's own
checkout state. Read the listed trail before planning, and do not re-derive what
a prior attempt already established.
"""


@dataclass(frozen=True)
class Attempt:
    """One prior dispatch row, with whatever trail could be resolved for it."""

    created_at: object
    session: str
    model: str
    dispatch_type: str = ""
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


def _transcript_mentions_issue(path: Path, gh_slug: str, number: int) -> bool:
    """True when the transcript's dispatch prompt names this ticket.

    pi writes a ~57 KB ``system`` entry *before* the dispatch prompt, so the
    scan reads the first ``TRANSCRIPT_SCAN_BYTES`` in byte-bounded lines until
    the first line carrying the prompt mark (a real transcript's prompt sits
    ~60-90 KB in). The match is then anchored on the prompt's own header — the
    mark is the *first* one in that line and ``Issue:`` must follow within a
    short window inside the header preamble — so a body that quotes another
    ticket's ``Issue:`` line (or even a full header block) cannot match.
    """
    header_re = re.compile(
        rf"{re.escape(DISPATCH_PROMPT_MARK)}[\s\S]{{0,400}}?You are working in the repository at:"
        rf"[\s\S]{{0,400}}?Issue: {re.escape(gh_slug)}#{number}(?!\d)"
    )
    mark = DISPATCH_PROMPT_MARK.encode()
    try:
        with open(path, "rb") as fh:
            remaining = TRANSCRIPT_SCAN_BYTES
            while remaining > 0:
                line = fh.readline(remaining)
                if not line:
                    return False
                remaining -= len(line)
                if mark in line:
                    text = line.decode("utf-8", errors="replace").replace("\\n", "\n")
                    mark_at = text.find(DISPATCH_PROMPT_MARK)
                    header = text[mark_at : mark_at + HEADER_WINDOW_CHARS]
                    return header_re.search(header) is not None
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
    matched: list[Path] = []
    for path in sorted(directory.glob("*.jsonl"), key=_mtime, reverse=True):
        if _transcript_mentions_issue(path, gh_slug, number):
            matched.append(path)
            if len(matched) >= MAX_TRANSCRIPT_FILES:
                break
    return matched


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
        budget = STATS_READ_CAP_BYTES
        with open(path, "rb") as fh:
            while budget > 0:
                chunk = fh.read(min(1 << 20, budget))
                if not chunk:
                    break
                budget -= len(chunk)
                lines += chunk.count(b"\n")
    except OSError:
        return ""
    suffix = "+" if size > STATS_READ_CAP_BYTES else ""
    return f"{lines}{suffix} lines, {size / (1024 * 1024):.1f} MB"


def _evidence_files(session: str, *, evidence_root: Path | None = None) -> list[str]:
    """File names under ``~/.tms/evidence/<session>/`` (empty when absent)."""
    if not session or "/" in session or "\\" in session or ".." in session or session == ".":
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


def _path_text(path: Path) -> str:
    """Path as prompt text: control characters stripped, not length-capped."""
    return _CONTROL_CHARS.sub("", str(path))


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
        tried = ", ".join(("origin/HEAD", *GIT_BASE_CANDIDATES))
        lines.append(f"base ref unavailable ({tried}) — commits ahead unknown")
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


def _assign_transcripts(
    rows: list[dict[str, object]],
    *,
    gh_slug: str,
    number: int,
    cwd: str,
    sessions_root: Path | None,
) -> dict[int, Path]:
    """Pair ledger rows with transcripts globally by smallest time delta.

    All candidate (row, transcript) pairs within ``PAIR_WINDOW_SECONDS`` are
    ranked by ``|session-start - dispatch-time|`` and assigned smallest-first,
    each row and each transcript used at most once. Global (not per-row
    greedy) matters: a newer attempt that left *no* transcript must not grab
    an older attempt's transcript merely because it was processed first.
    """
    dir_cache: dict[str, list[Path]] = {}

    def candidates_for(directory_cwd: str) -> list[Path]:
        if directory_cwd not in dir_cache:
            dir_cache[directory_cwd] = matching_transcripts(directory_cwd, gh_slug, number, sessions_root=sessions_root)
        return dir_cache[directory_cwd]

    ranked: list[tuple[float, int, Path]] = []
    for index, row in enumerate(rows):
        row_cwd = str(row.get("worktree") or cwd)
        row_time = _parse_time(row.get("created_at") or row.get("event_timestamp"))
        if row_time is None:
            continue
        for path in candidates_for(row_cwd):
            start = _transcript_start(path)
            if start is None:
                continue
            offset = (start - row_time).total_seconds()
            if -PAIR_BACKWARD_SKEW_SECONDS <= offset <= PAIR_WINDOW_SECONDS:
                ranked.append((abs(offset), index, path))

    ranked.sort(key=lambda item: (item[0], item[1]))
    assigned_rows: set[int] = set()
    assigned_paths: set[Path] = set()
    mapping: dict[int, Path] = {}
    for _delta, index, path in ranked:
        if index in assigned_rows or path in assigned_paths:
            continue
        mapping[index] = path
        assigned_rows.add(index)
        assigned_paths.add(path)
    return mapping


def resolve_attempts(
    *,
    repo: str,
    issue: int,
    gh_slug: str,
    cwd: str,
    dsn: str = "",
    limit: int = MAX_ATTEMPTS,
    dispatch_type: str = "",
    sessions_root: Path | None = None,
    evidence_root: Path | None = None,
) -> list[Attempt]:
    """Join the dispatch ledger with the on-disk trail, newest attempt first.

    Each ledger row names the checkout its session ran in (``worktree``), so
    that checkout — not only the current dispatch's cwd — is scanned; a
    review in the main checkout and a fix-review in a worktree are different
    session dirs. Transcripts are assigned globally by nearest session-start
    stamp within a window, never by list index and never per-row greedy.

    ``dispatch_type`` restricts the ledger lookup for **review** dispatches
    only — a reviewer is never pointed at the author's session (review
    independence). Author dispatches (feature/fix/chore/fix-review) see every
    prior attempt on the ticket, whatever its type.
    """
    ledger_type = "review" if dispatch_type == "review" else None
    rows = events.dispatch_history(repo=repo, issue=issue, limit=limit, dsn=dsn, dispatch_type=ledger_type)
    if not rows:
        return []
    assigned = _assign_transcripts(rows, gh_slug=gh_slug, number=issue, cwd=cwd, sessions_root=sessions_root)
    attempts: list[Attempt] = []
    for index, row in enumerate(rows):
        session = str(row.get("session") or "")
        transcript = assigned.get(index)
        attempts.append(
            Attempt(
                created_at=row.get("created_at") or row.get("event_timestamp") or "",
                session=session,
                model=str(row.get("model") or ""),
                dispatch_type=str(row.get("dispatch_type") or ""),
                worktree=str(row.get("worktree") or cwd),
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
        # Ledger/evidence strings are repo-controlled text going into a prompt:
        # strip control chars + cap length so they cannot spoof a marker line.
        bits = [_clean(attempt.session) or "(unknown session)"]
        when = _short_time(attempt.created_at)
        if when:
            bits.append(_clean(when))
        if attempt.model:
            bits.append(_clean(attempt.model))
        lines.append(f"{number}. " + " · ".join(bits))
        if attempt.worktree and cwd and attempt.worktree != cwd:
            lines.append(f"   - checkout: `{_clean(attempt.worktree)}` (different from this dispatch's cwd)")
        if attempt.transcript is not None:
            stats = f" ({attempt.transcript_stats})" if attempt.transcript_stats else ""
            lines.append(f"   - transcript: `{_path_text(attempt.transcript)}`{stats}")
        else:
            lines.append("   - transcript: none found in that checkout's session directory")
        if attempt.evidence:
            names = ", ".join(_clean(name) for name in attempt.evidence)
            lines.append(f"   - evidence: `~/.tms/evidence/{_clean(attempt.session)}/` — {names}")
    if worktree:
        lines.append("")
        if shared_checkout:
            lines.append("Checkout state (shared main checkout — may include other agents' work):")
        else:
            lines.append("Worktree state (this checkout):")
        lines.extend(f"  {line}" for line in worktree.splitlines())
    if any(attempt.transcript is not None for attempt in attempts):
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
    dispatch_type: str = "",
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
            dispatch_type=dispatch_type,
            sessions_root=sessions_root,
            evidence_root=evidence_root,
        )
        if not attempts:
            return ""
        try:
            worktree = worktree_state(cwd)
        except Exception:
            worktree = ""
        return render_block(attempts, worktree=worktree, shared_checkout=shared_checkout, cwd=cwd)
    except Exception as exc:
        events.warn(f"prior-attempt lookup failed (continuing without it): {exc}")
        return ""
