"""Prior-attempt discovery — point a fresh dispatch at a dead one's trail.

When a dispatched session dies mid-work (quota burn, hang, operator cull) the
next dispatch to the same ticket starts fresh: its prompt is built from the
issue/PR body alone, so the new agent has no idea a prior attempt existed or
where its trail lives (tmq#27). Everything needed is still on disk:

- the pi transcript under ``~/.pi/agent/sessions/--<cwd-slug>--/<ts>_<uuid>.jsonl``
  (same worktree cwd for feature dispatches, shared main-checkout dir for
  fix/chore), matched to the ticket by the ``Issue: <gh>#<n>`` prompt header —
  never by mere recency, since that directory is shared across tickets;
- per-AC evidence under ``~/.tms/evidence/<session-name>/``;
- leftover worktree state (commits ahead of origin/main + `git status`);
- the dispatch ledger (``tms_review.events``) telling us which attempts existed.

This module turns that into a **pointer** block for the prompt. Never transcript
content — transcripts run 100 KB to several MB.
"""

from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

from tmq import events

MAX_ATTEMPTS = 3
TRANSCRIPT_SCAN_LINES = 400
MAX_STATUS_LINES = 20
MAX_LOG_LINES = 10

DEFAULT_SESSIONS_ROOT = Path.home() / ".pi" / "agent" / "sessions"
DEFAULT_EVIDENCE_ROOT = Path.home() / ".tms" / "evidence"

JQ_RECIPE = (
    'jq -r \'select(.type=="message" and .message.role=="assistant")'
    '|(.message.content//[])[]?|select(.type=="text")|.text\' <transcript> | tail -40'
)

PRIOR_HEADER = """\
## Prior attempts on this ticket

A previous dispatch to this ticket did not finish. Its trail still exists on
disk — read it before planning, and do not re-derive what it already
established. The plan it had approved and the things it ruled out are in the
transcript; its proof artifacts are in the evidence directory.
"""


@dataclass(frozen=True)
class Attempt:
    """One prior dispatch row, with whatever trail could be resolved for it."""

    created_at: str
    session: str
    model: str
    transcript: Path | None = None
    transcript_stats: str = ""
    evidence: tuple[str, ...] = ()


def session_dir_for(cwd: str, *, sessions_root: Path | None = None) -> Path:
    """Return the pi per-cwd session directory for ``cwd``.

    Mirrors pi's own slug: strip one leading separator, then map every
    ``/``, ``\\`` and ``:`` to ``-`` and wrap in ``--…--``.
    ``PI_CODING_AGENT_SESSION_DIR`` (set by ``--session-dir``) overrides the
    default root.
    """
    root = sessions_root
    if root is None:
        env = os.environ.get("PI_CODING_AGENT_SESSION_DIR", "").strip()
        root = Path(env) if env else DEFAULT_SESSIONS_ROOT
    slug = re.sub(r"^[/\\]", "", cwd)
    slug = re.sub(r"[/\\:]", "-", slug)
    return root / f"--{slug}--"


def _mentions_issue(text: str, gh_slug: str, number: int) -> bool:
    """True when ``text`` carries the dispatch header ``Issue: <gh>#<n>``.

    The negative lookahead keeps ``#27`` from matching ``#270`` / ``#2710``.
    """
    return re.search(rf"Issue: {re.escape(gh_slug)}#{number}(?!\d)", text) is not None


def _transcript_mentions_issue(path: Path, gh_slug: str, number: int) -> bool:
    """Scan the head of a transcript (bounded) for the issue header marker."""
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            for _ in range(TRANSCRIPT_SCAN_LINES):
                line = fh.readline()
                if not line:
                    break
                if _mentions_issue(line, gh_slug, number):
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


def _transcript_stats(path: Path) -> str:
    """``"<lines> lines, <size> MB"`` — cheap enough for a multi-MB transcript."""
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
        return sorted(p.name for p in directory.iterdir())
    except OSError:
        return []


def _git(cwd: str, argv: list[str]) -> str:
    """Run a read-only git command in ``cwd``; ``""`` on any failure."""
    try:
        proc = subprocess.run(
            ["git", "-C", cwd, *argv],
            capture_output=True,
            text=True,
            check=False,
            timeout=10.0,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    if proc.returncode != 0:
        return ""
    return (proc.stdout or "").strip()


def worktree_state(cwd: str) -> str:
    """Leftover work in the dispatch checkout; ``""`` when nothing to report.

    Commits are measured against ``origin/main`` (the base the worktree layer
    creates from) so a clean fresh checkout renders nothing rather than
    parroting the repo's recent history.
    """
    lines: list[str] = []
    ahead = _git(cwd, ["rev-list", "--count", "origin/main..HEAD"])
    if ahead and ahead != "0":
        log = _git(cwd, ["log", "--oneline", "origin/main..HEAD", "-n", str(MAX_LOG_LINES)])
        lines.append(f"{ahead} commit(s) ahead of origin/main:")
        lines.extend(f"  {line}" for line in log.splitlines() if line.strip())
    status = _git(cwd, ["status", "--short"])
    if status:
        changed = [line for line in status.splitlines() if line.strip()]
        shown = changed[:MAX_STATUS_LINES]
        lines.append(f"uncommitted changes ({len(changed)}):")
        lines.extend(f"  {line}" for line in shown)
        if len(changed) > len(shown):
            lines.append(f"  ... {len(changed) - len(shown)} more")
    return "\n".join(lines)


def _short_time(raw: str) -> str:
    """``2026-12-16T13:37:05+00:00`` → ``2026-12-16 13:37 UTC`` (best effort).

    Only labels ``UTC`` when the timestamp actually carries a zero offset;
    a non-UTC timestamp renders without a timezone claim.
    """
    text = (raw or "").strip()
    if not text:
        return ""
    if "T" not in text:
        return text
    date, _, rest = text.partition("T")
    clock = rest[:5]
    if rest.endswith(("+00:00", "+00", "Z")):
        return f"{date} {clock} UTC"
    return f"{date} {clock}"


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
    """Join the dispatch ledger with the on-disk trail, newest attempt first."""
    rows = events.dispatch_history(repo=repo, issue=issue, limit=limit, dsn=dsn)
    if not rows:
        return []
    transcripts = matching_transcripts(cwd, gh_slug, issue, sessions_root=sessions_root)
    attempts: list[Attempt] = []
    seen_evidence: set[str] = set()
    for index, row in enumerate(rows):
        session = str(row.get("session") or "")
        transcript = transcripts[index] if index < len(transcripts) else None
        evidence: list[str] = []
        if session and session not in seen_evidence:
            seen_evidence.add(session)
            evidence = _evidence_files(session, evidence_root=evidence_root)
        attempts.append(
            Attempt(
                created_at=str(row.get("created_at") or row.get("event_timestamp") or ""),
                session=session,
                model=str(row.get("model") or ""),
                transcript=transcript,
                transcript_stats=_transcript_stats(transcript) if transcript is not None else "",
                evidence=tuple(evidence),
            )
        )
    return attempts


def render_block(attempts: list[Attempt], *, worktree: str = "") -> str:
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
        if attempt.transcript is not None:
            stats = f" ({attempt.transcript_stats})" if attempt.transcript_stats else ""
            lines.append(f"   - transcript: `{attempt.transcript}`{stats}")
        else:
            lines.append("   - transcript: none found for this checkout")
        if attempt.evidence:
            names = ", ".join(attempt.evidence)
            lines.append(f"   - evidence: `~/.tms/evidence/{attempt.session}/` — {names}")
    if worktree:
        lines.append("")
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
        return render_block(attempts, worktree=worktree_state(cwd))
    except Exception as exc:
        events.warn(f"prior-attempt lookup failed (continuing without it): {exc}")
        return ""
