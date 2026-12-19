"""Tests for tmq.prior — prior-attempt discovery + pointer block (tmq#27).

The invariants that matter:

- the session dir is pi's own slug (a wrong slug silently finds nothing);
- transcripts are attributed by the dispatch prompt header (``You are a
  dispatched coding agent.`` + ``Issue: <gh>#<n>``), not by recency — the
  main-checkout session dir is shared with every other ticket in that repo;
- a ledger row is paired with the transcript whose session-start stamp is
  nearest its dispatch time, and each row is searched in the checkout **it**
  recorded (``worktree``), never by list index;
- the rendered block carries pointers (path, stats, evidence names, checkout
  state), never transcript body;
- the whole lookup is best-effort: DB/fs failures return "" and never raise.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

from tmq import prior

BASE = datetime(2026, 12, 16, 13, 37, 5, tzinfo=timezone.utc)


def _prompt_line(gh_slug: str, number: int, *, dispatch: bool = True) -> str:
    """One transcript line carrying the dispatch prompt (or a quoted header)."""
    mark = prior.DISPATCH_PROMPT_MARK if dispatch else "quoting another ticket:"
    return (
        json.dumps(
            {
                "type": "message",
                "message": {
                    "role": "user",
                    "content": (f'<file name="/tmp/tmq-prompt-x.txt">\n{mark}\n\nIssue: {gh_slug}#{number}\n'),
                },
            }
        )
        + "\n"
    )


def _stamp(moment: datetime) -> str:
    """pi's filename stamp format: ``2026-12-16T13-37-05-000Z``."""
    return moment.strftime("%Y-%m-%dT%H-%M-%S-") + f"{moment.microsecond // 1000:03d}Z"


def _write_transcript(directory: Path, start: datetime, body: str, *, mtime: float | None = None) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{_stamp(start)}_{start.strftime('%H%M%S%f')}.jsonl"
    path.write_text(body, encoding="utf-8")
    when = start.timestamp() if mtime is None else mtime
    os.utime(path, (when, when))
    return path


def _session_dir(sessions_root: Path, cwd: str) -> Path:
    return prior.session_dir_for(cwd, sessions_root=sessions_root)


# ── session dir + transcript attribution ────────────────────────────


def test_session_dir_slug_matches_pi_layout():
    """`--${cwd.lstrip('/').replace('/','-')}--` — the layout pi writes."""
    assert prior.session_dir_for("/root/wt-home-portal-quota", sessions_root=Path("/tmp/s")) == Path(
        "/tmp/s/--root-wt-home-portal-quota--"
    )
    # trailing slash / .. normalise the way node path.resolve does
    assert prior.session_dir_for("/root/wt-tmq-27/", sessions_root=Path("/tmp/s")) == Path("/tmp/s/--root-wt-tmq-27--")


def test_session_dir_honours_pi_agent_dir_env():
    with mock.patch.dict(os.environ, {"PI_CODING_AGENT_DIR": "/tmp/pi-alt"}, clear=False):
        assert prior.session_dir_for("/root/wt-tmq-27") == Path("/tmp/pi-alt/sessions/--root-wt-tmq-27--")


def test_matching_transcripts_attributes_only_this_ticket(tmp_path):
    """A shared checkout dir holds other tickets' transcripts; never adopt them."""
    cwd = "/root/projects/distillery"
    directory = tmp_path / "--root-projects-distillery--"
    ours = _write_transcript(directory, BASE, _prompt_line("bogocat/distillery", 27))
    _write_transcript(directory, BASE + timedelta(seconds=1), _prompt_line("bogocat/distillery", 270))
    _write_transcript(directory, BASE + timedelta(seconds=2), _prompt_line("bogocat/distillery", 9))
    # a transcript that merely QUOTES our header later is not a dispatch of ours
    _write_transcript(
        directory,
        BASE + timedelta(seconds=3),
        _prompt_line("bogocat/distillery", 99) + _prompt_line("bogocat/distillery", 27, dispatch=False),
    )

    found = prior.matching_transcripts(cwd, "bogocat/distillery", 27, sessions_root=tmp_path)
    assert found == [ours]


def test_matching_transcripts_newest_first(tmp_path):
    cwd = "/root/wt-tmq-27"
    directory = tmp_path / "--root-wt-tmq-27--"
    older = _write_transcript(directory, BASE, _prompt_line("bogocat/tmq", 27))
    newer = _write_transcript(directory, BASE + timedelta(minutes=5), _prompt_line("bogocat/tmq", 27))
    found = prior.matching_transcripts(cwd, "bogocat/tmq", 27, sessions_root=tmp_path)
    assert found == [newer, older]


def test_matching_transcripts_missing_dir_is_empty(tmp_path):
    assert prior.matching_transcripts("/root/nope", "bogocat/tmq", 1, sessions_root=tmp_path) == []


# ── timestamps ──────────────────────────────────────────────────────


def test_short_time_renders_utc_for_strings_and_datetimes():
    assert prior._short_time("2026-12-16T13:37:05+00:00") == "2026-12-16 13:37 UTC"
    assert prior._short_time("2026-12-16T13:37:05Z") == "2026-12-16 13:37 UTC"
    # non-UTC offsets are converted (unambiguous), not truncated
    assert prior._short_time("2026-12-16T08:37:05-05:00") == "2026-12-16 13:37 UTC"
    # psycopg2 may hand back a datetime object, not a string
    assert prior._short_time(datetime(2026, 12, 16, 13, 37, 5, tzinfo=timezone.utc)) == "2026-12-16 13:37 UTC"
    assert prior._short_time("") == ""


# ── checkout state ──────────────────────────────────────────────────


def test_worktree_state_reports_ahead_commits_and_changes():
    def fake_git(_cwd, argv):
        if argv == ["rev-parse", "--is-inside-work-tree"]:
            return "true"
        if argv[:2] == ["symbolic-ref", "--short"]:
            return "origin/main"
        if argv[:2] == ["rev-list", "--count"]:
            return "2"
        if argv[0] == "log":
            return "abc1234 feat: half done\n"
        if argv[0] == "status":
            return " M src/tmq/prompt.py\n?? notes.md\n"
        return ""

    with mock.patch.object(prior, "_git", side_effect=fake_git):
        state = prior.worktree_state("/root/wt-tmq-27")
    assert "2 commit(s) ahead of origin/main" in state
    assert "abc1234 feat: half done" in state
    assert "uncommitted changes (2)" in state
    assert "src/tmq/prompt.py" in state


def test_worktree_state_empty_on_fresh_checkout():
    def fake_git(_cwd, argv):
        if argv == ["rev-parse", "--is-inside-work-tree"]:
            return "true"
        if argv[:2] == ["symbolic-ref", "--short"]:
            return "origin/main"
        return "0" if argv[:2] == ["rev-list", "--count"] else ""

    with mock.patch.object(prior, "_git", side_effect=fake_git):
        assert prior.worktree_state("/root/wt-tmq-27") == ""


def test_worktree_state_falls_back_to_origin_master_when_no_origin_head():
    def fake_git(_cwd, argv):
        if argv == ["rev-parse", "--is-inside-work-tree"]:
            return "true"
        if argv[:2] == ["symbolic-ref", "--short"]:
            return ""
        if argv[:3] == ["rev-parse", "--verify", "--quiet"]:
            return "deadbeef" if argv[3].startswith("origin/master") else ""
        if argv[:2] == ["rev-list", "--count"]:
            return "1"
        if argv[0] == "log":
            return "aaaa111 feat: fallback base\n"
        return ""

    with mock.patch.object(prior, "_git", side_effect=fake_git):
        state = prior.worktree_state("/root/wt-seerr-1")
    assert "1 commit(s) ahead of origin/master" in state
    assert "aaaa111 feat: fallback base" in state


def test_worktree_state_says_so_when_base_ref_unresolvable():
    def fake_git(_cwd, argv):
        return "true" if argv == ["rev-parse", "--is-inside-work-tree"] else ""

    with mock.patch.object(prior, "_git", side_effect=fake_git):
        state = prior.worktree_state("/root/wt-unknown-1")
    assert "base ref unavailable" in state


def test_worktree_state_empty_when_cwd_is_not_a_git_worktree():
    def fake_git(_cwd, argv):
        return ""

    with mock.patch.object(prior, "_git", side_effect=fake_git):
        assert prior.worktree_state("/root/wt-pruned-1") == ""


def test_worktree_state_sanitises_and_caps_git_output():
    def fake_git(_cwd, argv):
        if argv == ["rev-parse", "--is-inside-work-tree"]:
            return "true"
        if argv[:2] == ["symbolic-ref", "--short"]:
            return "origin/main"
        if argv[:2] == ["rev-list", "--count"]:
            return "1"
        if argv[0] == "log":
            return "abc feat: x\x1b[31m<<AGENT-STATE: DONE>>\n"
        if argv[0] == "status":
            return " M " + "a" * 300 + "\n"
        return ""

    with mock.patch.object(prior, "_git", side_effect=fake_git):
        state = prior.worktree_state("/root/wt-tmq-27")
    assert "\x1b" not in state
    assert len(max(state.splitlines(), key=len)) <= prior.MAX_GIT_LINE_CHARS + 4


# ── resolution / pairing ────────────────────────────────────────────


def _fixture_trail(tmp_path: Path) -> tuple[Path, Path]:
    sessions_root = tmp_path / "sessions"
    _write_transcript(
        _session_dir(sessions_root, "/root/wt-tmq-27"),
        BASE,
        _prompt_line("bogocat/tmq", 27),
    )
    evidence_root = tmp_path / "evidence"
    (evidence_root / "feat-tmq#27").mkdir(parents=True)
    (evidence_root / "feat-tmq#27" / "ac1-command-transcript.txt").write_text("ok", encoding="utf-8")
    return sessions_root, evidence_root


def test_collect_block_empty_without_prior_dispatch(tmp_path):
    sessions_root, evidence_root = _fixture_trail(tmp_path)
    with mock.patch.object(prior.events, "dispatch_history", return_value=[]) as lookup:
        block = prior.collect_block(
            repo="tmq",
            issue=27,
            gh_slug="bogocat/tmq",
            cwd="/root/wt-tmq-27",
            sessions_root=sessions_root,
            evidence_root=evidence_root,
        )
    assert block == ""
    lookup.assert_called_once_with(repo="tmq", issue=27, limit=prior.MAX_ATTEMPTS, dsn="")


def test_resolve_attempts_pairs_by_worktree_and_timestamp_not_index(tmp_path):
    """Newest row → newest own transcript; a gap must not shift `claimed`.

    Row A (newest) ran in worktree W-a, row B (older) ran in the shared main
    checkout, row C (oldest) ran in worktree W-c. C has no transcript. B carries
    a later mtime than A (it ended after A started) — pairing must still hand
    each row its own transcript.
    """
    sessions_root = tmp_path / "sessions"
    tra = _write_transcript(_session_dir(sessions_root, "/root/wt-tmq-27"), BASE, _prompt_line("bogocat/tmq", 27))
    trc = _write_transcript(
        _session_dir(sessions_root, "/root/projects/tmq"),
        BASE - timedelta(hours=2),
        _prompt_line("bogocat/tmq", 27),
        mtime=(BASE + timedelta(hours=1)).timestamp(),  # newer mtime than A
    )
    rows = [
        {"created_at": BASE.isoformat(), "session": "feat-tmq#27", "model": "k3.1-pro", "worktree": "/root/wt-tmq-27"},
        {
            "created_at": (BASE - timedelta(hours=3)).isoformat(),
            "session": "review-tmq#27",
            "model": "k3.1-pro",
            "worktree": "/root/projects/tmq",
        },
        {"created_at": (BASE - timedelta(hours=5)).isoformat(), "session": "fix-tmq#27", "model": "k3.1-pro"},
    ]
    with mock.patch.object(prior.events, "dispatch_history", return_value=rows):
        attempts = prior.resolve_attempts(
            repo="tmq",
            issue=27,
            gh_slug="bogocat/tmq",
            cwd="/root/wt-tmq-27",
            sessions_root=sessions_root,
            evidence_root=tmp_path / "evidence",
        )
    assert [a.transcript for a in attempts] == [tra, trc, None], (
        "each row must be paired with the transcript from its own checkout / nearest dispatch time"
    )


def test_resolve_attempts_does_not_share_a_transcript_between_rows(tmp_path):
    """Two rows, one transcript: the nearest row claims it, the other gets None."""
    sessions_root = tmp_path / "sessions"
    tra = _write_transcript(_session_dir(sessions_root, "/root/wt-tmq-27"), BASE, _prompt_line("bogocat/tmq", 27))
    rows = [
        {"created_at": (BASE - timedelta(hours=8)).isoformat(), "session": "fix-tmq#27", "worktree": "/root/wt-tmq-27"},
        {"created_at": BASE.isoformat(), "session": "feat-tmq#27", "worktree": "/root/wt-tmq-27"},
    ]
    with mock.patch.object(prior.events, "dispatch_history", return_value=rows):
        attempts = prior.resolve_attempts(
            repo="tmq",
            issue=27,
            gh_slug="bogocat/tmq",
            cwd="/root/wt-tmq-27",
            sessions_root=sessions_root,
            evidence_root=tmp_path / "evidence",
        )
    # rows are processed newest first → the newer row is 8h away from the
    # transcript's start, the older row is also 8h away; only one may claim it.
    claimed = [a.transcript for a in attempts]
    assert tra in claimed
    assert claimed.count(tra) == 1, "a transcript must never be attributed to two attempts"


def test_collect_block_renders_pointer_not_transcript(tmp_path):
    sessions_root, evidence_root = _fixture_trail(tmp_path)
    rows = [
        {
            "created_at": "2026-12-16T13:37:05+00:00",
            "session": "feat-tmq#27",
            "model": "k3.1-pro",
            "worktree": "/root/wt-tmq-27",
        }
    ]
    with (
        mock.patch.object(prior.events, "dispatch_history", return_value=rows),
        mock.patch.object(
            prior, "worktree_state", return_value="2 commit(s) ahead of origin/main:\n  abc1234 half done"
        ),
    ):
        block = prior.collect_block(
            repo="tmq",
            issue=27,
            gh_slug="bogocat/tmq",
            cwd="/root/wt-tmq-27",
            sessions_root=sessions_root,
            evidence_root=evidence_root,
        )
    assert "## Prior attempts on this ticket" in block
    assert "feat-tmq#27" in block
    assert "2026-12-16 13:37 UTC" in block
    assert "k3.1-pro" in block
    assert "--root-wt-tmq-27--" in block
    assert "lines," in block
    assert "MB)" in block
    assert "ac1-command-transcript.txt" in block
    assert "2 commit(s) ahead of origin/main" in block
    assert "jq -r" in block, "block must carry a concrete read recipe"
    assert block.rstrip().endswith("---")


def test_collect_block_inlines_no_transcript_body(tmp_path):
    sessions_root = tmp_path / "sessions"
    body = _prompt_line("bogocat/tmq", 27) + json.dumps(
        {"type": "message", "message": {"role": "assistant", "content": "SECRET-TRANSCRIPT-BODY"}}
    )
    _write_transcript(_session_dir(sessions_root, "/root/wt-tmq-27"), BASE, body)
    rows = [{"created_at": BASE.isoformat(), "session": "feat-tmq#27", "model": "k3.1-pro"}]
    with (
        mock.patch.object(prior.events, "dispatch_history", return_value=rows),
        mock.patch.object(prior, "worktree_state", return_value=""),
    ):
        block = prior.collect_block(
            repo="tmq",
            issue=27,
            gh_slug="bogocat/tmq",
            cwd="/root/wt-tmq-27",
            sessions_root=sessions_root,
            evidence_root=tmp_path / "evidence",
        )
    assert "SECRET-TRANSCRIPT-BODY" not in block, "transcript body must never be inlined"


def test_collect_block_omits_missing_transcript_and_evidence(tmp_path):
    rows = [{"created_at": "2026-12-16T13:37:05+00:00", "session": "feat-tmq#27", "model": "k3.1-pro"}]
    with (
        mock.patch.object(prior.events, "dispatch_history", return_value=rows),
        mock.patch.object(prior, "worktree_state", return_value=""),
    ):
        block = prior.collect_block(
            repo="tmq",
            issue=27,
            gh_slug="bogocat/tmq",
            cwd="/root/wt-tmq-27",
            sessions_root=tmp_path / "empty-sessions",
            evidence_root=tmp_path / "empty-evidence",
        )
    assert "transcript: none found" in block
    assert "evidence:" not in block


def test_collect_block_marks_shared_checkout_and_cross_checkout_rows(tmp_path):
    sessions_root = tmp_path / "sessions"
    _write_transcript(_session_dir(sessions_root, "/root/wt-tmq-27"), BASE, _prompt_line("bogocat/tmq", 27))
    rows = [
        {
            "created_at": BASE.isoformat(),
            "session": "review-tmq#27",
            "model": "k3.1-pro",
            "worktree": "/root/wt-tmq-27",
        }
    ]
    with (
        mock.patch.object(prior.events, "dispatch_history", return_value=rows),
        mock.patch.object(prior, "worktree_state", return_value=" M src/tmq/prior.py"),
    ):
        shared = prior.collect_block(
            repo="tmq",
            issue=27,
            gh_slug="bogocat/tmq",
            cwd="/root/projects/tmq",
            shared_checkout=True,
            sessions_root=sessions_root,
            evidence_root=tmp_path / "evidence",
        )
    assert "Checkout state (shared main checkout" in shared
    assert "different from this dispatch's cwd" in shared


def test_collect_block_titles_per_ticket_worktree(tmp_path):
    sessions_root, evidence_root = _fixture_trail(tmp_path)
    rows = [{"created_at": BASE.isoformat(), "session": "feat-tmq#27", "model": "k3.1-pro"}]
    with (
        mock.patch.object(prior.events, "dispatch_history", return_value=rows),
        mock.patch.object(prior, "worktree_state", return_value=" M x"),
    ):
        block = prior.collect_block(
            repo="tmq",
            issue=27,
            gh_slug="bogocat/tmq",
            cwd="/root/wt-tmq-27",
            shared_checkout=False,
            sessions_root=sessions_root,
            evidence_root=evidence_root,
        )
    assert "Worktree state (this checkout):" in block
    assert "shared main checkout" not in block


def test_collect_block_is_best_effort_on_lookup_failure(tmp_path):
    with (
        mock.patch.object(prior.events, "dispatch_history", side_effect=RuntimeError("db down")),
        mock.patch.object(prior.events, "warn") as mock_warn,
    ):
        block = prior.collect_block(repo="tmq", issue=27, gh_slug="bogocat/tmq", cwd="/root/wt-tmq-27", dsn="")
    assert block == "", "a history lookup failure must not break the dispatch"
    assert "prior-attempt lookup failed" in mock_warn.call_args[0][0]


def test_collect_block_survives_worktree_state_failure(tmp_path):
    sessions_root, evidence_root = _fixture_trail(tmp_path)
    rows = [{"created_at": BASE.isoformat(), "session": "feat-tmq#27", "model": "k3.1-pro"}]
    with (
        mock.patch.object(prior.events, "dispatch_history", return_value=rows),
        mock.patch.object(prior, "worktree_state", side_effect=OSError("no git")),
    ):
        block = prior.collect_block(
            repo="tmq",
            issue=27,
            gh_slug="bogocat/tmq",
            cwd="/root/wt-tmq-27",
            sessions_root=sessions_root,
            evidence_root=evidence_root,
        )
    assert "## Prior attempts on this ticket" in block, "a checkout-state failure must not drop the pointers"
    assert "Worktree state" not in block
