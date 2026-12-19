"""Tests for tmq.prior — prior-attempt discovery + pointer block (tmq#27).

The invariants that matter:

- the session dir is pi's own slug (a wrong slug silently finds nothing);
- transcripts are attributed by the ``Issue: <gh>#<n>`` prompt header, not by
  recency — fix/chore dispatches share the main-checkout session dir with
  every other ticket in that repo;
- the rendered block carries pointers (path, stats, evidence names, worktree
  state), never transcript body;
- the whole lookup is best-effort: DB/fs failures return "" and never raise.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from unittest import mock

from tmq import prior


def _prompt_line(gh_slug: str, number: int) -> str:
    """One transcript line carrying the dispatch prompt's issue header."""
    return (
        json.dumps(
            {
                "type": "message",
                "message": {
                    "role": "user",
                    "content": (
                        '<file name="/tmp/tmq-prompt-x.txt">\n'
                        "You are a dispatched coding agent.\n\n"
                        f"Issue: {gh_slug}#{number}\n"
                    ),
                },
            }
        )
        + "\n"
    )


def _write_transcript(directory: Path, name: str, body: str, mtime: float) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_text(body, encoding="utf-8")
    os.utime(path, (mtime, mtime))
    return path


def test_short_time_labels_utc_only_for_zero_offset():
    assert prior._short_time("2026-12-16T13:37:05+00:00") == "2026-12-16 13:37 UTC"
    assert prior._short_time("2026-12-16T13:37:05Z") == "2026-12-16 13:37 UTC"
    assert prior._short_time("2026-12-16T13:37:05-05:00") == "2026-12-16 13:37"
    assert prior._short_time("") == ""


def test_session_dir_slug_matches_pi_layout():
    """`--${cwd.lstrip('/').replace('/','-')}--` — the layout pi writes."""
    assert prior.session_dir_for("/root/wt-home-portal-quota", sessions_root=Path("/tmp/s")) == Path(
        "/tmp/s/--root-wt-home-portal-quota--"
    )


def test_matching_transcripts_attributes_only_this_ticket(tmp_path):
    """A shared checkout dir holds other tickets' transcripts; never adopt them."""
    cwd = "/root/projects/distillery"
    directory = tmp_path / "--root-projects-distillery--"
    ours = _write_transcript(directory, "ours.jsonl", _prompt_line("bogocat/distillery", 27), mtime=1_700_000_000)
    other = _write_transcript(directory, "other.jsonl", _prompt_line("bogocat/distillery", 270), mtime=1_700_000_100)
    _write_transcript(directory, "unrelated.jsonl", _prompt_line("bogocat/distillery", 9), mtime=1_700_000_200)

    found = prior.matching_transcripts(cwd, "bogocat/distillery", 27, sessions_root=tmp_path)
    assert found == [ours], "must pick our transcript and not the newer #270 / #9 neighbours"
    assert other not in found


def test_matching_transcripts_newest_first(tmp_path):
    cwd = "/root/wt-tmq-27"
    directory = tmp_path / "--root-wt-tmq-27--"
    older = _write_transcript(directory, "a.jsonl", _prompt_line("bogocat/tmq", 27), mtime=1_700_000_000)
    newer = _write_transcript(directory, "b.jsonl", _prompt_line("bogocat/tmq", 27), mtime=1_700_000_500)
    found = prior.matching_transcripts(cwd, "bogocat/tmq", 27, sessions_root=tmp_path)
    assert found == [newer, older]


def test_matching_transcripts_missing_dir_is_empty(tmp_path):
    assert prior.matching_transcripts("/root/nope", "bogocat/tmq", 1, sessions_root=tmp_path) == []


def test_worktree_state_reports_ahead_commits_and_changes():
    def fake_git(_cwd, argv):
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
        return "0" if argv[:2] == ["rev-list", "--count"] else ""

    with mock.patch.object(prior, "_git", side_effect=fake_git):
        assert prior.worktree_state("/root/wt-tmq-27") == ""


def _fixture_trail(tmp_path: Path) -> tuple[Path, Path]:
    sessions_root = tmp_path / "sessions"
    _write_transcript(
        sessions_root / "--root-wt-tmq-27--",
        "t1.jsonl",
        _prompt_line("bogocat/tmq", 27)
        + json.dumps({"type": "message", "message": {"role": "assistant", "content": "SECRET-TRANSCRIPT-BODY"}}),
        mtime=1_700_000_000,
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


def test_collect_block_renders_pointer_not_transcript(tmp_path):
    sessions_root, evidence_root = _fixture_trail(tmp_path)
    rows = [
        {
            "created_at": "2026-12-16T13:37:05+00:00",
            "session": "feat-tmq#27",
            "model": "k3.1-pro",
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
    assert "t1.jsonl" in block
    assert "lines," in block
    assert "MB)" in block
    assert "ac1-command-transcript.txt" in block
    assert "2 commit(s) ahead of origin/main" in block
    assert "jq -r" in block, "block must carry a concrete read recipe"
    assert "SECRET-TRANSCRIPT-BODY" not in block, "transcript body must never be inlined"
    assert block.rstrip().endswith("---")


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
    assert "transcript: none found for this checkout" in block
    assert "evidence:" not in block


def test_collect_block_is_best_effort_on_lookup_failure(tmp_path):
    with (
        mock.patch.object(prior.events, "dispatch_history", side_effect=RuntimeError("db down")),
        mock.patch.object(prior.events, "warn") as mock_warn,
    ):
        block = prior.collect_block(repo="tmq", issue=27, gh_slug="bogocat/tmq", cwd="/root/wt-tmq-27", dsn="")
    assert block == "", "a history lookup failure must not break the dispatch"
    assert "prior-attempt lookup failed" in mock_warn.call_args[0][0]
