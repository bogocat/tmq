"""Tests for the `gh` JSON wrapper.

We don't shell out for real here -- we drive `subprocess.run` via
`unittest.mock.patch` and verify the argv we send to `gh`, the JSON we
parse, and the error paths.
"""

from __future__ import annotations

import json
from unittest import mock

import pytest

from tmq import gh


def _completed(stdout: str = "", stderr: str = "", rc: int = 0):
    m = mock.Mock()
    m.stdout = stdout
    m.stderr = stderr
    m.returncode = rc
    return m


def test_gh_invokes_issue_view_with_correct_args():
    payload = json.dumps(
        {
            "number": 245,
            "title": "Rebase the tooling",
            "body": "long body",
            "url": "https://api.github.com/.../245",
            "state": "OPEN",
            "labels": [{"name": "bug"}],
        }
    )
    with mock.patch("subprocess.run", return_value=_completed(payload, rc=0)) as p:
        view = gh.fetch_issue("/tmp", "bogocat/distillery", 245)
    cmd = p.call_args.args[0]
    assert cmd[0] == "gh"
    assert "issue" in cmd
    assert "view" in cmd
    assert "245" in cmd
    assert view.number == 245
    assert view.title == "Rebase the tooling"
    assert view.labels == ("bug",)


def test_fetch_pr_returns_pr_view():
    payload = json.dumps(
        {
            "number": 260,
            "title": "Rebase the tooling",
            "body": "PR body",
            "url": "https://api.github.com/.../260",
            "state": "OPEN",
            "baseRefName": "main",
            "headRefName": "feat/rebase",
            "headRefOid": "abc1234deadbeefabc1234deadbeefabc12345",
        }
    )
    with mock.patch("subprocess.run", return_value=_completed(payload, rc=0)):
        pr = gh.fetch_pr("/tmp", "bogocat/distillery", 260)
    assert pr.number == 260
    assert pr.base_ref == "main"
    assert pr.head_ref == "feat/rebase"
    assert pr.head_sha == "abc1234deadbeefabc1234deadbeefabc12345"


def test_non_json_raises_gh_error():
    with mock.patch("subprocess.run", return_value=_completed("not json", rc=0)):
        with pytest.raises(gh.GhError) as excinfo:
            gh.fetch_issue("/tmp", "bogocat/distillery", 245)
    assert "non-JSON" in str(excinfo.value)


def test_nonzero_exit_raises_gh_error():
    with mock.patch("subprocess.run", return_value=_completed("", "Not Found", rc=1)):
        with pytest.raises(gh.GhError) as excinfo:
            gh.fetch_pr("/tmp", "bogocat/distillery", 999)
    assert "exited 1" in str(excinfo.value)
    assert "Not Found" in str(excinfo.value)


def test_gh_not_found_raises_helpful_error():

    with mock.patch("subprocess.run", side_effect=FileNotFoundError), pytest.raises(gh.GhError) as excinfo:
        gh.fetch_issue("/tmp", "bogocat/distillery", 245)
    assert "gh" in str(excinfo.value)


def test_slugify_lowercase_dashes():
    assert gh.slugify("Hello, World!") == "hello-world"
    assert gh.slugify("   ") == "x"


def test_latest_verdict_returns_result_sha_and_body():
    """The locator must return a *structured* verdict, not just the comment.

    Returning the body alone threw away the two fields the dispatcher needs to
    decide whether there is anything to fix (result) and whether the findings
    describe the current tree (sha) — tmq#17 review P1-2/P1-3.
    """
    comments = [
        "early comment, no verdict",
        "review round 1\n<<REVIEW-VERDICT: FAIL sha=aaaaaaa p0=1 p1=0 rounds=1 panel=x>>",
        "review round 2\n<<REVIEW-VERDICT: PASS sha=bbbbbbb rounds=2 panel=y>>",
    ]
    got = gh.latest_verdict(comments)
    assert got is not None
    assert got.result == "PASS", "the most recent verdict is the authoritative one"
    assert got.sha == "bbbbbbb"
    assert "PASS sha=bbbbbbb" in got.body


def test_latest_verdict_keeps_fail_and_sha():
    comments = ["<<REVIEW-VERDICT: FAIL sha=23b03fc p0=1 p1=2 rounds=1 panel=deepseek-flash>>"]
    got = gh.latest_verdict(comments)
    assert got is not None
    assert got.result == "FAIL"
    assert got.sha == "23b03fc"


def test_latest_verdict_none_when_absent():
    assert gh.latest_verdict(["no verdict here", "still nothing"]) is None
    assert gh.latest_verdict([]) is None


def test_latest_verdict_sha_missing_is_empty_not_crash():
    """A verdict line without sha= is malformed but must not explode the parser;
    the dispatcher refuses it with an actionable message instead."""
    got = gh.latest_verdict(["<<REVIEW-VERDICT: FAIL p0=1 p1=0>>"])
    assert got is not None
    assert got.result == "FAIL"
    assert got.sha == ""


def test_verdict_matches_head_accepts_short_sha():
    """The verdict contract allows a 7-char sha, so compare prefixes."""
    verdict = gh.Verdict(result="FAIL", sha="23b03fc", body="")
    assert verdict.matches_head("23b03fc536664f5864991030c0d6921590f6ddb5")
    assert verdict.matches_head("23b03fc")
    assert not verdict.matches_head("6b3b9cb8f0e4d1c2b3a4f5e6d7c8b9a0f1e2d3c4")
    assert not verdict.matches_head(""), "an unknown head can never be proven current"


def test_sha_matches_is_shared_with_the_checkout_proof():
    """One prefix rule, two callers: the verdict gate and the worktree proof.

    `worktree.fix_review_checkout` has to prove the checkout it hands the fixer
    is the commit the review read; if it re-implemented sha comparison the two
    gates could disagree about the same pair of shas (tmq#17 review round 2).
    """
    full = "da16cd5c08ad4838441cd98c922035078cfceb4c"
    assert gh.sha_matches(full, full)
    assert gh.sha_matches("da16cd5", full)
    assert gh.sha_matches(full, "da16cd5")
    assert not gh.sha_matches("da16cd5", "23b03fc536664f5864991030c0d6921590f6ddb5")
    assert not gh.sha_matches("", full), "an unknown sha can never be proven equal"
    assert not gh.sha_matches(full, "")


# ── comment thread + verdict-line selection (tmq#17 review round 2, P2) ────
#
# tmq must hold the same "latest verdict" as the verdict-gate workflow, because
# the gate is what decides a merge and tmq is what decides a fix dispatch. Two
# ways they drifted: the gate takes the LAST verdict line in the thread while
# tmq took the first line of the newest comment, and tmq read a single page of
# comments while the gate paginates.

_TEMPLATE_QUOTING_COMMENT = (
    "contract reminder:\n"
    "  <<REVIEW-VERDICT: PASS sha=aaaaaaa rounds=1 panel=x>>\n"
    "  <<REVIEW-VERDICT: FAIL sha=bbbbbbb p0=1 p1=0 rounds=1 panel=x>>\n"
)


def test_latest_verdict_takes_last_line_in_newest_comment():
    """`grep … | tail -1` semantics: the last verdict line wins.

    A comment that quotes the contract template (or an amended comment that
    keeps the old line) makes `search()` and the gate disagree; the gate is the
    authority, so take the last match.
    """
    got = gh.latest_verdict(["earlier", _TEMPLATE_QUOTING_COMMENT])
    assert got is not None
    assert got.result == "FAIL", "verdict-gate takes the last line; PASS here would diverge"
    assert got.sha == "bbbbbbb"


def test_fetch_pr_comments_reads_every_page():
    """`gh api --paginate` over the full thread, not one page of `pr view`.

    Long review threads (the FAIL-then-re-review loop this command exists for)
    are exactly where a single page drops the newest verdict.
    """
    page = "\n".join(
        [
            json.dumps("first comment"),
            json.dumps("second\nwith newlines"),
            json.dumps(""),
        ]
    )
    with mock.patch("subprocess.run", return_value=_completed(page, rc=0)) as p:
        bodies = gh.fetch_pr_comments("/tmp", "bogocat/tmq", 17)
    cmd = p.call_args.args[0]
    assert cmd[:2] == ["gh", "api"]
    assert "--paginate" in cmd, "a single page silently drops the newest verdict"
    assert "repos/bogocat/tmq/issues/17/comments?per_page=100" in cmd
    assert bodies == ["first comment", "second\nwith newlines"], "empty bodies are dropped, JSON is decoded"


def test_fetch_pr_comments_empty_thread():
    with mock.patch("subprocess.run", return_value=_completed("", rc=0)):
        assert gh.fetch_pr_comments("/tmp", "bogocat/tmq", 17) == []


def test_fetch_pr_comments_gh_failure_raises_gh_error():
    with mock.patch("subprocess.run", return_value=_completed("", "Not Found", rc=1)):
        with pytest.raises(gh.GhError) as excinfo:
            gh.fetch_pr_comments("/tmp", "bogocat/tmq", 17)
    assert "exited 1" in str(excinfo.value)
