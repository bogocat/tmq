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
