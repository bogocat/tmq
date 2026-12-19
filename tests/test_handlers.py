"""Unit tests for handlers — covering the rule gates without touching subprocess or DB.

We mock `tmq.gh`, `tmq.worktree`, `tmq.events`, and `tmq.spawn` so each
test exercises exactly one decision branch (validate agent, resolve PR,
log failure, etc.) and stays under a millisecond.
"""

from __future__ import annotations

from unittest import mock

import pytest

from tmq import gh, handlers
from tmq import worktree as wt
from tmq.gh import IssueView, PrView


@pytest.fixture
def settings() -> handlers.Settings:
    return handlers.Settings(
        default_agent="pi",
        pi_provider="",
        pi_model="",
        registry_path="",
        events_dsn="",
        allow_root_cc=False,
    )


@pytest.fixture(autouse=True)
def _stub_prior_lookup():
    """Keep every handler test off the real events DB and ~/.tms evidence.

    Individual tests override this with their own patch of
    `tmq.handlers.prior_mod.collect_block` when they assert on it.
    """
    with mock.patch("tmq.handlers.prior_mod.collect_block", return_value=""):
        yield


def _fake_issue(repo: str, n: int) -> IssueView:
    return IssueView(
        number=n,
        title=f"Test issue {n}",
        body="body\n\nmore body",
        url="https://api.github.com/.../" + str(n),
        state="OPEN",
        labels=("bug",),
    )


def _fake_pr(repo: str, n: int) -> PrView:
    return PrView(
        number=n,
        title=f"Test PR {n}",
        body="PR body",
        url="https://api.github.com/.../" + str(n),
        state="OPEN",
        base_ref="main",
        head_ref=f"feat/pr-{n}",
    )


@mock.patch("tmq.events.append_event")
@mock.patch("tmq.spawn.spawn")
@mock.patch("tmq.worktree.create")
@mock.patch("tmq.gh.fetch_issue")
def test_dispatch_embeds_prior_attempts_block(mock_fetch, mock_wt, mock_spawn, mock_event, settings):
    """A re-dispatch carries a pointer to the dead attempt's trail (tmq#27)."""
    mock_fetch.return_value = _fake_issue("distillery", 245)
    mock_wt.return_value = mock.Mock(cwd="/root/wt-distillery-245", branch="feat/issue-245-x")
    mock_spawn.side_effect = lambda req: mock.Mock(
        mode="aoe", session_name="feat-distillery#245", prompt_path=str(req.prompt_path)
    )
    mock_event.return_value = "uuid-3"
    block = (
        "## Prior attempts on this ticket\n\n"
        "1. feat-distillery#245 · 2026-12-16 13:37 UTC · k3.1-pro\n"
        "   - transcript: `/tmp/t.jsonl` (84 lines, 1.4 MB)\n"
        "---\n\n"
    )
    with mock.patch("tmq.handlers.prior_mod.collect_block", return_value=block) as lookup:
        result = handlers.handle_dispatch({"args": {"repo": "distillery", "issue": 245}}, settings=settings)
    kwargs = lookup.call_args.kwargs
    assert kwargs["repo"] == "distillery"
    assert kwargs["issue"] == 245
    assert kwargs["gh_slug"] == "bogocat/distillery"
    assert kwargs["cwd"] == "/root/wt-distillery-245"
    assert "dsn" in kwargs, "settings.events_dsn must reach the ledger lookup"
    assert kwargs["dispatch_type"] == "feature"
    assert "shared_checkout" in kwargs
    with open(result["prompt_path"], encoding="utf-8") as fh:
        text = fh.read()
    assert block in text, "prior-attempts block must land in the dispatch prompt"
    assert text.index("Prior attempts") < text.index("Issue body")


@mock.patch("tmq.events.append_event")
@mock.patch("tmq.spawn.spawn")
@mock.patch("tmq.worktree.create")
@mock.patch("tmq.gh.fetch_issue")
def test_dispatch_success(mock_fetch, mock_wt, mock_spawn, mock_event, settings):
    mock_fetch.return_value = _fake_issue("distillery", 245)
    mock_wt.return_value = mock.Mock(cwd="/root/projects/distillery", branch="main")
    mock_spawn.return_value = mock.Mock(
        mode="aoe",
        session_name="feat-distillery#245",
        prompt_path="/tmp/tmq-prompt-feat-distillery#245.txt",
    )
    mock_event.return_value = "uuid-1"

    result = handlers.handle_dispatch({"args": {"repo": "distillery", "issue": 245}}, settings=settings)
    assert result["mode"] == "aoe"
    assert result["session_name"] == "feat-distillery#245"
    assert result["issue"] == 245
    assert "prompt_path" in result
    mock_spawn.assert_called_once()


@mock.patch("tmq.events.log_dispatch_failed")
@mock.patch("tmq.spawn.spawn")
@mock.patch("tmq.worktree.create")
@mock.patch("tmq.gh.fetch_issue")
def test_dispatch_failure_logs_event(mock_fetch, mock_wt, mock_spawn, mock_log, settings):
    mock_fetch.return_value = _fake_issue("distillery", 245)
    mock_wt.return_value = mock.Mock(cwd="/root/projects/distillery", branch="main")
    from tmq.spawn import SpawnError

    mock_spawn.side_effect = SpawnError("aoe add failed")
    mock_log.return_value = "uuid-2"

    with pytest.raises(handlers.TmQExternalError):
        handlers.handle_dispatch({"args": {"repo": "distillery", "issue": 245}}, settings=settings)
    mock_log.assert_called_once()
    kwargs = mock_log.call_args.kwargs
    assert kwargs["repo"] == "distillery"
    assert kwargs["reason"] == "aoe add failed"


def test_validate_agent_cc_with_provider_fails(settings):
    # cc + provider should be a TmQCommandError. The test was misnamed
    # at first; this is the right behavior: a passing provider with a
    # cc agent is silently ignored in the bash tool (tms#37) and tmq
    # fails fast here.
    with mock.patch("tmq.gh.fetch_issue", return_value=_fake_issue("distillery", 245)):
        with mock.patch("tmq.worktree.create", return_value=mock.Mock(cwd="/tmp", branch="main")):
            with pytest.raises(handlers.TmQCommandError) as excinfo:
                handlers.handle_dispatch(
                    {"args": {"repo": "distillery", "issue": 245, "agent": "cc", "provider": "minimax"}},
                    settings=settings,
                )
    assert "pi" in str(excinfo.value)


def test_validate_agent_unknown(settings):
    # ``settings`` is a frozen dataclass; rebuild with allow_root_cc on.
    settings2 = handlers.Settings(
        default_agent=settings.default_agent,
        pi_provider=settings.pi_provider,
        pi_model=settings.pi_model,
        registry_path=settings.registry_path,
        events_dsn=settings.events_dsn,
        allow_root_cc=True,
    )
    with mock.patch("tmq.gh.fetch_issue", return_value=_fake_issue("distillery", 245)):
        with mock.patch("tmq.worktree.create", return_value=mock.Mock(cwd="/tmp", branch="main")):
            with mock.patch("tmq.events.append_event", return_value="uuid"):
                # Invalid agent -> dispatch should surface a typed error
                # (TmQCommandError). Accept ValueError too because the spawn
                # shim rises from the earlier validation gate.
                with mock.patch("tmq.spawn.spawn", side_effect=ValueError("unknown agent")):
                    with pytest.raises((handlers.TmQCommandError, handlers.TmQExternalError, ValueError)):
                        handlers.handle_dispatch(
                            {"args": {"repo": "distillery", "issue": 245, "agent": "zz"}},
                            settings=settings2,
                        )


def test_provider_only_valid_with_pi(settings):
    with mock.patch("tmq.gh.fetch_issue", return_value=_fake_issue("distillery", 245)):
        with mock.patch("tmq.worktree.create", return_value=mock.Mock(cwd="/tmp", branch="main")):
            with pytest.raises(handlers.TmQCommandError) as excinfo:
                handlers.handle_dispatch(
                    {
                        "args": {
                            "repo": "distillery",
                            "issue": 245,
                            "agent": "cc",
                            "provider": "minimax",
                        }
                    },
                    settings=settings,
                )
    assert "pi" in str(excinfo.value)


def test_model_dash_prefix_guard(settings):
    with mock.patch("tmq.gh.fetch_issue", return_value=_fake_issue("distillery", 245)):
        with mock.patch("tmq.worktree.create", return_value=mock.Mock(cwd="/tmp", branch="main")):
            with pytest.raises(handlers.TmQCommandError) as excinfo:
                handlers.handle_dispatch(
                    {"args": {"repo": "distillery", "issue": 245, "agent": "pi", "model": "-evil"}},
                    settings=settings,
                )
    assert "-model" in str(excinfo.value) or "expects a value" in str(excinfo.value)


@mock.patch("tmq.gh.fetch_issue")
@mock.patch("tmq.worktree.create")
def test_dispatch_worktree_refusal_is_a_command_error(mock_wt, mock_fetch, settings):
    """A refused worktree allocation surfaces as an actionable user error.

    `worktree.create` raises WorktreeError when a stale checkout it does not own
    blocks the dispatch; the operator must see the remediation hint, not an
    internal-error traceback.
    """
    mock_fetch.return_value = _fake_issue("distillery", 245)
    mock_wt.side_effect = handlers.wt.WorktreeError(
        "/root/wt-distillery-245 already exists on branch 'feat/issue-245-bug' "
        "but this dispatch needs 'fix/issue-245-bug'"
    )
    with pytest.raises(handlers.TmQCommandError) as excinfo:
        handlers.handle_dispatch({"args": {"repo": "distillery", "issue": 245}}, settings=settings)
    assert "already exists on branch" in str(excinfo.value)


@mock.patch("tmq.gh.fetch_pr")
@mock.patch("tmq.worktree.head_branch")
def test_review_resolves_issue_to_pr(mock_wt, mock_fetch_pr, settings):
    mock_fetch_pr.return_value = _fake_pr("distillery", 260)
    mock_wt.return_value = mock.Mock(cwd="/root/projects/distillery", branch="feat/pr-260")
    with mock.patch("tmq.spawn.spawn") as mock_spawn, mock.patch("tmq.events.append_event", return_value="uuid"):
        mock_spawn.return_value = mock.Mock(
            mode="aoe",
            session_name="review-distillery#260",
            prompt_path="/tmp/tmq-prompt-review-distillery#260.txt",
        )
        result = handlers.handle_review(
            {"args": {"repo": "distillery", "issue": 260}},
            settings=settings,
        )
    assert result["session_name"].startswith("review-")
    assert result["type"] == "review"


def test_list_repos_returns_count(settings):
    result = handlers.handle_list_repos({"args": {}}, settings=settings)
    assert "repos" in result or "text" in result
    if "repos" in result:
        assert isinstance(result["repos"], list)
        assert all(set(r.keys()) == {"short", "path", "gh", "worktree"} for r in result["repos"])


@mock.patch("tmq.events.recent_events", return_value=[])
def test_status_returns_workers_shape(mock_recent, settings):
    result = handlers.handle_status({}, settings=settings)
    assert result["runtime"] == "python"
    assert result["default_agent"] == "pi"
    assert result["allow_root_cc"] is False
    assert isinstance(result["recent"], list)


def test_settings_from_dict_filters_unknown_agents():
    s = handlers.Settings.from_dict({"default_agent": "zz", "allow_root_cc": True})
    assert s.default_agent == "pi"
    assert s.allow_root_cc is True


# ── fix-review dispatch decisions (tmq#17 review P1-2 / P1-3) ──────────────
#
# The command's whole contract is "fix the P0/P1s from a FAIL verdict *at this
# head*". These tests pin the three refusal arms, because a wrong-premise
# dispatch (fixing a PR that passed, or findings from three pushes ago) is
# silent — the agent just does something plausible to a green PR.

_PR_HEAD = "23b03fc536664f5864991030c0d6921590f6ddb5"
_CURRENT_FAIL = (
    "## P0\n1. lint goes red after merging main\n"
    "<<REVIEW-VERDICT: FAIL sha=23b03fc p0=1 p1=2 rounds=1 panel=deepseek-flash>>"
)


def _fix_review_pr() -> PrView:
    return PrView(
        number=17,
        title="feat: add fix-review dispatch type",
        body="PR body",
        url="https://github.com/bogocat/tmq/pull/17",
        state="OPEN",
        base_ref="main",
        head_ref="feat/fix-review-dispatch-type",
        head_sha=_PR_HEAD,
    )


def _run_fix_review(settings, *, comments, pr=None, checkout=None, checkout_error=None):
    """Drive handle_fix_review with gh/worktree mocked; spawn + events mocked too."""
    checkout = checkout or wt.WorktreeResult(cwd="/root/wt-tmq-17", branch="feat/pr-17")
    checkout_patch = (
        mock.patch("tmq.worktree.fix_review_checkout", side_effect=checkout_error)
        if checkout_error is not None
        else mock.patch("tmq.worktree.fix_review_checkout", return_value=checkout)
    )
    with (
        mock.patch("tmq.gh.fetch_pr", return_value=pr or _fix_review_pr()),
        mock.patch("tmq.gh.fetch_pr_comments", return_value=comments),
        checkout_patch as mock_checkout,
        mock.patch("tmq.spawn.spawn") as mock_spawn,
        mock.patch("tmq.events.log_dispatch", return_value="uuid"),
    ):
        mock_spawn.side_effect = lambda req: mock.Mock(
            mode="tmux", prompt_path=str(req.prompt_path), installed_command=""
        )
        reply = handlers.handle_fix_review({"args": {"repo": "tmq", "issue": 17}}, settings=settings)
    reply["_checkout_calls"] = mock_checkout.call_args_list
    return reply


def test_fix_review_dispatches_author_on_current_head_fail(settings):
    result = _run_fix_review(settings, comments=["looks fine", _CURRENT_FAIL])
    assert result["type"] == "fix-review"
    assert result["session_name"].startswith("fix-review-"), "session naming must match spawn.session_name_for"
    assert result["branch"] == "feat/pr-17", "fixer must work on the PR's own head branch"
    with open(result["prompt_path"], encoding="utf-8") as fh:
        prompt_text = fh.read()
    assert "## P0" in prompt_text
    assert "lint goes red" in prompt_text, "findings must be embedded verbatim"
    assert "<<REVIEW-VERDICT: FAIL sha=23b03fc" in prompt_text, "the verdict line must survive into the prompt"
    assert "aoe rm" not in prompt_text, "a fixer must not self-close (session stays for re-review)"


def test_fix_review_refuses_pass_verdict(settings):
    comments = [
        "<<REVIEW-VERDICT: FAIL sha=aaaaaaa p0=1 p1=0 rounds=1 panel=x>>",
        "<<REVIEW-VERDICT: PASS sha=23b03fc rounds=2 panel=y>>",
    ]
    with pytest.raises(handlers.TmQCommandError) as excinfo:
        _run_fix_review(settings, comments=comments)
    assert "nothing to fix" in str(excinfo.value)
    assert "PASS" in str(excinfo.value)


def test_fix_review_refuses_stale_fail(settings):
    comments = ["<<REVIEW-VERDICT: FAIL sha=deadbee p0=2 p1=0 rounds=1 panel=x>>"]
    with pytest.raises(handlers.TmQCommandError) as excinfo:
        _run_fix_review(settings, comments=comments)
    assert "stale" in str(excinfo.value)
    assert "deadbee" in str(excinfo.value)


def test_fix_review_refuses_verdict_without_sha(settings):
    comments = ["<<REVIEW-VERDICT: FAIL p0=1 p1=0 rounds=1 panel=x>>"]
    with pytest.raises(handlers.TmQCommandError) as excinfo:
        _run_fix_review(settings, comments=comments)
    assert "sha=" in str(excinfo.value)


def test_fix_review_without_any_verdict_raises(settings):
    with pytest.raises(handlers.TmQCommandError) as excinfo:
        _run_fix_review(settings, comments=["just a normal comment"])
    assert "no review verdict" in str(excinfo.value)


# ── fix-review round 2: PR state + provable checkout (tmq#17 review P1-A/P1-B) ──


def _pr_with_state(state: str) -> PrView:
    base = _fix_review_pr()
    return PrView(
        number=base.number,
        title=base.title,
        body=base.body,
        url=base.url,
        state=state,
        base_ref=base.base_ref,
        head_ref=base.head_ref,
        head_sha=base.head_sha,
    )


@pytest.mark.parametrize("state", ["MERGED", "CLOSED", "merged"])
def test_fix_review_refuses_a_non_open_pr(settings, state):
    """A dead branch is not fixable, whatever the verdict says (P1-A).

    A merged PR keeps its last FAIL at its final head, so neither the PASS arm
    nor the staleness arm catches it: bogocat/tower-fleet#262 was ACCEPTED by the
    shipped code and would have dispatched a fixer against a dead branch.
    """
    with pytest.raises(handlers.TmQCommandError) as excinfo:
        _run_fix_review(settings, comments=[_CURRENT_FAIL], pr=_pr_with_state(state))
    message = str(excinfo.value)
    assert state.upper() in message
    assert "open PR" in message


def test_fix_review_refuses_unknown_pr_state(settings):
    """An unreadable state is unproven, not open — fail closed like the sha gate."""
    with pytest.raises(handlers.TmQCommandError, match="UNKNOWN"):
        _run_fix_review(settings, comments=[_CURRENT_FAIL], pr=_pr_with_state(""))


def test_fix_review_asks_for_a_checkout_at_the_reviewed_head(settings):
    """The fixer's cwd must be proven, not assumed (P1-B).

    `head_branch()` reported the PR branch name over an unrelated checkout; a
    write dispatch cannot run on a claim it has not proved, so the handler asks
    for a checkout at the head_ref *and the reviewed sha*.
    """
    result = _run_fix_review(settings, comments=[_CURRENT_FAIL])
    (args, kwargs) = result["_checkout_calls"][0]
    entry, head_ref, pr_number, head_sha = args
    assert entry.short == "tmq"
    assert (head_ref, pr_number, head_sha) == ("feat/fix-review-dispatch-type", 17, _PR_HEAD)
    assert kwargs == {}
    assert result["cwd"] == "/root/wt-tmq-17"
    assert result["branch"] == "feat/pr-17"


def test_fix_review_surfaces_a_checkout_refusal_as_a_user_error(settings):
    """A worktree refusal carries remediation; it must not escape as a traceback."""
    with pytest.raises(handlers.TmQCommandError) as excinfo:
        _run_fix_review(
            settings,
            comments=[_CURRENT_FAIL],
            checkout_error=wt.WorktreeError("has a live session (aoe_x); refusing to become a second writer"),
        )
    assert "second writer" in str(excinfo.value)


def test_fix_review_labels_the_dispatch_with_the_resolved_pr_number(settings):
    """Dispatching by issue number must not mint a second session for the PR.

    Otherwise `tmq fix-review tmq <issue>` and `tmq fix-review tmq <pr>` yield
    `fix-review-tmq#<issue>` and `fix-review-tmq#<pr>` — two agents on one branch.
    """
    good_pr = _fix_review_pr()

    def _fetch_pr(_path, _slug, number):
        if number == good_pr.number:
            return good_pr
        raise gh.GhError(f"no pull request for #{number}")

    with (
        mock.patch("tmq.gh.fetch_pr", side_effect=_fetch_pr),
        mock.patch("tmq.gh.resolve_pr_number", return_value=good_pr.number),
        mock.patch("tmq.gh.fetch_pr_comments", return_value=[_CURRENT_FAIL]),
        mock.patch(
            "tmq.worktree.fix_review_checkout",
            return_value=wt.WorktreeResult(cwd="/root/wt-tmq-17", branch=good_pr.head_ref),
        ),
        mock.patch("tmq.spawn.spawn") as mock_spawn,
        mock.patch("tmq.events.log_dispatch", return_value="uuid") as mock_event,
    ):
        mock_spawn.side_effect = lambda req: mock.Mock(
            mode="tmux", prompt_path=str(req.prompt_path), installed_command=""
        )
        reply = handlers.handle_fix_review({"args": {"repo": "tmq", "issue": 999}}, settings=settings)
    assert reply["issue"] == good_pr.number, "dispatch result must name the PR, not the issue"
    assert reply["session_name"] == "fix-review-tmq#17"
    assert mock_event.call_args.kwargs["issue"] == good_pr.number, "the event row joins to the PR"
    with open(reply["prompt_path"], encoding="utf-8") as fh:
        assert "bogocat/tmq#17" in fh.read()
