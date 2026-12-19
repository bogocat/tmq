"""Tests for prompt construction — chunking policy, AC headers, marker contract."""

from __future__ import annotations

from tmq import prompt
from tmq.gh import IssueView


def _fake_issue(body: str = "Test body") -> IssueView:
    return IssueView(
        number=9,
        title="feat: plan-gate PR chunking",
        body=body,
        url="https://github.com/bogocat/tmq/issues/9",
        state="OPEN",
        labels=("enhancement",),
    )


def _prompt_input() -> prompt.PromptInput:
    return prompt.PromptInput(
        cwd="/root/wt-tmq-9",
        branch="feat/issue-9-plan-gate-pr-chunking",
        gh_slug="bogocat/tmq",
        number=9,
        issue_type="feature",
        title="feat: plan-gate PR chunking",
        tldr="Enforce PR chunking at the plan gate",
    )


def test_prompt_includes_chunking_policy():
    """The dispatch prompt must include the chunking policy directive."""
    pi = _prompt_input()
    issue = _fake_issue()
    output = prompt.build_issue_prompt(pi, issue)
    assert prompt.CHUNKING_POLICY in output, "prompt must include CHUNKING_POLICY constant"


def test_prompt_chunking_mentions_threshold():
    """The chunking clause must reference the 500-line threshold."""
    pi = _prompt_input()
    issue = _fake_issue()
    output = prompt.build_issue_prompt(pi, issue)
    assert "500" in output, "prompt must mention the 500-line threshold"


def test_prompt_chunking_mentions_stacked_pr_gotcha():
    """The chunking clause must warn about stacked-PR --delete-branch hazard."""
    pi = _prompt_input()
    issue = _fake_issue()
    output = prompt.build_issue_prompt(pi, issue)
    assert "delete-branch" in output.lower(), "prompt must mention the --delete-branch gotcha"


def test_prompt_structure_includes_marker_contract():
    """Existing invariant: the marker contract must still be present."""
    pi = _prompt_input()
    issue = _fake_issue()
    output = prompt.build_issue_prompt(pi, issue)
    assert prompt.AGENTS_MARKER_CONTRACT in output, "prompt must include AGENTS_MARKER_CONTRACT constant"


def test_prompt_structure_includes_ac_header():
    """Existing invariant: AC header must still be present."""
    pi = _prompt_input()
    issue = _fake_issue()
    output = prompt.build_issue_prompt(pi, issue)
    assert prompt.AC_HEADER in output, "prompt must include AC_HEADER constant"


def test_prompt_section_ordering():
    """Sections must appear in order: AC header < marker contract < chunking policy < issue body."""
    pi = _prompt_input()
    issue = _fake_issue()
    output = prompt.build_issue_prompt(pi, issue)
    ac_pos = output.index("Acceptance criteria")
    contract_pos = output.index("State contract")
    chunking_pos = output.index("Chunking policy")
    body_pos = output.index("Issue body")
    assert ac_pos < contract_pos < chunking_pos < body_pos, (
        f"section order wrong: AC={ac_pos} contract={contract_pos} chunking={chunking_pos} body={body_pos}"
    )


def test_pr_prompt_excludes_chunking_policy():
    """Chunking policy must NOT leak into PR review prompts."""
    from tmq.gh import PrView

    pi = _prompt_input()
    pr = PrView(
        number=10,
        title="Test PR",
        body="PR body",
        url="https://github.com/bogocat/tmq/pull/10",
        state="OPEN",
        base_ref="main",
        head_ref="feat/test",
    )
    output = prompt.build_pr_prompt(pi, pr, session_name="review-tmq#10")
    assert prompt.CHUNKING_POLICY not in output, "CHUNKING_POLICY must not leak into PR review prompts"


def test_pr_prompt_teaches_review_verdict_contract():
    """Review prompts must instruct the REVIEW-VERDICT comment line.

    The fleet poller (tms events scan-reviews) parses ONLY
    <<REVIEW-VERDICT: ...>> comment lines; review prompts taught only
    <<AGENT-STATE: ...>>, so reviewers posted AGENT-STATE / bare GitHub
    PR reviews and the poller waited forever — ~20 PRs sat with idle
    verdict-less reviewers for days (2026-07-30 → 2026-08-03).
    """
    from tmq.gh import PrView

    pr = PrView(
        number=10,
        title="Test PR",
        body="PR body",
        url="https://github.com/bogocat/tmq/pull/10",
        state="OPEN",
        base_ref="main",
        head_ref="feat/test",
    )
    output = prompt.build_pr_prompt(_prompt_input(), pr, session_name="review-tmq#10")
    assert "<<REVIEW-VERDICT: PASS sha=" in output
    assert "<<REVIEW-VERDICT: FAIL sha=" in output
    assert "gh pr comment" in output


def test_issue_prompt_excludes_verdict_contract():
    """The verdict contract is review-only; issue prompts must not see it."""
    output = prompt.build_issue_prompt(_prompt_input(), _fake_issue())
    assert "REVIEW-VERDICT" not in output


# ── tms#138: reviewer lifecycle — one marker per role + self-close ──


def _fake_pr():
    from tmq.gh import PrView

    return PrView(
        number=10,
        title="Test PR",
        body="PR body",
        url="https://github.com/bogocat/tmq/pull/10",
        state="OPEN",
        base_ref="main",
        head_ref="feat/test",
    )


def test_pr_prompt_excludes_agent_state_contract():
    """Review prompts must NOT carry the author state contract — reviewers
    were emitting MERGE-READY (an author-only signal) and idling forever."""
    output = prompt.build_pr_prompt(_prompt_input(), _fake_pr(), session_name="review-tmq#10")
    assert prompt.AGENTS_MARKER_CONTRACT not in output, (
        "AGENTS_MARKER_CONTRACT must not appear in review prompts (author-only)"
    )
    assert "<<AGENT-STATE: MERGE-READY>>" not in output, "review prompt must not teach the MERGE-READY marker"


def test_pr_prompt_forbids_agent_state_markers():
    """Review prompts must explicitly forbid AGENT-STATE and name
    MERGE-READY as never a reviewer's call."""
    output = prompt.build_pr_prompt(_prompt_input(), _fake_pr(), session_name="review-tmq#10")
    assert "Do NOT print <<AGENT-STATE" in output, "review prompt must forbid AGENT-STATE markers"
    assert "author-only" in output
    assert "MERGE-READY" in output


def test_pr_prompt_self_closes_after_verdict():
    """After the verdict comment is posted the reviewer must tear down its
    own session — aoe rm --purge with a tmux kill-session fallback,
    interpolating the real session name."""
    output = prompt.build_pr_prompt(_prompt_input(), _fake_pr(), session_name="review-tmq#10")
    assert 'aoe rm "review-tmq#10" --purge' in output, "review prompt lost the aoe rm --purge self-close step"
    assert 'tmux kill-session -t "review-tmq#10"' in output, "review prompt lost the tmux kill-session fallback"
    assert "--delete-worktree" not in output, "self-close must never delete a (possibly shared) worktree"


def test_issue_prompt_keeps_author_contract_and_no_lifecycle():
    """Author prompts keep the AGENT-STATE contract and never see the
    reviewer lifecycle section."""
    output = prompt.build_issue_prompt(_prompt_input(), _fake_issue())
    assert prompt.AGENTS_MARKER_CONTRACT in output
    assert "Reviewer lifecycle" not in output
    assert "aoe rm" not in output


def test_marker_contract_marked_author_only():
    """The state-contract text itself must say it is author-only, so a
    reviewer that sees it quoted elsewhere still knows not to use it."""
    assert "author" in prompt.AGENTS_MARKER_CONTRACT.lower(), (
        "AGENTS_MARKER_CONTRACT must state it applies to authors only"
    )


def test_marker_contract_names_every_author_dispatch_type():
    """The header must not contradict FIX_REVIEW_CONTRACT.

    FIX_REVIEW_CONTRACT sits immediately above this block and tells the fixer to
    print AGENT-STATE markers, while the header it introduces said the markers
    were for "feature/fix/chore" and that "review dispatches never print them" —
    a fix-review agent read both and had to pick (tmq#17 review round 2, P2).
    """
    header = prompt.AGENTS_MARKER_CONTRACT.split("Print exactly one", 1)[0]
    assert "fix-review" in header, "fix-review is an author dispatch and prints AGENT-STATE markers"
    assert "review" in header


def test_fix_review_prompt_includes_review_and_author_contract():
    from tmq.gh import PrView, Verdict

    pr = PrView(
        number=262,
        title="PgBouncer manifests",
        body="PR body text",
        url="https://github.com/bogocat/tower-fleet/pull/262",
        state="OPEN",
        base_ref="main",
        head_ref="feat/issue-261-pgbouncer",
        head_sha="abcdef1234567890abcdef1234567890abcdef12",
    )
    review = "## P0\n### 1. image tag 404\n<<REVIEW-VERDICT: FAIL sha=abcdef1 p0=7 p1=2 rounds=1 panel=claude-opus-5>>"
    verdict = Verdict(result="FAIL", sha="abcdef1", body=review)
    out = prompt.build_fix_review_prompt(_prompt_input(), pr, verdict, session_name="fix-review-tower-fleet#262")
    assert "Fix-review contract" in out
    assert review in out, "review body must be embedded verbatim"
    assert prompt.AGENTS_MARKER_CONTRACT in out, "fixer is the author and needs the marker contract"
    assert "PR body (for context)" in out
    assert "aoe rm" not in out, "fixer must NOT self-close (session stays alive for re-review)"


def test_fix_review_prompt_labels_findings_immediately():
    """The `## Review findings` header must directly label the findings fence.

    It used to trail FIX_REVIEW_CONTRACT, so the agent read the author marker
    contract and ~40 lines of instructions before the unlabelled findings —
    tmq#17 review P2.
    """
    from tmq.gh import PrView, Verdict

    pr = PrView(
        number=262,
        title="PgBouncer manifests",
        body="PR body text",
        url="https://github.com/bogocat/tower-fleet/pull/262",
        state="OPEN",
        base_ref="main",
        head_ref="feat/issue-261-pgbouncer",
        head_sha="abcdef1234567890abcdef1234567890abcdef12",
    )
    review = "## P0\n### 1. image tag 404"
    verdict = Verdict(result="FAIL", sha="abcdef1", body=review)
    out = prompt.build_fix_review_prompt(_prompt_input(), pr, verdict, session_name="fix-review-tower-fleet#262")
    header_idx = out.rindex("## Review findings")
    fence_idx = out.index("```markdown", header_idx)
    between = out[header_idx:fence_idx]
    assert "AGENTS_MARKER_CONTRACT" not in between
    assert "## State contract" not in between, "the findings header must not be orphaned by other sections"
    assert review in out[fence_idx:], "the findings body follows its header"


def test_prior_attempts_block_lands_before_issue_body():
    """tmq#27: the prior-attempts pointer precedes the body, not after it."""
    pi = _prompt_input()
    issue = _fake_issue()
    block = "## Prior attempts on this ticket\n\n1. feat-tmq#9 · 2026-12-16 13:37 UTC · k3.1-pro\n---\n\n"
    out = prompt.build_issue_prompt(pi, issue, prior_attempts=block)
    assert block in out
    assert out.index("Prior attempts") < out.index("Issue body")


def test_empty_prior_attempts_leaves_issue_prompt_unchanged():
    """No history must render exactly what it rendered before tmq#27."""
    pi = _prompt_input()
    issue = _fake_issue()
    baseline = prompt.build_issue_prompt(pi, issue)
    assert prompt.build_issue_prompt(pi, issue, prior_attempts="") == baseline
    assert "Prior attempts" not in baseline


def test_prior_attempts_block_lands_in_review_prompts_before_pr_body():
    from tmq.gh import PrView, Verdict

    pi = _prompt_input()
    block = "## Prior attempts on this ticket\n\n1. review-tmq#10 · 2026-12-16 13:37 UTC\n---\n\n"
    pr = PrView(
        number=10,
        title="Test PR",
        body="PR body",
        url="https://github.com/bogocat/tmq/pull/10",
        state="OPEN",
        base_ref="main",
        head_ref="feat/test",
        head_sha="abcdef1234567890abcdef1234567890abcdef12",
    )
    out = prompt.build_pr_prompt(pi, pr, session_name="review-tmq#10", prior_attempts=block)
    assert block in out
    assert out.index("Prior attempts") < out.index("PR body")
    verdict = Verdict(result="FAIL", sha="abcdef1", body="## P0\nfinding")
    fix_out = prompt.build_fix_review_prompt(pi, pr, verdict, session_name="fix-review-tmq#10", prior_attempts=block)
    assert block in fix_out
    assert fix_out.index("Prior attempts") < fix_out.index("PR body (for context)")
