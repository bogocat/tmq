"""Tests for the worktree allocation logic.

The worker module shells `git` for its real work; here we exercise the
allocation algorithm against a fixture-style repo constructed in-memory.
`_run` is replaced by :class:`FakeGit`, which records every argv so the tests
can assert on the *actual* git commands (not just the returned tuple), and
`os.path.isdir` is pinned so "a worktree already exists at this path" is an
explicit test input rather than an accident of the machine running the suite.
"""

from __future__ import annotations

import os
from unittest import mock

import pytest

from tmq import worktree as wt
from tmq.registry import RepoEntry

MAIN_REF = ("git", "symbolic-ref", "refs/remotes/origin/HEAD")
PORCELAIN = ("git", "worktree", "list", "--porcelain")
FETCH_MAIN = ("git", "fetch", "--quiet", "origin", "main")
REMOTE_MAIN = ("git", "rev-parse", "--verify", "--quiet", "refs/remotes/origin/main")
WT_245 = "/root/wt-distillery-245"
SHOW_CURRENT_245 = ("git", "-C", WT_245, "branch", "--show-current")


class FakeGit:
    """Stand-in for ``wt._run``: records argv, answers a dict, fails on request.

    Semantics mirror the real wrapper: a non-zero-exit git command surfaces as
    ``WorktreeError``. ``git rev-parse --verify --quiet <ref>`` is special-cased
    so an undeclared ref *fails* the way it does in a real repo — that is the
    difference between "branch does not exist, create it" and "resume it".
    """

    def __init__(self, responses=None, *, fail_on=()):
        self.responses = dict(responses or {})
        self.fail_on = tuple(tuple(p) for p in fail_on)
        self.calls: list[list[str]] = []

    def __call__(self, args, **kwargs):
        self.calls.append(list(args))
        for prefix in self.fail_on:
            if tuple(args[: len(prefix)]) == prefix:
                raise wt.WorktreeError(f"boom: {' '.join(args)}")
        if tuple(args) not in self.responses and tuple(args[:3]) == ("git", "rev-parse", "--verify"):
            raise wt.WorktreeError(f"ref {args[-1]} does not exist")
        return self.responses.get(tuple(args), "")

    def ran(self, *prefix) -> list[list[str]]:
        return [c for c in self.calls if tuple(c[: len(prefix)]) == tuple(prefix)]


def _isdir_for(*existing: str):
    """Patch ``os.path.isdir`` so only ``existing`` paths look like directories."""
    real = os.path.isdir

    def _isdir(path):
        return str(path) in existing or real(path)

    return mock.patch.object(wt.os.path, "isdir", side_effect=_isdir)


@pytest.fixture
def repo_entry(tmp_path) -> RepoEntry:
    (tmp_path / ".git").mkdir()
    return RepoEntry(short="distillery", path=str(tmp_path), gh="bogocat/distillery", worktree=True)


@pytest.fixture
def warn():
    """Capture ``gh_helper.warn`` — its default stream is bound at import time."""
    with mock.patch.object(wt.gh_helper, "warn") as patched:
        yield patched


def _fresh_repo(extra=None):
    """Responses for a clean dispatch: no worktrees, no branches, fetch works.

    ``extra`` maps (tuple) argv keys to canned output; argv keys are tuples, so
    they cannot be passed as keyword arguments.
    """
    responses = {
        MAIN_REF: "refs/remotes/origin/main",
        PORCELAIN: "(empty)",
        REMOTE_MAIN: "abc123",
    }
    responses.update(extra or {})
    return responses


def _warnings(warn) -> list[str]:
    return [call.args[0] for call in warn.call_args_list]


def test_feature_creates_worktree_from_fresh_remote_main(repo_entry):
    git = FakeGit(_fresh_repo())
    with mock.patch.object(wt, "_run", side_effect=git), _isdir_for():
        result = wt.create(repo_entry, 245, "Rebase tooling", issue_type="feature")
    assert result.cwd == WT_245
    assert result.branch == "feat/issue-245-rebase-tooling"
    assert result.is_worktree
    # Base is refreshed from origin/main (fetch, never pull) before branching.
    assert git.ran("git", "fetch") == [["git", "fetch", "--quiet", "origin", "main"]]
    assert git.ran("git", "pull") == []
    assert git.ran("git", "worktree", "add") == [
        ["git", "worktree", "add", "-B", "feat/issue-245-rebase-tooling", WT_245, "origin/main"]
    ]


def test_fix_in_worktree_repo_creates_worktree(repo_entry):
    """fix dispatches now also get a worktree (tower-fleet#200 follow-up)."""
    git = FakeGit(_fresh_repo())
    with mock.patch.object(wt, "_run", side_effect=git), _isdir_for():
        result = wt.create(repo_entry, 245, "Bug", issue_type="fix")
    assert result.cwd == WT_245
    assert result.branch == "fix/issue-245-bug"
    assert result.is_worktree
    assert git.ran("git", "worktree", "add") == [
        ["git", "worktree", "add", "-B", "fix/issue-245-bug", WT_245, "origin/main"]
    ]


def test_chore_in_worktree_repo_creates_worktree(repo_entry):
    """chore dispatches now also get a worktree."""
    git = FakeGit(_fresh_repo())
    with mock.patch.object(wt, "_run", side_effect=git), _isdir_for():
        result = wt.create(repo_entry, 200, "housekeeping", issue_type="chore")
    assert result.cwd == "/root/wt-distillery-200"
    assert result.branch == "chore/issue-200-housekeeping"
    assert result.is_worktree
    assert git.ran("git", "worktree", "add") == [
        ["git", "worktree", "add", "-B", "chore/issue-200-housekeeping", "/root/wt-distillery-200", "origin/main"]
    ]


def test_review_in_worktree_repo_uses_main_checkout(repo_entry):
    """review dispatches are still in-place — the checkout lives on the PR head."""
    git = FakeGit(_fresh_repo())
    with mock.patch.object(wt, "_run", side_effect=git), _isdir_for():
        result = wt.create(repo_entry, 245, "Anything", issue_type="review")
    assert result.cwd == repo_entry.path
    assert result.branch == "main"
    assert not result.is_worktree
    # review must never allocate a per-issue branch or worktree.
    assert git.ran("git", "worktree", "add") == []


def test_branch_checked_out_elsewhere_is_reused(repo_entry):
    """Any type reuses an existing worktree that already has its branch."""
    git = FakeGit(
        _fresh_repo(
            {
                PORCELAIN: "worktree /root/wt-distillery-245\nHEAD abc123\nbranch refs/heads/fix/issue-245-bug\n",
            }
        )
    )
    with mock.patch.object(wt, "_run", side_effect=git), _isdir_for():
        result = wt.create(repo_entry, 245, "Bug", issue_type="fix")
    assert result.cwd == WT_245
    assert result.branch == "fix/issue-245-bug"
    assert git.ran("git", "worktree", "add") == []


def test_existing_path_on_other_branch_is_refused(repo_entry):
    """Regression (review P1-1): never report a branch the checkout is not on.

    The path is keyed on (repo, issue) but the branch also depends on type and
    title, so a leftover `feat/` worktree re-dispatched as `fix` must fail loudly
    rather than hand back a checkout that disagrees with the reported branch.
    """
    git = FakeGit(
        _fresh_repo(
            {
                # A leftover feature worktree sits at the same (repo, issue) path:
                # the exact-branch lookup misses, so the directory short-circuit
                # would previously return it while claiming the fix branch.
                PORCELAIN: "worktree /root/wt-distillery-245\nHEAD abc123\nbranch refs/heads/feat/issue-245-bug\n",
                SHOW_CURRENT_245: "feat/issue-245-bug",
            }
        )
    )
    with (
        mock.patch.object(wt, "_run", side_effect=git),
        _isdir_for(WT_245),
        pytest.raises(wt.WorktreeError) as excinfo,
    ):
        wt.create(repo_entry, 245, "Bug", issue_type="fix")
    message = str(excinfo.value)
    assert "already exists on branch feat/issue-245-bug" in message
    assert "'fix/issue-245-bug'" in message
    assert "git worktree remove /root/wt-distillery-245" in message
    # Nothing destructive ran against a checkout tmq does not own.
    assert git.ran("git", "-C", WT_245, "checkout") == []
    assert git.ran("git", "-C", WT_245, "reset") == []
    assert git.ran("git", "worktree", "add") == []


def test_existing_path_not_a_worktree_is_refused(repo_entry):
    """A stale plain directory at the path must not be trusted either."""
    git = FakeGit(_fresh_repo(), fail_on=[SHOW_CURRENT_245])
    with (
        mock.patch.object(wt, "_run", side_effect=git),
        _isdir_for(WT_245),
        pytest.raises(wt.WorktreeError, match="is not a git worktree"),
    ):
        wt.create(repo_entry, 245, "Bug", issue_type="fix")
    assert git.ran("git", "worktree", "add") == []


def test_existing_branch_is_resumed_not_reset(repo_entry, warn):
    """An existing branch is reused instead of `-B`-reset (orphaned commits)."""
    git = FakeGit(_fresh_repo({("git", "rev-parse", "--verify", "--quiet", "refs/heads/fix/issue-245-bug"): "abc"}))
    with mock.patch.object(wt, "_run", side_effect=git), _isdir_for():
        result = wt.create(repo_entry, 245, "Bug", issue_type="fix")
    assert result.branch == "fix/issue-245-bug"
    assert git.ran("git", "worktree", "add") == [["git", "worktree", "add", WT_245, "fix/issue-245-bug"]]
    assert any("already exists; resuming it" in w for w in _warnings(warn))


def test_fetch_failure_branches_from_local_main(repo_entry, warn):
    """Offline dispatch still works: fall back to the local main tip."""
    git = FakeGit(_fresh_repo(), fail_on=[FETCH_MAIN])
    with mock.patch.object(wt, "_run", side_effect=git), _isdir_for():
        result = wt.create(repo_entry, 245, "Bug", issue_type="fix")
    assert result.is_worktree
    assert git.ran("git", "worktree", "add") == [["git", "worktree", "add", "-B", "fix/issue-245-bug", WT_245, "main"]]
    assert any("branching from local 'main'" in w for w in _warnings(warn))


def test_missing_remote_ref_branches_from_local_main(repo_entry):
    """No origin/<main> ref (fresh clone / detached remote) is not fatal."""
    git = FakeGit({MAIN_REF: "refs/remotes/origin/main", PORCELAIN: "(empty)"})
    with mock.patch.object(wt, "_run", side_effect=git), _isdir_for():
        result = wt.create(repo_entry, 245, "Bug", issue_type="fix")
    assert result.is_worktree
    assert git.ran("git", "worktree", "add")[-1][-1] == "main"


def test_feature_in_non_worktree_repo_uses_main_checkout(tmp_path):
    (tmp_path / ".git").mkdir()
    repo = RepoEntry(short="palimpsest", path=str(tmp_path), gh="bogocat/palimpsest", worktree=False)
    git = FakeGit(_fresh_repo())
    with mock.patch.object(wt, "_run", side_effect=git), _isdir_for():
        result = wt.create(repo, 245, "Anything", issue_type="feature")
    assert result.cwd == str(tmp_path)
    assert not result.is_worktree
    assert git.ran("git", "worktree", "add") == []


def test_worktree_create_falls_back_when_add_fails(repo_entry, warn):
    git = FakeGit(_fresh_repo(), fail_on=[("git", "worktree", "add")])
    with mock.patch.object(wt, "_run", side_effect=git), _isdir_for():
        result = wt.create(repo_entry, 245, "Anything", issue_type="feature")
    assert result.cwd == repo_entry.path
    assert result.branch == "main"
    assert not result.is_worktree
    # A failed allocation warns loudly; it never silently drops the dispatch.
    assert any("falling back to main checkout" in w for w in _warnings(warn))


def test_slugify_kebab_and_cap():
    """The legacy ``_feature_branch_name`` shim still produces ``feat/`` branches."""
    assert wt._feature_branch_name(245, "Rebase the tooling!") == "feat/issue-245-rebase-the-tooling"
    long_title = "x" * 60
    br = wt._feature_branch_name(1, long_title)
    assert br.startswith("feat/issue-1-")
    assert len(br) <= len("feat/issue-1-") + 30


def test_branch_name_type_prefix():
    """_branch_name picks the prefix from issue_type."""
    assert wt._branch_name(245, "Bug", "fix") == "fix/issue-245-bug"
    assert wt._branch_name(245, "Feat", "feature") == "feat/issue-245-feat"
    assert wt._branch_name(245, "Chore", "chore") == "chore/issue-245-chore"
    # Empty title yields slugify("") == "x" (legacy fallback), so the branch
    # still has a non-empty slug. This matches the bash tmq behavior.
    assert wt._branch_name(245, "", "fix") == "fix/issue-245-x"
    # Unknown types are unreachable from handlers.ALLOWED_TYPES; the fallback
    # prefix is ``feat`` so legacy callers keep working. ``review`` never gets
    # here at all — create() returns in-place before naming a branch.
    assert wt._branch_name(245, "Anything", "unknown") == "feat/issue-245-anything"


# ── fix-review checkout (tmq#17 review round 2, P1-B) ──────────────────────
#
# `tmq review` is read-only and tolerates a main checkout whose branch is not the
# reported one. `tmq fix-review` is a *write* dispatch — the agent commits and
# pushes — so the "Branch: <head_ref>" line in its prompt must describe the tree
# it actually runs in, and that tree must be the commit the reviewer read.

PR_REF = "feat/pr-17"
PR_SHA = "da16cd5c08ad4838441cd98c922035078cfceb4c"
OLD_SHA = "23b03fc536664f5864991030c0d6921590f6ddb5"
WT_17 = "/root/wt-distillery-17"
FETCH_PR = ("git", "fetch", "--quiet", "origin", PR_REF)
LOCAL_PR_REF = ("git", "rev-parse", "--verify", "--quiet", "refs/heads/feat/pr-17")
REMOTE_PR_REF = ("git", "rev-parse", "--verify", "--quiet", "refs/remotes/origin/feat/pr-17")
HEAD_17 = ("git", "-C", WT_17, "rev-parse", "HEAD")
PR_PORCELAIN = f"worktree {WT_17}\nHEAD {PR_SHA}\nbranch refs/heads/{PR_REF}\n"


@pytest.fixture(autouse=True)
def no_live_sessions():
    """Pin the live-session probe so this host's tmux sessions never leak in.

    The probe reads real `tmux list-sessions` output; without this, a developer
    machine with a session parked in one of these fixture paths would flip the
    result of the reuse tests.
    """
    with mock.patch.object(wt, "_tmux_pane_paths", return_value=[]) as patched:
        yield patched


def test_fix_review_materializes_the_pr_branch(repo_entry):
    """Nothing holds the PR branch -> allocate one at /root/wt-<short>-<pr>.

    Author worktrees are GC'd at session close, so "not checked out anywhere"
    is the normal case for a fix-review, not the edge case.
    """
    git = FakeGit(_fresh_repo({REMOTE_PR_REF: "abc", HEAD_17: PR_SHA}))
    with mock.patch.object(wt, "_run", side_effect=git), _isdir_for():
        result = wt.fix_review_checkout(repo_entry, PR_REF, 17, PR_SHA)
    assert (result.cwd, result.branch) == (WT_17, PR_REF)
    assert result.is_worktree
    assert git.ran("git", "fetch") == [["git", "fetch", "--quiet", "origin", PR_REF]]
    assert git.ran("git", "worktree", "add") == [
        ["git", "worktree", "add", "--track", "-b", PR_REF, WT_17, f"origin/{PR_REF}"]
    ]


def test_fix_review_reuses_a_worktree_at_the_reviewed_head(repo_entry):
    """An existing checkout *at the reviewed commit* is handed straight back."""
    git = FakeGit(_fresh_repo({PORCELAIN: PR_PORCELAIN, HEAD_17: PR_SHA}))
    with mock.patch.object(wt, "_run", side_effect=git), _isdir_for():
        result = wt.fix_review_checkout(repo_entry, PR_REF, 17, PR_SHA)
    assert (result.cwd, result.branch) == (WT_17, PR_REF)
    assert git.ran("git", "worktree", "add") == []


def test_fix_review_refuses_a_worktree_with_a_live_session(repo_entry, no_live_sessions):
    """Never become a second writer in a live author/reviewer session's tree."""
    no_live_sessions.return_value = [("aoe_review-tmq_17_02873d08", WT_17)]
    git = FakeGit(_fresh_repo({PORCELAIN: PR_PORCELAIN, HEAD_17: PR_SHA}))
    with (
        mock.patch.object(wt, "_run", side_effect=git),
        _isdir_for(),
        pytest.raises(wt.WorktreeError) as excinfo,
    ):
        wt.fix_review_checkout(repo_entry, PR_REF, 17, PR_SHA)
    message = str(excinfo.value)
    assert "live session" in message
    assert "aoe_review-tmq_17_02873d08" in message
    assert git.ran("git", "worktree", "add") == []


def test_fix_review_refuses_a_worktree_behind_the_reviewed_head(repo_entry):
    """Right branch, wrong commit — the live shape of this bug.

    On the box this was written on, `feat/fix-review-dispatch-type` is checked
    out at /root/bogocat-tmq two commits *behind* the head the review read. The
    old `head_branch()` reuse handed back that tree while the prompt claimed the
    reviewed head, so the fixer edited code the findings never described.
    """
    git = FakeGit(_fresh_repo({PORCELAIN: PR_PORCELAIN, HEAD_17: OLD_SHA}))
    with (
        mock.patch.object(wt, "_run", side_effect=git),
        _isdir_for(),
        pytest.raises(wt.WorktreeError) as excinfo,
    ):
        wt.fix_review_checkout(repo_entry, PR_REF, 17, PR_SHA)
    message = str(excinfo.value)
    assert OLD_SHA[:12] in message
    assert PR_SHA[:12] in message
    assert "merge --ff-only" in message, "the error must carry the remediation"
    assert git.ran("git", "-C", WT_17, "reset") == [], "never move a tree tmq does not own"
    assert git.ran("git", "-C", WT_17, "checkout") == []


def test_fix_review_resumes_an_existing_local_branch(repo_entry):
    """A local branch (author pushed, worktree gone) is resumed, not -B-reset."""
    git = FakeGit(_fresh_repo({LOCAL_PR_REF: "abc", HEAD_17: PR_SHA}))
    with mock.patch.object(wt, "_run", side_effect=git), _isdir_for():
        result = wt.fix_review_checkout(repo_entry, PR_REF, 17, PR_SHA)
    assert result.branch == PR_REF
    assert git.ran("git", "worktree", "add") == [["git", "worktree", "add", WT_17, PR_REF]]
    assert git.ran("git", "fetch") == [], "an existing local branch needs no fetch to resume"


def test_fix_review_refuses_when_the_branch_is_unfetchable(repo_entry):
    """Offline / branch deleted: refuse loudly instead of guessing."""
    git = FakeGit(_fresh_repo(), fail_on=[FETCH_PR])
    with (
        mock.patch.object(wt, "_run", side_effect=git),
        _isdir_for(),
        pytest.raises(wt.WorktreeError) as excinfo,
    ):
        wt.fix_review_checkout(repo_entry, PR_REF, 17, PR_SHA)
    assert "cannot fetch" in str(excinfo.value)
    assert git.ran("git", "worktree", "add") == []


def test_fix_review_refuses_when_fetched_branch_still_missing(repo_entry):
    """Fetch succeeds but produced no origin ref (typo'd / deleted branch)."""
    git = FakeGit(_fresh_repo())
    with (
        mock.patch.object(wt, "_run", side_effect=git),
        _isdir_for(),
        pytest.raises(wt.WorktreeError, match="exists neither locally"),
    ):
        wt.fix_review_checkout(repo_entry, PR_REF, 17, PR_SHA)
    assert git.ran("git", "worktree", "add") == []


def test_fix_review_never_falls_back_to_the_main_checkout(repo_entry):
    """`create()` degrades to in-place when worktree-add fails; this must not."""
    git = FakeGit(_fresh_repo({REMOTE_PR_REF: "abc"}), fail_on=[("git", "worktree", "add")])
    with (
        mock.patch.object(wt, "_run", side_effect=git),
        _isdir_for(),
        pytest.raises(wt.WorktreeError) as excinfo,
    ):
        wt.fix_review_checkout(repo_entry, PR_REF, 17, PR_SHA)
    assert WT_17 in str(excinfo.value)


def test_fix_review_non_worktree_repo_refuses_with_the_command(tmp_path):
    """In-place repos cannot prove the branch either, so they get told how."""
    (tmp_path / ".git").mkdir()
    repo = RepoEntry(short="palimpsest", path=str(tmp_path), gh="bogocat/palimpsest", worktree=False)
    git = FakeGit(_fresh_repo())
    with (
        mock.patch.object(wt, "_run", side_effect=git),
        _isdir_for(),
        pytest.raises(wt.WorktreeError) as excinfo,
    ):
        wt.fix_review_checkout(repo, PR_REF, 17, PR_SHA)
    message = str(excinfo.value)
    assert "registered as in-place" in message
    assert f"git -C {tmp_path} fetch origin {PR_REF}" in message
    assert f"git -C {tmp_path} worktree add /root/wt-palimpsest-17 {PR_REF}" in message


def test_live_session_probe_is_path_aware(no_live_sessions):
    """A pane in a subdirectory counts; a sibling path with the same prefix must not."""
    no_live_sessions.return_value = [("aoe_x", f"{WT_17}/src/tmq")]
    assert wt._live_session_in(WT_17) == "aoe_x"
    assert wt._live_session_in("/root/wt-distillery-170") is None


def test_live_session_probe_survives_missing_tmux():
    """No tmux on PATH is not a dispatch failure — the probe is fail-open."""
    with mock.patch("subprocess.run", side_effect=FileNotFoundError):
        assert wt._tmux_pane_paths() == []
