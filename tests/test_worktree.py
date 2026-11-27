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
