"""Worktree management — git worktree add/find/clean with type-prefixed branches.

Layout matches tms/bin/tmq's `create_worktree` function:

- All dispatched work in a worktree-enabled repo (``repo.worktree=True``)
  lives in ``/root/wt-<short>-<num>`` on a typed branch
  (``feat/``, ``fix/``, or ``chore/`` prefixed). The dispatch-loop skill
  (Step 1) requires every dispatched agent to isolate its work; prior
  versions of this module sent ``fix`` and ``chore`` to the main checkout,
  which slipped into merged-but-uncommitted-on-main PRs (see
  ``tower-fleet#200`` for the concrete failure mode).
- Review dispatches and work in a worktree-disabled repo still go in the
  main checkout (review edits live on the PR's branch, and operators
  opting out of worktrees get in-place behavior they expect).
- ``fix-review`` is the exception among PR-shaped dispatches: it *writes*, so
  it gets a provable checkout of the PR head (:func:`fix_review_checkout`)
  rather than the read-only reuse :func:`head_branch` does for ``review``.

Branch slug is a 30-char title-derived kebab. If a branch already exists
from a previous dispatch we reuse it instead of failing the dispatch
(this matches the bash `git checkout -B` behavior at create_worktree:653-660),
but we resume it rather than force-resetting it, and we never hand back a
working tree whose checked-out branch disagrees with the reported branch.
"""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

from tmq import gh as gh_helper
from tmq.registry import RepoEntry

WORKTREE_ROOT = "/root"
SLUG_MAX = 30  # branch slug length cap; matches the bash sed at line ~720


class WorktreeError(RuntimeError):
    """A git worktree command failed or the resulting state is unsafe."""


@dataclass(frozen=True)
class WorktreeResult:
    cwd: str
    branch: str

    @property
    def is_worktree(self) -> bool:
        # The convention "/root/wt-<short>-<num>" puts every isolated worktree
        # under WORKTREE_ROOT. The main checkout (or any other path outside
        # /root/wt-*) is treated as in-place. Used by the prompt template to
        # decide whether to suggest "cd $cwd" before editing.
        return self.cwd.startswith(f"{WORKTREE_ROOT}/wt-")


def _run(args: list[str], *, cwd: str, check: bool = True) -> str:
    """Wrap `subprocess.run` with the same error semantics as `git` failures.

    A failed `git` command raises WorktreeError carrying the captured
    stderr so the operator gets a usable diagnostic, not a stack trace from
    a bare CalledProcessError.
    """
    try:
        proc = subprocess.run(
            args,
            cwd=cwd,
            capture_output=True,
            text=True,
            check=False,
            timeout=20.0,
        )
    except FileNotFoundError as exc:
        raise WorktreeError(f"{args[0]!r} not on PATH") from exc
    except subprocess.TimeoutExpired as exc:
        raise WorktreeError(f"`{' '.join(args)}` timed out in {cwd}") from exc
    if check and proc.returncode != 0:
        snippet = proc.stderr.strip().splitlines()[:3] or ["(no stderr)"]
        raise WorktreeError(f"`{' '.join(args)}` failed in {cwd}: {' | '.join(snippet)}")
    return (proc.stdout or "").strip()


def _main_checkout(repo: RepoEntry) -> str:
    return repo.path


def _branch_name(issue_number: int, title: str, issue_type: str) -> str:
    """Per-issue branch name, type-prefixed: ``feat/``, ``fix/``, ``chore/``.

    All dispatched work in a worktree-enabled repo uses the same
    ``wt-<short>-<num>`` path; the prefix is the only difference between
    types. ``review`` falls back to the main checkout (``head_branch``
    handles it) and never reaches this function.
    """
    prefix = {"feature": "feat", "fix": "fix", "chore": "chore"}.get(issue_type, "feat")
    slug = gh_helper.slugify(title)[:SLUG_MAX].rstrip("-")
    return f"{prefix}/issue-{issue_number}-{slug}" if slug else f"{prefix}/issue-{issue_number}"


def _feature_branch_name(issue_number: int, title: str) -> str:
    """Backwards-compatible wrapper for the ``feature`` type.

    The dispatch-loop prompt and external callers imported this name
    before the type-aware refactor; keeping the signature stable preserves
    those callers until they migrate.
    """
    return _branch_name(issue_number, title, "feature")


def _worktree_path(short: str, issue_number: int) -> str:
    return f"{WORKTREE_ROOT}/wt-{short}-{issue_number}"


def _existing_worktree_for_branch(repo: RepoEntry, branch_name: str) -> str | None:
    """Return the worktree path that already has branch_name checked out, or None.

    Type-agnostic: works for ``feat/``, ``fix/`` and ``chore/`` branches alike.
    """
    out = _run(
        ["git", "worktree", "list", "--porcelain"],
        cwd=_main_checkout(repo),
    )
    # Porcelain format:
    #   worktree /root/wt-distillery-245
    #   HEAD 1a2b3c4...
    #   branch refs/heads/fix/issue-245-rebase-tooling
    worktrees: dict[str, str] = {}
    current_path: str | None = None
    for line in out.splitlines():
        if line.startswith("worktree "):
            current_path = line[len("worktree ") :]
            worktrees.setdefault(current_path, "")
        elif line.startswith("branch ") and current_path:
            worktrees[current_path] = line[len("branch ") :]
    for wt_path, branch in worktrees.items():
        if branch == f"refs/heads/{branch_name}":
            return wt_path
    return None


def _branch_exists(repo: RepoEntry, branch_name: str) -> bool:
    """True when ``refs/heads/<branch_name>`` already exists locally.

    Used to tell "create a fresh branch" apart from "resume the branch an
    earlier dispatch left behind". ``git worktree add -B`` would silently
    reset the latter back to main, orphaning any commits a previous attempt
    pushed but that were never merged.
    """
    try:
        _run(
            ["git", "rev-parse", "--verify", "--quiet", f"refs/heads/{branch_name}"],
            cwd=_main_checkout(repo),
        )
    except WorktreeError:
        return False
    return True


def _base_ref(repo: RepoEntry, main_branch: str) -> str:
    """Best-effort fresh base ref for a new branch: ``origin/<main>`` or ``<main>``.

    ``git fetch`` (never ``pull``) keeps the operator's / a concurrent agent's
    working tree in the shared main checkout untouched while still basing the
    new worktree on the newest main. If the fetch or the remote ref is missing
    (offline, no origin) we degrade to the local branch tip and warn — a
    dispatch must never fail because the network did.
    """
    remote_ref = f"origin/{main_branch}"
    try:
        _run(["git", "fetch", "--quiet", "origin", main_branch], cwd=_main_checkout(repo))
        _run(
            ["git", "rev-parse", "--verify", "--quiet", f"refs/remotes/{remote_ref}"],
            cwd=_main_checkout(repo),
        )
    except WorktreeError:
        gh_helper.warn(f"cannot refresh {remote_ref}; branching from local {main_branch!r}")
        return main_branch
    return remote_ref


def _assert_reusable_path(repo: RepoEntry, wt_path: str, branch_name: str) -> WorktreeResult:
    """Return the pre-existing ``wt_path`` only if it is already on ``branch_name``.

    The path is keyed on ``(repo, issue)`` while the branch is keyed on
    ``(repo, issue, type, title)``, so a leftover worktree can sit on a
    *different* branch (the issue was first attempted as ``feature`` and is now
    re-dispatched as ``fix``). Returning it unchanged would hand the agent a
    checkout that disagrees with the branch tmq reports — and with the branch
    ``aoe add -w`` records — so we refuse instead.

    Deliberately *not* reconciled in place: switching branches under a worktree
    tmq does not own could reset a dirty checkout or yank the branch out from
    under a live agent session (this module has no session registry to consult).
    The caller gets an actionable error naming both branches and the commands to
    clear the stale worktree; nothing is discarded and the dispatch is not
    silently redirected onto ``main``.
    """
    try:
        actual = _run(["git", "-C", wt_path, "branch", "--show-current"], cwd=_main_checkout(repo))
    except WorktreeError as exc:
        raise WorktreeError(
            f"{wt_path} exists but is not a git worktree; remove it or dispatch under a different issue number ({exc})"
        ) from exc
    if actual == branch_name:
        return WorktreeResult(cwd=wt_path, branch=branch_name)
    raise WorktreeError(
        f"{wt_path} already exists on branch {actual or '(detached HEAD)'} but this dispatch needs "
        f"{branch_name!r}. Refusing to reset a checkout tmq does not own — clear the stale worktree "
        f"first: `git -C {wt_path} status --short` then `git worktree remove {wt_path}`"
    )


def _git_remote_main(repo: RepoEntry) -> str:
    """Return the canonical 'main' (or 'master') branch via `git symbolic-ref`.

    Defaults to 'main' if the call fails (matches the bash default at line
    ~620). Older repos that stay on master for historical reasons still
    work because git symbolic-ref can be configured to that name.
    """
    try:
        ref = _run(
            ["git", "symbolic-ref", "refs/remotes/origin/HEAD"],
            cwd=_main_checkout(repo),
        )
        return ref.rsplit("/", 1)[-1] or "main"
    except WorktreeError:
        return "main"


def create(repo: RepoEntry, issue_number: int, title: str, issue_type: str) -> WorktreeResult:
    """Allocate a working tree for the dispatch.

    Returns ``WorktreeResult(cwd, branch)``: the cwd the agent should be
    launched in, and the branch it should check out (or that the new
    worktree will create).

    Routing by ``issue_type``:

    - ``feature`` / ``fix`` / ``chore`` in a worktree-enabled repo: ``git
      worktree add`` an isolated copy at ``/root/wt-<short>-<num>`` on a
      type-prefixed branch (``feat/``, ``fix/``, ``chore/``). Reuse the
      existing worktree if that branch is already checked out somewhere.
    - ``review``: in-place on the PR's branch. ``handlers.review`` routes it
      through :func:`head_branch`, so this function's in-place return is only
      a defensive fallback.
    - Anything else (worktree-disabled repo, unknown type): in-place on main.

    The returned ``cwd``/``branch`` pair always describes the *actual* state
    of the checkout. A leftover worktree at the target path that sits on a
    different branch is reported as an actionable error rather than silently
    reused, and a failed ``git worktree add`` falls back to the main checkout
    with a warning — a dispatch is never pointed at the wrong branch.
    """
    if not os.path.isdir(repo.path):
        raise WorktreeError(f"repo path {repo.path!r} is not a directory")

    main_branch = _git_remote_main(repo)

    # Review dispatches are routed through ``head_branch`` and never reach
    # this path, but defend against it anyway — review edits live on the
    # PR's checked-out branch, not on a fresh per-issue branch.
    if issue_type == "review":
        return WorktreeResult(cwd=repo.path, branch=main_branch)

    # All non-review dispatched types get an isolated worktree when the
    # repo opts in. Previously ``fix`` and ``chore`` went in-place on
    # ``main``, which slipped into merged-but-uncommitted-on-main PRs
    # (see ``tower-fleet#200`` for the concrete failure mode) and made
    # parallel agent dispatch unsafe. The dispatch-loop skill (Step 1)
    # already requires isolation; this change makes tmq honor that
    # uniformly across types.
    if repo.worktree and issue_type in {"feature", "fix", "chore"}:
        branch = _branch_name(issue_number, title, issue_type)
        existing = _existing_worktree_for_branch(repo, branch)
        if existing is not None:
            return WorktreeResult(cwd=existing, branch=branch)
        wt_path = _worktree_path(repo.short, issue_number)
        # Idempotent: git worktree add errors out if the worktree dir already
        # exists. Trust the directory only when its checked-out branch is the
        # one this dispatch needs — the path is keyed on (repo, issue) but the
        # branch also depends on the type and title.
        if os.path.isdir(wt_path):
            return _assert_reusable_path(repo, wt_path, branch)
        Path(wt_path).parent.mkdir(parents=True, exist_ok=True)
        # Resume a branch a previous dispatch left behind instead of letting
        # `-B` reset it (and orphan commits that were pushed but not merged).
        if _branch_exists(repo, branch):
            gh_helper.warn(f"branch {branch!r} already exists; resuming it instead of resetting to {main_branch!r}")
            add_argv = ["git", "worktree", "add", wt_path, branch]
        else:
            add_argv = ["git", "worktree", "add", "-B", branch, wt_path, _base_ref(repo, main_branch)]
        try:
            _run(add_argv, cwd=repo.path)
        except WorktreeError:
            # Fall through to in-place if the worktree add is genuinely
            # broken (e.g. dirty main, missing remote). The agent prompt
            # explicitly tells it the cwd + branch so a fallback path is
            # tolerable; never silently drop the dispatch.
            gh_helper.warn(f"worktree add failed; falling back to main checkout at {repo.path}")
            return WorktreeResult(cwd=repo.path, branch=main_branch)
        return WorktreeResult(cwd=wt_path, branch=branch)

    # Anything else: in-place on main.
    return WorktreeResult(cwd=repo.path, branch=main_branch)


def head_branch(repo: RepoEntry, pr_head_ref: str) -> WorktreeResult:
    """Return a working tree checked out at the PR's head_ref.

    Read-only dispatches (`tmq review`) only need to *find* the PR branch: a
    reviewer edits nothing, so the main checkout's own branch disagreeing with
    the reported one is tolerable and documented (see module docstring).

    Write dispatches must not use this — see :func:`fix_review_checkout`, which
    proves the checkout instead of assuming it.

    Used by `tmq review`: the agent should edit on the
    PR branch, not main. If the PR branch is already checked out in a worktree, reuse that
    worktree; otherwise the agent will need to run a fresh `git checkout`
    inside the main checkout (which we don't do automatically because the
    bash tool didn't either — it'd risk clobbering the operator's session).
    """
    out = _run(
        ["git", "worktree", "list", "--porcelain"],
        cwd=repo.path,
    )
    worktrees: dict[str, str] = {}
    current_path: str | None = None
    for line in out.splitlines():
        if line.startswith("worktree "):
            current_path = line[len("worktree ") :]
            worktrees.setdefault(current_path, "")
        elif line.startswith("branch ") and current_path:
            worktrees[current_path] = line[len("branch ") :]
    for wt_path, branch in worktrees.items():
        if branch == f"refs/heads/{pr_head_ref}":
            return WorktreeResult(cwd=wt_path, branch=pr_head_ref)
    return WorktreeResult(cwd=repo.path, branch=pr_head_ref)


def _tmux_pane_paths() -> list[tuple[str, str]]:
    """``(session name, pane cwd)`` for every live session; ``[]`` when unavailable.

    aoe sessions *are* tmux sessions, so one probe covers both transports
    spawn.py uses. A missing/failing tmux is not an error: this is a safety net,
    and a dispatch must never fail because a read-only probe could not run.
    """
    try:
        proc = subprocess.run(
            ["tmux", "list-sessions", "-F", "#{session_name}\t#{pane_current_path}"],
            capture_output=True,
            text=True,
            check=False,
            timeout=10.0,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return []
    if proc.returncode != 0:
        return []
    panes: list[tuple[str, str]] = []
    for line in (proc.stdout or "").splitlines():
        name, _, pane_path = line.partition("\t")
        if name and pane_path:
            panes.append((name, pane_path))
    return panes


def _live_session_in(path: str) -> str | None:
    """Name of a live session whose pane sits in ``path`` (or under it), else None.

    tmq keeps no session registry, so this is the one way to notice that a tree
    we are about to hand to a *writing* agent already has an agent in it. tmq's
    own allocation path has no such check (and needs none: it mints a fresh
    branch); a fix-review reuses an existing checkout, where a second writer
    would corrupt the first one's work.
    """
    target = os.path.realpath(path)
    for name, pane_path in _tmux_pane_paths():
        real = os.path.realpath(pane_path)
        if real == target or real.startswith(target + os.sep):
            return name
    return None


def _require_reviewed_head(path: str, head_ref: str, head_sha: str) -> None:
    """Refuse a checkout that is not sitting on the commit the review read.

    The branch name alone is not the claim the fix-review prompt makes: it says
    the agent is fixing findings posted against ``head_sha``. A tree on the right
    branch but an older commit (the live shape of this bug: the author checkout
    was two commits behind the reviewed head) would have the fixer edit code the
    findings never described.
    """
    actual = _run(["git", "-C", path, "rev-parse", "HEAD"], cwd=path)
    if gh_helper.sha_matches(actual, head_sha):
        return
    raise WorktreeError(
        f"{path} is on {head_ref!r} at {actual[:12] or '(unknown)'} but the review read "
        f"{head_sha[:12]}; refusing to dispatch a fixer onto a tree the findings do not "
        f"describe. Bring it to the reviewed head first: "
        f"`git -C {path} fetch origin {head_ref} && git -C {path} merge --ff-only origin/{head_ref}` "
        f"(or `git worktree remove {path}` to have tmq re-create it)"
    )


def fix_review_checkout(repo: RepoEntry, head_ref: str, pr_number: int, head_sha: str) -> WorktreeResult:
    """Return a working tree that provably sits on the PR head the review read.

    `tmq review` is read-only, so :func:`head_branch` may hand it a main checkout
    whose own branch disagrees with the reported one. `tmq fix-review` is a
    *write* dispatch — the agent commits and pushes on the PR branch — so the
    prompt's "Branch: <head_ref>" has to be true of the tree the agent runs in,
    at the reviewed commit (tmq#17 review round 2, P1-B).

    Resolution order:

    1. A worktree already holds ``head_ref`` and at the reviewed sha, with no
       live session in it → reuse it.
    2. A worktree holds it but has a live session → refuse (a second writer in
       a running agent's tree is data loss, not a dispatch).
    3. A worktree holds it at another commit → refuse with the fast-forward
       command. Never move a checkout tmq does not own.
    4. Nothing holds it → ``git fetch`` the branch and ``git worktree add`` it at
       ``/root/wt-<short>-<pr>``. Materializing rather than refusing is the point:
       author worktrees are GC'd at session-close, so "not checked out anywhere"
       is the *normal* case for a fix-review — and `tms events scan-reviews` is
       meant to drive this unattended.
    5. A worktree-disabled repo, or a branch that cannot be materialized →
       refuse with the exact command to run. There is no in-place fallback: it
       would re-create the unproven-branch bug this function exists to close.
    """
    if not os.path.isdir(repo.path):
        raise WorktreeError(f"repo path {repo.path!r} is not a directory")

    existing = _existing_worktree_for_branch(repo, head_ref)
    if existing is not None:
        live = _live_session_in(existing)
        if live is not None:
            raise WorktreeError(
                f"{head_ref} is checked out at {existing}, which has a live session ({live}); "
                f"refusing to become a second writer in that tree — close it "
                f"(`aoe rm {live} --purge 2>/dev/null || tmux kill-session -t {live}`) "
                f"or let the fix run somewhere else before dispatching"
            )
        _require_reviewed_head(existing, head_ref, head_sha)
        return WorktreeResult(cwd=existing, branch=head_ref)

    wt_path = _worktree_path(repo.short, pr_number)
    if not repo.worktree:
        raise WorktreeError(
            f"{head_ref} is not checked out in any worktree and {repo.short!r} is registered as "
            f"in-place; a fix-review only dispatches onto a provable PR checkout. Run "
            f"`git -C {repo.path} fetch origin {head_ref}` then "
            f"`git -C {repo.path} worktree add {wt_path} {head_ref}` and re-run"
        )
    if os.path.isdir(wt_path):
        reused = _assert_reusable_path(repo, wt_path, head_ref)
        _require_reviewed_head(reused.cwd, head_ref, head_sha)
        return reused

    Path(wt_path).parent.mkdir(parents=True, exist_ok=True)
    if _branch_exists(repo, head_ref):
        # Resume the author's local branch rather than -B-resetting it (the same
        # rule create() follows: never orphan commits a previous attempt pushed).
        add_argv = ["git", "worktree", "add", wt_path, head_ref]
    else:
        try:
            _run(["git", "fetch", "--quiet", "origin", head_ref], cwd=repo.path)
        except WorktreeError as exc:
            raise WorktreeError(
                f"cannot fetch {head_ref!r} from origin to materialize a checkout at {wt_path} ({exc}); "
                f"the PR branch must exist on the remote for a fix-review to dispatch"
            ) from exc
        remote_ref = f"origin/{head_ref}"
        try:
            _run(["git", "rev-parse", "--verify", "--quiet", f"refs/remotes/{remote_ref}"], cwd=repo.path)
        except WorktreeError as exc:
            raise WorktreeError(
                f"branch {head_ref!r} exists neither locally nor as {remote_ref} in {repo.path}; "
                f"check the PR's head branch name before dispatching a fixer"
            ) from exc
        add_argv = ["git", "worktree", "add", "--track", "-b", head_ref, wt_path, remote_ref]
    try:
        _run(add_argv, cwd=repo.path)
    except WorktreeError as exc:
        # Unlike create(), there is no fallback to the main checkout here: falling
        # back would hand the fixer exactly the unproven tree this path forbids.
        raise WorktreeError(f"cannot materialize {head_ref!r} at {wt_path} for the fixer ({exc})") from exc
    _require_reviewed_head(wt_path, head_ref, head_sha)
    return WorktreeResult(cwd=wt_path, branch=head_ref)
