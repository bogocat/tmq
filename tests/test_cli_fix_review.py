"""`tmq fix-review <repo> <pr>` — the wiring half of the dispatch decision.

The handler decides *whether* to dispatch (FAIL-only, current-head-only); this
file guards the CLI, which decides *what* it asked for. Both halves can break
silently: a shortcut that forgets `type_override` dispatches a feature agent at
a PR number, which looks like a dispatch until you read the prompt.

Precedent: `tests/test_cli_list_machine.py` (`TestMainWiresTheFlag`) — the #24
`--machine` break was a parser+serializer pair that stayed green while `main()`
ignored the flag.
"""

from __future__ import annotations

import pytest

from tmq import cli


class TestParserAcceptsTheType:
    def test_type_choice_includes_fix_review(self):
        args = cli.build_parser().parse_args(["tmq", "17", "--type", "fix-review"])
        assert args.type == "fix-review"

    def test_fix_review_is_a_positional_subcommand(self):
        args = cli.build_parser().parse_args(["fix-review", "tmq", "17"])
        assert args.first == "fix-review"
        assert args.second == "tmq"
        assert args.third == "17"


class TestShortcutWiring:
    """`main()` itself must route the shortcut with the right dispatch type."""

    def _capture(self, monkeypatch):
        seen: dict[str, object] = {}

        def fake_dispatch(**kwargs):
            seen.update(kwargs)
            return 0

        monkeypatch.setattr(cli, "_dispatch", fake_dispatch)
        return seen

    def test_fix_review_routes_type_repo_and_pr(self, monkeypatch):
        seen = self._capture(monkeypatch)
        assert cli.main(["fix-review", "tmq", "17"]) == 0
        assert seen["type_override"] == "fix-review", "forgetting the override dispatches a feature agent"
        assert seen["repo"] == "tmq"
        assert seen["number"] == 17

    def test_fixreview_alias_routes_the_same(self, monkeypatch):
        seen = self._capture(monkeypatch)
        assert cli.main(["fixreview", "tmq", "17"]) == 0
        assert seen["type_override"] == "fix-review"
        assert seen["number"] == 17

    def test_review_shortcut_still_routes_review(self, monkeypatch):
        seen = self._capture(monkeypatch)
        assert cli.main(["review", "tmq", "17"]) == 0
        assert seen["type_override"] == "review"

    def test_pr_alias_still_routes_review(self, monkeypatch):
        seen = self._capture(monkeypatch)
        assert cli.main(["pr", "tmq", "17"]) == 0
        assert seen["type_override"] == "review"

    def test_agent_provider_model_are_forwarded(self, monkeypatch):
        seen = self._capture(monkeypatch)
        assert cli.main(["fix-review", "tmq", "17", "--agent", "pi", "--model", "kimi-k3"]) == 0
        assert seen["agent"] == "pi"
        assert seen["model"] == "kimi-k3"


class TestShortcutArgErrors:
    """A half-specified shortcut must die in argparse, never dispatch."""

    def test_missing_pr_is_an_argparse_error(self, monkeypatch):
        called = []
        monkeypatch.setattr(cli, "_dispatch", lambda **kw: called.append(kw) or 0)
        with pytest.raises(SystemExit) as excinfo:
            cli.main(["fix-review", "tmq"])
        assert excinfo.value.code == 2
        assert called == []

    def test_non_integer_pr_is_an_argparse_error(self, monkeypatch):
        called = []
        monkeypatch.setattr(cli, "_dispatch", lambda **kw: called.append(kw) or 0)
        with pytest.raises(SystemExit) as excinfo:
            cli.main(["fix-review", "tmq", "seventeen"])
        assert excinfo.value.code == 2
        assert called == []
