"""Tests for src/tmq/events.py — provider/model provenance.

Mirrors tms#73's parameterized tests for _resolve_dispatch_model.
Tests are ported to the bogocat-tmq API surface (log_dispatch /
log_dispatch_failed) but assert the same resolution contract.

Database isolation: events.py writes to postgres via psycopg2.
Tests patch psycopg2.connect to capture the INSERT SQL + params
so we assert what the row would contain without needing a real DB.
"""

from unittest.mock import MagicMock, patch

import pytest

# ── Shared fixtures ───────────────────────────────────────────────


def _capture_insert(mock_connect):
    """Set up mock psycopg2 so we can capture the INSERT params."""
    mock_conn = MagicMock()
    mock_cursor = MagicMock()
    mock_conn.__enter__.return_value = mock_conn
    mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
    mock_connect.return_value = mock_conn
    return mock_cursor


def _last_insert_params(mock_cursor):
    """Return the params tuple from the most recent execute() call."""
    call_args = mock_cursor.execute.call_args
    if call_args is None:
        return None
    return call_args[0][1]  # args[0] = (sql, params)


# ── Tests ─────────────────────────────────────────────────────────


class TestLogDispatchProviderResolution:
    """Provider/model provenance for log_dispatch (tms#83)."""

    def test_explicit_model_derives_provider(self):
        """A --model without --provider derives provider from the fleet map."""
        with patch("psycopg2.connect") as mock_connect:
            cursor = _capture_insert(mock_connect)
            from tmq.events import log_dispatch

            log_dispatch(
                repo="tms",
                issue=83,
                agent="pi",
                provider="",
                model="MiniMax-M3",
                dispatch_type="fix",
                cwd="/tmp/wt",
                session_name="fix-tms#83",
            )
            params = _last_insert_params(cursor)
            # provider column (index 7 in INSERT: id,created_at,event_ts,event_type,
            # repo,issue,agent,provider,model,...)
            assert params[7] == "minimax"
            assert params[8] == "MiniMax-M3"

    def test_explicit_provider_and_model_preserved(self):
        """Explicit provider + model passed through unchanged."""
        with patch("psycopg2.connect") as mock_connect:
            cursor = _capture_insert(mock_connect)
            from tmq.events import log_dispatch

            log_dispatch(
                repo="tms",
                issue=83,
                agent="pi",
                provider="custom-p",
                model="custom-m",
                dispatch_type="fix",
                cwd="/tmp/wt",
                session_name="fix-tms#83",
            )
            params = _last_insert_params(cursor)
            assert params[7] == "custom-p"
            assert params[8] == "custom-m"

    @pytest.mark.parametrize(
        ("model", "expected_provider"),
        [
            ("deepseek-v4-pro", "deepseek"),
            ("MiniMax-M3", "minimax"),
            ("MiniMax-M3.5", "minimax"),
            ("glm-5.2", "zai"),
            ("k3.1-pro", "kimi-coding"),
        ],
    )
    def test_each_known_model_gets_correct_provider(self, model, expected_provider):
        """Every fleet model maps to its known provider (tms#73 ports)."""
        with patch("psycopg2.connect") as mock_connect:
            cursor = _capture_insert(mock_connect)
            from tmq.events import log_dispatch

            log_dispatch(
                repo="tms",
                issue=83,
                agent="pi",
                provider="",
                model=model,
                dispatch_type="fix",
                cwd="/tmp/wt",
                session_name="fix-tms#83",
            )
            params = _last_insert_params(cursor)
            assert params[7] == expected_provider
            assert params[8] == model

    def test_explicit_model_ignores_default_provider(self):
        """An explicit --model must NOT combine with a stale default provider.

        If the caller sets provider='stale-default' (from settings) but no
        explicit --model, defaults are consulted. But with an explicit model,
        the provider is derived from the model, not the stale default.
        """
        with patch("psycopg2.connect") as mock_connect:
            cursor = _capture_insert(mock_connect)
            from tmq.events import log_dispatch

            # Simulate: settings.pi_provider='stale-default' but args.model='MiniMax-M3'
            log_dispatch(
                repo="tms",
                issue=83,
                agent="pi",
                provider="stale-default",
                model="MiniMax-M3",
                dispatch_type="fix",
                cwd="/tmp/wt",
                session_name="fix-tms#83",
            )
            params = _last_insert_params(cursor)
            assert params[7] == "minimax", "explicit model should override stale default provider"
            assert params[8] == "MiniMax-M3"

    def test_empty_both_resolves_from_defaults(self):
        """Empty provider + model resolves from pi settings defaults."""
        with patch("psycopg2.connect") as mock_connect:
            cursor = _capture_insert(mock_connect)
            with patch("tmq.events._resolve_default_model", return_value=("deepseek", "deepseek-v4-pro")):
                from tmq.events import log_dispatch

                log_dispatch(
                    repo="tms",
                    issue=83,
                    agent="pi",
                    provider="",
                    model="",
                    dispatch_type="fix",
                    cwd="/tmp/wt",
                    session_name="fix-tms#83",
                )
                params = _last_insert_params(cursor)
                assert params[7] == "deepseek"
                assert params[8] == "deepseek-v4-pro"


class TestLogDispatchFailedProviderResolution:
    """Provider/model provenance for log_dispatch_failed (tms#83)."""

    def test_explicit_model_derives_provider_on_failure(self):
        """dispatch_failed must also resolve provider from model."""
        with patch("psycopg2.connect") as mock_connect:
            cursor = _capture_insert(mock_connect)
            from tmq.events import log_dispatch_failed

            log_dispatch_failed(
                repo="tms",
                issue=83,
                agent="pi",
                provider="",
                model="MiniMax-M3.5",
                dispatch_type="fix",
                reason="aoe add failed",
            )
            params = _last_insert_params(cursor)
            assert params[7] == "minimax"
            assert params[8] == "MiniMax-M3.5"

    def test_failed_uses_defaults_when_empty(self):
        """Failed dispatch with no model resolves from pi settings."""
        with patch("psycopg2.connect") as mock_connect:
            cursor = _capture_insert(mock_connect)
            with patch("tmq.events._resolve_default_model", return_value=("zai", "glm-5.2")):
                from tmq.events import log_dispatch_failed

                log_dispatch_failed(
                    repo="tms",
                    issue=83,
                    agent="pi",
                    provider="",
                    model="",
                    dispatch_type="fix",
                    reason="timeout",
                )
                params = _last_insert_params(cursor)
                assert params[7] == "zai"
                assert params[8] == "glm-5.2"


class TestEventReads:
    """Read paths: recent_events + dispatch_history (tmq#27 fixed the WHERE)."""

    def _mock_read(self, mock_connect, rows):
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
        mock_cursor.fetchall.return_value = rows
        mock_connect.return_value = mock_conn
        return mock_cursor

    def test_recent_events_repo_filter_places_where_before_order_by(self):
        """`WHERE` appended after `LIMIT` was a syntax error on every repo query."""
        with patch("psycopg2.connect") as mock_connect:
            cursor = self._mock_read(mock_connect, [])
            from tmq.events import recent_events

            recent_events(repo="distillery", limit=5)
            sql, params = cursor.execute.call_args[0]
        assert "WHERE repo = %s" in sql
        assert sql.index("WHERE") < sql.index("ORDER BY") < sql.index("LIMIT")
        assert params == ("distillery", 5)

    def test_recent_events_without_repo_has_no_where(self):
        with patch("psycopg2.connect") as mock_connect:
            cursor = self._mock_read(mock_connect, [])
            from tmq.events import recent_events

            recent_events(limit=7)
            sql, params = cursor.execute.call_args[0]
        assert "WHERE" not in sql
        assert params == (7,)

    def test_dispatch_history_filters_event_type_repo_issue(self):
        payload = '{"session": "feat-distillery#1011", "model": "k3.1-pro"}'
        with patch("psycopg2.connect") as mock_connect:
            cursor = self._mock_read(mock_connect, [("id-1", "2026-12-16T13:37:05+00:00", payload)])
            from tmq.events import dispatch_history

            rows = dispatch_history(repo="distillery", issue=1011, limit=3)
            sql, params = cursor.execute.call_args[0]
        assert "event_type = %s" in sql
        assert "repo = %s" in sql
        assert "issue = %s" in sql
        assert "session IS NOT NULL AND session <> ''" in sql, (
            "session-less legacy/failure rows must be filtered before LIMIT"
        )
        assert sql.index("WHERE") < sql.index("ORDER BY") < sql.index("LIMIT")
        assert params == ("dispatch", "distillery", 1011, 3)
        assert rows == [
            {
                "id": "id-1",
                "created_at": "2026-12-16T13:37:05+00:00",
                "session": "feat-distillery#1011",
                "model": "k3.1-pro",
            }
        ]

    def test_dispatch_history_zero_limit_skips_the_db(self):
        with patch("psycopg2.connect") as mock_connect:
            from tmq.events import dispatch_history

            assert dispatch_history(repo="distillery", issue=1011, limit=0) == []
        mock_connect.assert_not_called()

    def test_read_rows_survives_null_payload(self):
        with patch("psycopg2.connect") as mock_connect:
            self._mock_read(mock_connect, [("id-2", "2026-12-16T13:37:05+00:00", None)])
            from tmq.events import dispatch_history

            rows = dispatch_history(repo="distillery", issue=1011, limit=1)
        assert rows == [{"id": "id-2", "created_at": "2026-12-16T13:37:05+00:00"}]

    def test_read_rows_uses_a_connect_timeout(self):
        with patch("psycopg2.connect") as mock_connect:
            self._mock_read(mock_connect, [])
            from tmq.events import dispatch_history

            dispatch_history(repo="distillery", issue=1011, limit=1)
        assert mock_connect.call_args.kwargs.get("connect_timeout") == 5

    def test_dispatch_history_optional_dispatch_type_filter(self):
        with patch("psycopg2.connect") as mock_connect:
            cursor = self._mock_read(mock_connect, [])
            from tmq.events import dispatch_history

            dispatch_history(repo="tmq", issue=17, limit=2, dispatch_type="review")
            sql, params = cursor.execute.call_args[0]
        assert "AND dispatch_type = %s" in sql
        assert sql.index("dispatch_type = %s") < sql.index("ORDER BY")
        assert params == ("dispatch", "tmq", 17, "review", 2)

    def test_read_rows_wraps_query_errors_in_event_error(self):
        from tmq.events import EventError, dispatch_history

        with patch("psycopg2.connect") as mock_connect:
            mock_conn = MagicMock()
            mock_cursor = MagicMock()
            mock_conn.__enter__.return_value = mock_conn
            mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
            mock_cursor.execute.side_effect = RuntimeError("canceling statement due to statement timeout")
            mock_connect.return_value = mock_conn
            with pytest.raises(EventError, match="events read failed"):
                dispatch_history(repo="tmq", issue=27, limit=1)
