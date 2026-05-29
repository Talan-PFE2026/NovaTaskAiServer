from __future__ import annotations

import logging
from logging.config import dictConfig

_configured_level: str | None = None


class _TraceContextFilter(logging.Filter):
    """Stamp each log record with the active OpenTelemetry trace id (or '-' when
    there is no active span). Lets Grafana link a log line to its Tempo trace, and
    keeps the format safe whether or not tracing is enabled."""

    def filter(self, record: logging.LogRecord) -> bool:
        trace_id = "-"
        try:
            from opentelemetry import trace

            ctx = trace.get_current_span().get_span_context()
            if ctx.is_valid:
                trace_id = format(ctx.trace_id, "032x")
        except Exception:
            pass
        record.trace_id = trace_id
        return True


def configure_console_logging(level_name: str) -> None:
    global _configured_level

    normalized_level = _normalize_level(level_name)
    if _configured_level == normalized_level:
        return

    dictConfig(
        {
            "version": 1,
            "disable_existing_loggers": False,
            "formatters": {
                "default": {
                    "format": "%(asctime)s %(levelname)s [%(name)s] [trace_id=%(trace_id)s] %(message)s",
                    "datefmt": "%Y-%m-%d %H:%M:%S",
                }
            },
            "filters": {
                "trace_context": {
                    "()": "app.core.logging_config._TraceContextFilter",
                }
            },
            "handlers": {
                "default": {
                    "class": "logging.StreamHandler",
                    "formatter": "default",
                    "filters": ["trace_context"],
                    "stream": "ext://sys.stdout",
                }
            },
            "root": {
                "level": normalized_level,
                "handlers": ["default"],
            },
            "loggers": {
                "uvicorn": {
                    "level": normalized_level,
                    "handlers": ["default"],
                    "propagate": False,
                },
                "uvicorn.error": {
                    "level": normalized_level,
                    "handlers": ["default"],
                    "propagate": False,
                },
                "uvicorn.access": {
                    "level": normalized_level,
                    "handlers": ["default"],
                    "propagate": False,
                },
                "httpx": {
                    "level": "WARNING",
                },
                "httpcore": {
                    "level": "WARNING",
                },
                "sqlalchemy.engine": {
                    "level": "WARNING",
                },
            },
        }
    )

    _configured_level = normalized_level


def _normalize_level(level_name: str) -> str:
    normalized = (level_name or "INFO").upper()
    if normalized in {"CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG", "NOTSET"}:
        return normalized
    return "INFO"
