"""Sentry Agent Tracing instrumentation with an offline fallback.

Enabled only when SENTRY_DSN is set in the environment and sentry-sdk is
installed. Otherwise the same span records are written to a local JSONL
file, so the waterfall can be inspected without any account. No DSN or
key value is ever read into code, printed, or stored in a span.
"""
from __future__ import annotations

import json
import os
import time
import uuid
from contextlib import contextmanager
from pathlib import Path


class Tracer:
    def __init__(self, local_path: str | Path | None = None,
                 conversation_id: str | None = None):
        self.conversation_id = conversation_id or uuid.uuid4().hex[:16]
        self.trace_id = uuid.uuid4().hex
        self.spans: list[dict] = []
        self.local_path = Path(local_path) if local_path else None
        self._depth = 0
        self._sentry = None
        if os.environ.get("SENTRY_DSN"):
            try:
                import sentry_sdk  # optional dependency, only if present
                import sentry_sdk.ai  # noqa: F401  (conversation IDs)
                sentry_sdk.init(
                    dsn=os.environ["SENTRY_DSN"],
                    traces_sample_rate=1.0,
                    data_collection={"gen_ai": {"inputs": True,
                                                "outputs": True}},
                )
                self._sentry = sentry_sdk
            except Exception:
                self._sentry = None  # fall back to local JSONL, never crash

    @property
    def backend(self) -> str:
        return "sentry" if self._sentry else "local-jsonl"

    @contextmanager
    def span(self, name: str, op: str, attributes: dict | None = None):
        record = {
            "trace_id": self.trace_id,
            "span_id": uuid.uuid4().hex[:16],
            "name": name,
            "op": op,
            "conversation_id": self.conversation_id,
            "attributes": dict(attributes or {}),
            "start_unix": time.time(),
            "status": "ok",
        }
        record["attributes"].setdefault("gen_ai.conversation.id",
                                        self.conversation_id)
        sentry_span = None
        if self._sentry is not None:
            try:
                ai = getattr(self._sentry, "ai", None)
                if ai is not None and hasattr(ai, "set_conversation_id"):
                    ai.set_conversation_id(self.conversation_id)
                # SDK 3.x span streaming: the operation goes in the
                # sentry.op attribute; start_span has no op= kwarg and
                # there is no start_transaction. Passing op= raises and
                # the trace silently never leaves the process.
                if self._depth == 0 and hasattr(self._sentry, "new_trace"):
                    self._sentry.new_trace()
                attrs = {"sentry.op": op}
                attrs.update({k: v for k, v in record["attributes"].items()
                              if v is not None})
                sentry_span = self._sentry.start_span(
                    name=name, attributes=attrs)
                sentry_span.__enter__()
                self._apply_attributes(sentry_span, record["attributes"])
            except Exception:
                sentry_span = None
        started = time.perf_counter()
        self._depth += 1
        try:
            yield record
        except Exception as exc:  # record, then re-raise
            record["status"] = "error"
            record["attributes"]["error.type"] = type(exc).__name__
            raise
        finally:
            self._depth -= 1
            record["name"] = record.get("name", name)
            record["duration_ms"] = round(
                (time.perf_counter() - started) * 1000, 3)
            if record["attributes"].get("error"):
                record["status"] = "error"
            if sentry_span is not None:
                try:
                    sentry_span.name = record["name"]
                    self._apply_attributes(
                        sentry_span, record["attributes"])
                    if record["status"] == "error":
                        sentry_span.set_status("internal_error")
                    sentry_span.__exit__(None, None, None)
                except Exception:
                    pass
            self.spans.append(record)

    @staticmethod
    def _apply_attributes(sentry_span, attributes: dict) -> None:
        for key, value in attributes.items():
            if value is None:
                continue
            for setter in ("set_attribute", "set_data"):
                fn = getattr(sentry_span, setter, None)
                if fn is None:
                    continue
                try:
                    fn(key, value)
                except Exception:
                    pass

    def flush(self) -> None:
        if self._sentry is not None:
            try:
                self._sentry.flush(timeout=30)
            except Exception:
                pass
        if self.local_path is not None and self.spans:
            self.local_path.parent.mkdir(parents=True, exist_ok=True)
            with self.local_path.open("w", encoding="utf-8") as fh:
                for record in sorted(self.spans,
                                     key=lambda r: r["start_unix"]):
                    fh.write(json.dumps(record) + "\n")
            self.spans = []
