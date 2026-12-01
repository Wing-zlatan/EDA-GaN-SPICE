"""Persistent stdio MCP client for the official PMMS (Primarius Modeling MCP Server).

The client runs a single background event-loop thread that owns the
`stdio_client`/`ClientSession` contexts; synchronous callers submit coroutines
to that loop via `run_coroutine_threadsafe` (per the integration research:
never `asyncio.run()` per call).

Tool failures are NOT MCP protocol errors: PMMS reports both business errors
(`text` starts with `错误：Tool 执行失败，错误码：N`) and call exceptions (text starts
with `错误：`) with `isError=false`.  `call()` therefore inspects the returned
text and applies three policies:

1. gRPC `UNAVAILABLE` (MeQLab still starting, ~100s after spawn): retry until
   `unavailable_window_s` elapses, then raise.
2. Business code 9 (BUSY): exponential backoff 0.5s → 10s, max 30 retries.
3. Any other business error: raise :class:`MeqlabToolError` immediately.
"""

from __future__ import annotations

import asyncio
import base64
import concurrent.futures
import json
import os
import re
import socket
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from gan_hemt_agent.mcp_client.broker_protocol import MAX_FRAME_BYTES, PROTOCOL_VERSION

UPLOAD_CHUNK_BYTES = 768 * 1024  # base64 inflates ~4/3x; stay under the 1MB limit

_BUSINESS_ERROR_RE = re.compile(
    r"^错误：Tool 执行失败，错误码：(\d+)(?:，错误信息：(.*))?$", re.DOTALL
)
_JOB_ID_RE = re.compile(r"Job ID:\s*(\S+)")
_JOB_STATUS_RE = re.compile(r"Job 状态:\s*(\w+)")


class MeqlabToolError(RuntimeError):
    """A business/exception failure surfaced through `result.content[0].text`."""

    def __init__(self, code: int | None, message: str, text: str):
        super().__init__(f"MeQLab tool failure (code={code}): {message[:500]}")
        self.code = code
        self.message = message
        self.text = text


class PmmsProtocolError(RuntimeError):
    """JSON-RPC / transport level failure (unknown tool, broken pipe, ...)."""


class PmmsResponseTooLargeError(PmmsProtocolError):
    """The broker rejected a complete oversized reply; its transport remains valid."""


class PmmsUnavailableError(MeqlabToolError):
    """gRPC stayed unreachable beyond the startup window."""

    def __init__(self, message: str, text: str):
        super().__init__(None, message, text)


class PmmsConfig(BaseModel):
    pmms_path: Path
    entry_script: Path | None = None
    meqlab_path: Path
    feature: str = "prim|rf_main|ppei"
    port_start: int = 2008
    port_end: int = 2100
    prjdir: str = ""
    initialize_timeout_s: float = 90.0
    call_timeout_s: float = 60.0
    download_timeout_s: float = 300.0
    unavailable_window_s: float = 220.0
    unavailable_poll_s: float = 3.0
    busy_max_retries: int = 30
    download_busy_max_retries: int = Field(default=6, ge=0, le=30)
    job_poll_interval_s: float = 2.0
    job_timeout_s: float = 1800.0
    # Port of a persistent `meqlab-keepwarm` broker.  Non-zero: try to reuse
    # the broker's warm PMMS/MeQLab session first; fall back to a direct
    # spawn when nothing listens on the port.
    broker_port: int = 0
    keepwarm_after_run: bool = False


def classify_tool_text(text: str) -> tuple[int | None, str] | None:
    """Return `(code, message)` when the text encodes a PMMS failure, else None."""

    if not text.startswith("错误："):
        return None
    match = _BUSINESS_ERROR_RE.match(text)
    if match:
        # Some vendor failures omit the detail field; retain the business code
        # without inventing a cause (e.g. code 8 alone is not a viewGroups diagnosis).
        return int(match.group(1)), match.group(2) or text
    return None, text


class PmmsClient:
    def __init__(
        self,
        config: PmmsConfig,
        *,
        audit: Any | None = None,
        stderr_path: Path | None = None,
        device_id: str | None = None,
    ):
        self.config = config
        self.audit = audit
        self.device_id = device_id
        self.call_guard = None
        self.call_progress_guard = None
        self.seconds_remaining = None
        self._stderr_path = stderr_path
        self._stderr_file = None
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._session: Any = None
        self._stop_event: asyncio.Event | None = None
        self._serve_task: asyncio.Task | None = None
        self._broker_socket: socket.socket | None = None
        self._broker_buffer = bytearray()
        self._broker_lock = threading.Lock()
        self._via_broker = False
        self._ready = threading.Event()
        self._closed = threading.Event()
        self._start_error: BaseException | None = None
        self._server_info: dict[str, Any] = {}
        self._tool_names: set[str] = set()
        self._tool_schemas: dict[str, dict[str, Any]] = {}
        self.unhealthy_reason: str | None = None
        self._call_lock = threading.RLock()
        self._vendor_rpc_succeeded = False

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> dict[str, Any]:
        if self._closed.is_set():
            raise PmmsProtocolError("PMMS client is closed")
        if self._ready.is_set():
            return self.session_info()
        if self.config.broker_port and self._connect_broker():
            return self.session_info()
        if self._stderr_path is not None:
            self._stderr_path.parent.mkdir(parents=True, exist_ok=True)
            self._stderr_file = self._stderr_path.open("wb")
        self._thread = threading.Thread(
            target=self._thread_main, name="pmms-stdio-client", daemon=True
        )
        self._thread.start()
        budget = self.config.initialize_timeout_s + 30
        if not self._ready.wait(budget):
            self.close()
            raise PmmsProtocolError(
                f"PMMS initialize did not complete within {budget:.0f}s; see stderr log"
            )
        if self._start_error is not None:
            self.close()
            raise PmmsProtocolError(f"PMMS startup failed: {self._start_error}") from (
                self._start_error
            )
        return self.session_info()

    def session_info(self) -> dict[str, Any]:
        info = {"server": self._server_info, "tools": sorted(self._tool_names)}
        if self._via_broker:
            info["broker_port"] = self.config.broker_port
        return info

    # -- broker transport --------------------------------------------------

    def _connect_broker(self) -> bool:
        """Attach to the persistent keep-warm broker; False -> spawn instead."""

        try:
            sock = socket.create_connection(("127.0.0.1", self.config.broker_port), timeout=5)
        except OSError:
            if self.audit is not None:
                self.audit.log(
                    "mcp.broker",
                    event_detail="unavailable; falling back to direct spawn",
                    port=self.config.broker_port,
                )
            return False
        self._broker_socket = sock
        try:
            response = self._broker_rpc(
                {"op": "initialize", "keepwarm": self.config.keepwarm_after_run},
                self.config.initialize_timeout_s,
            )
            if not response.get("ok"):
                raise PmmsProtocolError(f"broker initialize failed: {response}")
            if response.get("protocol_version") != PROTOCOL_VERSION:
                raise PmmsProtocolError("broker protocol is outdated; restart meqlab-keepwarm")
        except Exception:
            self._close_broker()
            self._closed.set()
            raise
        self._server_info = response.get("server", {})
        self._tool_names = set(response.get("tools", []))
        self._via_broker = True
        self._ready.set()
        return True

    def _broker_rpc(self, message: dict[str, Any], timeout: float) -> dict[str, Any]:
        # One request/response at a time, even when callers use multiple threads.
        deadline = time.monotonic() + timeout
        if not self._broker_lock.acquire(timeout=max(timeout, 0.0)):
            raise PmmsProtocolError("broker timed out waiting for another client call")
        try:
            sock = self._broker_socket
            if sock is None:
                raise PmmsProtocolError("broker connection is closed")
            raw = (json.dumps(message, ensure_ascii=False) + "\n").encode("utf-8")
            if len(raw) > MAX_FRAME_BYTES:
                raise ValueError(f"broker request exceeds {MAX_FRAME_BYTES} bytes")

            def remaining() -> float:
                budget = deadline - time.monotonic()
                if budget <= 0:
                    raise TimeoutError("broker RPC deadline exceeded")
                return budget

            sock.settimeout(remaining())
            sock.sendall(raw)
            search_from = 0
            while True:
                newline = self._broker_buffer.find(b"\n", search_from)
                if newline >= 0:
                    if newline + 1 > MAX_FRAME_BYTES:
                        raise ValueError("broker response exceeds frame limit")
                    line = bytes(self._broker_buffer[:newline])
                    del self._broker_buffer[: newline + 1]
                    response = json.loads(line.decode("utf-8"))
                    if not isinstance(response, dict):
                        raise ValueError("broker response must be a JSON object")
                    return response
                if len(self._broker_buffer) >= MAX_FRAME_BYTES:
                    raise ValueError("broker response exceeds frame limit")
                search_from = len(self._broker_buffer)
                sock.settimeout(remaining())
                chunk = sock.recv(min(65536, MAX_FRAME_BYTES - len(self._broker_buffer)))
                if not chunk:
                    raise ConnectionError("broker closed the connection")
                self._broker_buffer.extend(chunk)
        except (OSError, ValueError, PmmsProtocolError) as exc:
            # A timed-out mutating call may still complete upstream. Never retry
            # it or consume its late response as the response to another call.
            self._close_broker()
            self._closed.set()
            raise PmmsProtocolError(f"broker transport failed: {exc}") from exc
        finally:
            self._broker_lock.release()

    def _close_broker(self) -> None:
        # Releasing the connection applies the broker lease's keepwarm policy.
        if self._broker_socket is not None:
            try:
                self._broker_socket.close()
            except OSError:
                pass
            self._broker_socket = None
        self._broker_buffer.clear()
        self._via_broker = False

    def close(self, *, shutdown_server: bool = False) -> None:
        """Close the MCP session; PMMS sees stdin EOF and shuts down MeQLab.

        Broker leases stop the server on disconnect by default. Explicit
        keepwarm leases survive disconnect unless shutdown_server is requested.
        """

        if self._closed.is_set():
            return
        self._closed.set()
        if self._via_broker or self._broker_socket is not None:
            try:
                if shutdown_server and self._via_broker:
                    response = self._broker_rpc({"op": "shutdown"}, 10.0)
                    if not response.get("ok"):
                        raise PmmsProtocolError(f"broker shutdown failed: {response}")
            finally:
                self._close_broker()
            return
        if self._loop is not None and self._stop_event is not None:
            # Wake the serve loop so it exits the session/stdio contexts;
            # closing stdin makes PMMS shut down (and stop) MeQLab.
            try:
                self._loop.call_soon_threadsafe(self._stop_event.set)
                if not self._ready.is_set() and self._serve_task is not None:
                    self._loop.call_soon_threadsafe(self._serve_task.cancel)
            except RuntimeError:
                pass
        if self._thread is not None:
            self._thread.join(timeout=20)
        if self._stderr_file is not None:
            try:
                self._stderr_file.close()
            except OSError:
                pass

    # -- public calls ------------------------------------------------------

    def call(
        self, name: str, arguments: dict[str, Any] | None = None, *, timeout: float | None = None
    ) -> str:
        """Serialize workspace requests; BUSY download waits reuse the same read."""
        with self._call_lock:
            # 1.26.2 renamed the project selector in its advertised schema.
            # Adapt before the call; never retry a project mutation on failure.
            properties = self._tool_schemas.get(name, {}).get("properties", {})
            if (name in {"exist_project", "generate_project", "open_project"}
                    and arguments and "project_name" in arguments
                    and "project_path" in properties and "project_name" not in properties):
                arguments = dict(arguments)
                arguments["project_path"] = arguments.pop("project_name")
            return self._call_serialized(name, arguments, timeout=timeout)

    def _call_serialized(
        self, name: str, arguments: dict[str, Any] | None = None, *, timeout: float | None = None
    ) -> str:
        """Invoke a tool and return `content[0].text`.

        Applies UNAVAILABLE / BUSY retry policies; raises MeqlabToolError for
        other PMMS-reported failures.
        """

        if self._closed.is_set():
            raise PmmsProtocolError("PMMS client is closed")
        if self.unhealthy_reason:
            raise PmmsProtocolError(f"PMMS session requires diagnosis after failure: {self.unhealthy_reason}")
        timeout = timeout or self.config.call_timeout_s
        started = time.perf_counter()
        unavailable_deadline = time.monotonic() + self.config.unavailable_window_s
        busy_retries = 0
        busy_delay = 0.5
        busy_limit = (self.config.download_busy_max_retries if name == "download_file"
                      else self.config.busy_max_retries)
        while True:
            if self.call_guard:
                self.call_guard()
            remaining = self.seconds_remaining() if self.seconds_remaining else None
            call_timeout = min(timeout, remaining) if remaining is not None else timeout
            if call_timeout <= 0:
                raise TimeoutError("Native call deadline exhausted")
            try:
                text = self._call_once(name, arguments or {}, call_timeout)
            except (PmmsProtocolError, TimeoutError) as exc:
                # A cancelled client wait does not cancel the vendor GUI job.
                # Sending another mutation/close can race the late result or
                # consume another full timeout. Do not retry or reuse it.
                if not isinstance(exc, PmmsResponseTooLargeError):
                    self.unhealthy_reason = f"{name}: {exc}"
                self._audit(name, False, time.perf_counter() - started, error=str(exc)[:500])
                raise
            failure = classify_tool_text(text)
            if failure is None:
                self._vendor_rpc_succeeded = True
                self._audit(name, True, time.perf_counter() - started)
                return text
            code, message = failure
            if code == 9:
                busy_retries += 1
                if busy_retries > busy_limit:
                    self.unhealthy_reason = f"{name}: BUSY did not clear within {busy_limit} waits"
                    self._audit(name, False, time.perf_counter() - started, code=code)
                    raise MeqlabToolError(code, message, text)
                if self.audit:
                    self.audit.log("mcp.busy_wait", tool=name, code=9, attempt=busy_retries,
                                   maximum_retries=busy_limit, delay_seconds=busy_delay,
                                   same_request=True, read_only=name == "download_file",
                                   simulation_replayed=False, service_restarted=False)
                time.sleep(busy_delay)
                busy_delay = min(busy_delay * 2, 10.0)
                continue
            if "Deadline Exceeded" in text or "DEADLINE_EXCEEDED" in text:
                self.unhealthy_reason = f"{name}: {message[:300]}"
                self._audit(name, False, time.perf_counter() - started, code=code)
                raise PmmsProtocolError(f"{name}: upstream deadline exceeded; session is unsafe to reuse")
            if "UNAVAILABLE" in text:
                if not self._vendor_rpc_succeeded and time.monotonic() < unavailable_deadline:
                    time.sleep(self.config.unavailable_poll_s)
                    continue
                self.unhealthy_reason = f"{name}: MeQLab gRPC unavailable"
                self._audit(name, False, time.perf_counter() - started, code=code)
                raise PmmsUnavailableError(
                    (f"{name}: MeQLab gRPC lost after an established session: {message[:300]}"
                     if self._vendor_rpc_succeeded else
                     f"{name}: MeQLab gRPC unreachable after {self.config.unavailable_window_s:.0f}s: {message[:300]}"),
                    text,
                )
            self._audit(name, False, time.perf_counter() - started, code=code)
            raise MeqlabToolError(code, message, text)

    def list_tools(self) -> set[str]:
        self._ensure_ready()
        return set(self._tool_names)

    def read_resource(self, uri: str, *, timeout: float = 30.0) -> str:
        self._ensure_ready()
        if self._via_broker:
            response = self._broker_rpc({"op": "read_resource", "uri": uri}, timeout)
            if not response.get("ok"):
                raise PmmsProtocolError(f"read_resource broker error: {response!r}"[:300])
            return response.get("text", "")
        result = self._submit(
            lambda session: asyncio.wait_for(session.read_resource(uri), timeout=timeout),
            timeout,
        )
        return result.contents[0].text

    def upload_file(
        self,
        local_path: Path,
        *,
        group_name: str | None = None,
        file_name: str | None = None,
    ) -> None:
        data = local_path.read_bytes()
        name = file_name or local_path.name
        chunks = [data[i : i + UPLOAD_CHUNK_BYTES] for i in range(0, len(data), UPLOAD_CHUNK_BYTES)]
        chunks = chunks or [b""]
        total = len(chunks)
        for index, chunk in enumerate(chunks):
            arguments: dict[str, Any] = {
                "file_name": name,
                "chunk_data": base64.b64encode(chunk).decode("ascii"),
                "is_last": index == total - 1,
            }
            if group_name:
                arguments["group_name"] = group_name
            self.call("upload_file", arguments, timeout=30.0)

    def download_file(self, path: str, *, timeout: float | None = None) -> bytes:
        text = self.call(
            "download_file", {"path": path}, timeout=timeout or self.config.download_timeout_s
        )
        payload = json.loads(text)
        return base64.b64decode(payload["data"])

    def start_job(
        self, tool: str, arguments: dict[str, Any], *, timeout: float | None = None
    ) -> str:
        text = self.call(tool, arguments, timeout=timeout)
        match = _JOB_ID_RE.search(text)
        if not match:
            raise MeqlabToolError(None, f"{tool} returned no Job ID: {text[:200]}", text)
        return match.group(1)

    def poll_job(self, job_id: str, *, timeout: float | None = None) -> tuple[str, str]:
        """Poll until the job leaves RUNNING; return `(status, raw_text)`."""

        timeout = timeout or self.config.job_timeout_s
        deadline = time.monotonic() + timeout
        while True:
            text = self.call("get_job_status", {"job_id": job_id}, timeout=15.0)
            match = _JOB_STATUS_RE.search(text)
            status = match.group(1) if match else "UNKNOWN"
            if status != "RUNNING":
                return status, text
            if time.monotonic() > deadline:
                raise MeqlabToolError(
                    None, f"job {job_id} still RUNNING after {timeout:.0f}s", text
                )
            time.sleep(self.config.job_poll_interval_s)

    # -- internals ---------------------------------------------------------

    def _ensure_ready(self) -> None:
        if self._closed.is_set():
            raise PmmsProtocolError("PMMS client is closed")
        if not self._ready.is_set():
            self.start()

    def _call_once(self, name: str, arguments: dict[str, Any], timeout: float) -> str:
        self._ensure_ready()
        if name not in self._tool_names:
            raise PmmsProtocolError(f"PMMS does not expose tool {name!r}")
        if self._via_broker:
            response = self._broker_rpc(
                {"op": "call_tool", "name": name, "arguments": arguments}, timeout
            )
            if not response.get("ok"):
                if response.get("error") == "broker response exceeds frame limit":
                    raise PmmsResponseTooLargeError(f"{name} broker error: {response!r}"[:300])
                raise PmmsProtocolError(f"{name} broker error: {response!r}"[:300])
            text = response.get("text", "")
            if response.get("is_error") and classify_tool_text(text) is None:
                raise PmmsProtocolError(f"{name} tool error: {text[:300]}")
            return text

        async def run(session):
            progress_guard = self.call_progress_guard
            async def invoke():
                if progress_guard is None:
                    return await session.call_tool(name, arguments)
                pending = asyncio.create_task(session.call_tool(name, arguments))
                try:
                    while True:
                        done, _ = await asyncio.wait((pending,), timeout=1.)
                        if done:
                            return pending.result()
                        progress_guard()
                finally:
                    if not pending.done():
                        pending.cancel()
                        try:
                            await pending
                        except asyncio.CancelledError:
                            pass
            try:
                result = await asyncio.wait_for(invoke(), timeout=timeout)
            except TimeoutError as exc:
                raise PmmsProtocolError(f"{name} timed out after {timeout:.0f}s") from exc
            if result.isError:
                text = result.content[0].text if result.content else ""
                if classify_tool_text(text) is None:
                    raise PmmsProtocolError(f"{name} tool error: {text[:300]}")
            elif not result.content:
                return ""
            else:
                text = result.content[0].text
            return text

        return self._submit(run, timeout)

    def _submit(self, function: Callable[[Any], Any], timeout: float) -> Any:
        self._ensure_ready()
        assert self._loop is not None and self._session is not None
        future = asyncio.run_coroutine_threadsafe(function(self._session), self._loop)
        try:
            return future.result(timeout=timeout + 30)
        except concurrent.futures.TimeoutError as exc:
            future.cancel()
            raise PmmsProtocolError(f"PMMS call did not finish within {timeout + 30:.0f}s") from exc

    def _thread_main(self) -> None:
        try:
            asyncio.run(self._serve())
        except Exception as exc:  # pragma: no cover - defensive
            if not self._ready.is_set():
                self._start_error = exc
                self._ready.set()

    async def _serve(self) -> None:
        from mcp import ClientSession
        from mcp.client.stdio import StdioServerParameters, stdio_client

        self._loop = asyncio.get_running_loop()
        self._serve_task = asyncio.current_task()
        self._stop_event = asyncio.Event()

        arguments = [
            "--local",
            "--meqlab-path",
            str(self.config.meqlab_path),
            "--port-start",
            str(self.config.port_start),
            "--port-end",
            str(self.config.port_end),
        ]
        if self.config.feature:
            arguments += ["--feature", self.config.feature]
        if self.config.prjdir:
            arguments += ["--prjdir", self.config.prjdir]
        params = StdioServerParameters(
            command=sys.executable if self.config.entry_script is not None else str(self.config.pmms_path),
            args=([str(self.config.entry_script)] if self.config.entry_script is not None else [])+arguments,
            cwd=str(self.config.pmms_path.parent),
            env={key:os.environ[key] for key in ('MEQLAB_HOME','PRIMARIUS_LICENSE_FILE',
                'MEQLAB_LAUNCH_ERROR_FILE', 'NANO_PMMS_SSH_CONFIG') if key in os.environ},
        )
        try:
            async with (
                stdio_client(params, errlog=self._stderr_file) as (read, write),
                ClientSession(read, write) as session,
            ):
                init = await asyncio.wait_for(
                    session.initialize(), timeout=self.config.initialize_timeout_s
                )
                info = getattr(init, "serverInfo", None)
                self._server_info = (
                    info.model_dump() if hasattr(info, "model_dump") else dict(info or {})
                )
                listing = await asyncio.wait_for(session.list_tools(), timeout=30.0)
                self._tool_names = {tool.name for tool in listing.tools}
                self._tool_schemas = {tool.name: tool.inputSchema for tool in listing.tools}
                self._session = session
                self._ready.set()
                # Keep the contexts open; callers drive work through
                # run_coroutine_threadsafe until close() sets _stop_event.
                await self._stop_event.wait()
        except BaseException as exc:
            if not self._ready.is_set():
                self._start_error = exc
                self._ready.set()

    def _audit(self, name: str, success: bool, elapsed: float, *, code: int | None = None,
               error: str | None = None) -> None:
        if self.audit is None:
            return
        details: dict[str, Any] = {
            "tool": name,
            "success": success,
            "elapsed_seconds": elapsed,
        }
        if code is not None:
            details["code"] = code
        if error is not None:
            details["error"] = error
        if self.device_id:
            details["device_id"] = self.device_id
        self.audit.log("mcp.call", **details)
