from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass, field
import json
import time
from typing import Any, Protocol
import uuid

from lite_paged_infer.engine.paged_engine import PagedLLMEngine, _AsyncDecodeInFlight
from lite_paged_infer.engine.request import GenerationRequest, RequestStatus, SamplingParams


class TokenizerLike(Protocol):
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]: ...
    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str: ...


@dataclass
class StreamDelta:
    text: str
    token_id: int | None
    finished: bool
    finish_reason: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0


@dataclass
class _ActiveStream:
    request: GenerationRequest
    queue: asyncio.Queue[StreamDelta]
    stop_strings: list[str] = field(default_factory=list)
    emitted_text: str = ""
    emitted_tokens: int = 0
    cancelled: bool = False


def _format_chat_prompt(tokenizer: Any, messages: list[dict[str, str]]) -> str:
    apply_fn = getattr(tokenizer, "apply_chat_template", None)
    if callable(apply_fn) and getattr(tokenizer, "chat_template", None):
        try:
            return str(apply_fn(messages, tokenize=False, add_generation_prompt=True))
        except Exception:
            pass
    parts: list[str] = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n")
    return "".join(parts)


class AsyncContinuousServingEngine:
    """Online continuous-batching driver streaming token deltas from PagedLLMEngine."""

    def __init__(
        self,
        engine: PagedLLMEngine,
        tokenizer: TokenizerLike,
        model_name: str = "lite-paged-infer",
    ) -> None:
        self.engine = engine
        self.tokenizer = tokenizer
        self.model_name = model_name
        self._inbox: asyncio.Queue[_ActiveStream] = asyncio.Queue()
        self._active: dict[str, _ActiveStream] = {}
        self._in_flight: _AsyncDecodeInFlight | None = None
        self._deferred_cancels: dict[str, GenerationRequest] = {}
        self._has_work = asyncio.Event()
        self._stop_event = asyncio.Event()
        self._loop_task: asyncio.Task[None] | None = None
        self._step_idx = 0
        self.total_requests_served = 0
        self.total_output_tokens = 0

    async def start(self) -> None:
        if self._loop_task is None or self._loop_task.done():
            self._stop_event.clear()
            self._loop_task = asyncio.create_task(self._driver_loop())

    async def stop(self) -> None:
        self._stop_event.set()
        self._has_work.set()
        if self._loop_task is not None:
            try:
                await self._loop_task
            except asyncio.CancelledError:
                pass
            self._loop_task = None
        if self._in_flight is not None:
            self._in_flight.event.synchronize()
            self._in_flight = None
        self._flush_deferred_cancels()
        for req_id in list(self._active.keys()):
            self.cancel_request(req_id)

    def _free_cancelled_request(self, req: GenerationRequest) -> None:
        sched = self.engine.scheduler
        if req in sched.running:
            sched.running.remove(req)
        try:
            sched.waiting.remove(req)
        except ValueError:
            pass
        self.engine.block_manager.free_sequence(req.request_id)
        req.status = RequestStatus.FINISHED

    def _flush_deferred_cancels(self) -> None:
        if not self._deferred_cancels:
            return
        for req in list(self._deferred_cancels.values()):
            self._free_cancelled_request(req)
        self._deferred_cancels.clear()

    def submit(
        self,
        prompt_token_ids: list[int],
        sampling_params: SamplingParams,
        stop_strings: list[str] | None = None,
        request_id: str | None = None,
    ) -> tuple[str, asyncio.Queue[StreamDelta]]:
        req_id = request_id or f"cmpl-{uuid.uuid4().hex[:12]}"
        req = GenerationRequest(
            request_id=req_id,
            prompt_token_ids=list(prompt_token_ids),
            sampling_params=sampling_params,
            arrival_time=time.perf_counter(),
        )
        queue: asyncio.Queue[StreamDelta] = asyncio.Queue()
        stream = _ActiveStream(
            request=req,
            queue=queue,
            stop_strings=[s for s in (stop_strings or []) if s],
        )
        self._inbox.put_nowait(stream)
        self._has_work.set()
        return req_id, queue

    def cancel_request(self, request_id: str) -> None:
        stream = self._active.pop(request_id, None)
        if stream is None:
            return
        stream.cancelled = True
        req = stream.request
        if self._in_flight is not None and any(
            r.request_id == request_id for r in self._in_flight.sampled_requests
        ):
            self._deferred_cancels[request_id] = req
            return
        self._free_cancelled_request(req)

    def health_snapshot(self) -> dict[str, Any]:
        allocator = self.engine.block_manager.allocator
        hit_rate = (
            allocator.prefix_cache_hits / allocator.prefix_cache_lookups
            if allocator.prefix_cache_lookups > 0
            else 0.0
        )
        return {
            "status": "ok",
            "model": self.model_name,
            "weight_quant": self.engine.weight_quant,
            "kv_quant": self.engine.kv_quant,
            "use_triton": self.engine.use_triton,
            "use_cuda_graph": self.engine.use_cuda_graph,
            "running_requests": len(self.engine.scheduler.running),
            "waiting_requests": len(self.engine.scheduler.waiting),
            "kv_utilization": round(self.engine.block_manager.memory_utilization(), 4),
            "prefix_cache_hit_rate": round(hit_rate, 4),
            "total_requests_served": self.total_requests_served,
            "total_output_tokens": self.total_output_tokens,
        }

    def _drain_inbox(self) -> None:
        while not self._inbox.empty():
            stream = self._inbox.get_nowait()
            if stream.cancelled:
                continue
            self._active[stream.request.request_id] = stream
            self.engine.scheduler.add_request(stream.request)

    def _emit_progress(
        self, defer_free_ids: set[str] | None = None
    ) -> list[GenerationRequest]:
        eos_id = self.engine.config.eos_token_id
        completed_ids: list[str] = []
        deferred_stops: list[GenerationRequest] = []

        for req_id, stream in list(self._active.items()):
            req = stream.request
            cur_len = len(req.output_token_ids)
            if cur_len == stream.emitted_tokens and not req.is_finished:
                continue

            decoded = self.tokenizer.decode(req.output_token_ids, skip_special_tokens=True)
            hit_stop = False
            if stream.stop_strings:
                cut_idx: int | None = None
                for stop_s in stream.stop_strings:
                    pos = decoded.find(stop_s)
                    if pos != -1 and (cut_idx is None or pos < cut_idx):
                        cut_idx = pos
                if cut_idx is not None:
                    decoded = decoded[:cut_idx]
                    hit_stop = True

            if hit_stop and not req.is_finished:
                req.status = RequestStatus.FINISHED
                req.finish_time = time.perf_counter()
                if defer_free_ids is not None and req_id in defer_free_ids:
                    deferred_stops.append(req)
                else:
                    self.engine.scheduler.finish_request(req)

            # Hold back any trailing suffix that is a proper prefix of a stop string so partial
            # stop markers never leak into SSE chunks before we know whether the stop completes.
            safe_end = len(decoded)
            if stream.stop_strings and not hit_stop and not req.is_finished:
                max_hold = max(len(s) for s in stream.stop_strings) - 1
                if max_hold > 0:
                    for hold in range(min(max_hold, len(decoded)), 0, -1):
                        tail = decoded[len(decoded) - hold :]
                        if any(s.startswith(tail) for s in stream.stop_strings):
                            safe_end = len(decoded) - hold
                            break

            emit_target = decoded[:safe_end]
            delta_text = emit_target[len(stream.emitted_text) :]
            new_tok_count = cur_len - stream.emitted_tokens
            if new_tok_count > 0:
                self.total_output_tokens += new_tok_count
            last_tok = req.output_token_ids[-1] if cur_len > 0 else None
            stream.emitted_text = emit_target
            stream.emitted_tokens = cur_len

            if req.is_finished:
                if hit_stop or (
                    not req.sampling_params.ignore_eos and last_tok is not None and last_tok == eos_id
                ):
                    reason = "stop"
                else:
                    reason = "length"
                stream.queue.put_nowait(
                    StreamDelta(
                        text=delta_text,
                        token_id=last_tok,
                        finished=True,
                        finish_reason=reason,
                        prompt_tokens=req.prompt_len,
                        completion_tokens=cur_len,
                    )
                )
                completed_ids.append(req_id)
                self.total_requests_served += 1
            elif delta_text:
                stream.queue.put_nowait(
                    StreamDelta(
                        text=delta_text,
                        token_id=last_tok,
                        finished=False,
                        prompt_tokens=req.prompt_len,
                        completion_tokens=cur_len,
                    )
                )

        for req_id in completed_ids:
            self._active.pop(req_id, None)
        return deferred_stops

    async def _driver_loop(self) -> None:
        while not self._stop_event.is_set():
            self._drain_inbox()
            if self._in_flight is not None:
                in_flight = self._in_flight
                can_overlap = self._inbox.empty() and not self._deferred_cancels
                next_plan = (
                    self.engine._try_plan_next_async_decode(in_flight)
                    if can_overlap
                    else None
                )
                if next_plan:
                    new_in_flight = self.engine._launch_async_decode_step(
                        next_plan, prev_in_flight=in_flight
                    )
                    self._in_flight = new_in_flight
                    defer_ids = {req.request_id for req, _ in next_plan}
                    deferred_eos = self.engine._drain_async_decode_step(
                        in_flight, defer_free_ids=defer_ids
                    )
                    deferred_stops = self._emit_progress(defer_free_ids=defer_ids)
                    deferred_all = {r.request_id: r for r in deferred_eos + deferred_stops}
                    if deferred_all:
                        new_in_flight.event.synchronize()
                        for r in deferred_all.values():
                            self.engine.scheduler.finish_request(r)
                        spec_tokens = self.engine._async_np_tokens[new_in_flight.buf_idx][
                            : new_in_flight.real_b
                        ].tolist()
                        keep_reqs: list[GenerationRequest] = []
                        keep_toks: list[int] = []
                        for r, tok in zip(new_in_flight.sampled_requests, spec_tokens):
                            if (
                                r.request_id not in deferred_all
                                and r.request_id not in self._deferred_cancels
                            ):
                                keep_reqs.append(r)
                                keep_toks.append(tok)
                        if keep_reqs:
                            self.engine._finalize_step(keep_reqs, keep_toks)
                            if self.engine.block_manager.allocator.enable_prefix_caching:
                                for r in keep_reqs:
                                    if not r.is_finished:
                                        self.engine.block_manager.sync_prefix_hashes(
                                            r.request_id, r.all_token_ids
                                        )
                        self._in_flight = None
                        self._flush_deferred_cancels()
                        self._emit_progress()
                        self._step_idx += 2
                        await asyncio.sleep(0)
                        continue
                    self._step_idx += 1
                    # Yield while new_in_flight runs on GPU so HTTP/SSE I/O overlaps with decode.
                    await asyncio.sleep(0)
                    continue

                self.engine._drain_async_decode_step(in_flight)
                self._in_flight = None
                self._flush_deferred_cancels()
                self._emit_progress()
                await asyncio.sleep(0)
                continue

            if not self.engine.scheduler.has_unfinished_requests():
                self._has_work.clear()
                self._drain_inbox()
                if not self.engine.scheduler.has_unfinished_requests():
                    await self._has_work.wait()
                    continue

            sched_out = self.engine.scheduler.schedule()
            if sched_out.is_empty:
                await asyncio.sleep(0)
                continue
            if self.engine._can_launch_async_decode(sched_out):
                self._in_flight = self.engine._launch_async_decode_step_from_sched(sched_out)
                self._step_idx += 1
                await asyncio.sleep(0)
                continue

            self.engine._execute_scheduled_step(sched_out, seed=self._step_idx)
            self._step_idx += 1
            self._emit_progress()
            # Yield control so incoming HTTP requests join the next batch and SSE frames flush.
            await asyncio.sleep(0)


class OpenAIHTTPServer:
    """Zero-dependency asyncio OpenAI-compatible HTTP/1.1 + SSE server."""

    def __init__(
        self,
        serving_engine: AsyncContinuousServingEngine,
        host: str = "127.0.0.1",
        port: int = 8000,
    ) -> None:
        self.serving = serving_engine
        self.host = host
        self.port = port
        self._server: asyncio.AbstractServer | None = None

    @property
    def bound_port(self) -> int:
        assert self._server is not None and self._server.sockets
        return int(self._server.sockets[0].getsockname()[1])

    async def start(self) -> None:
        await self.serving.start()
        self._server = await asyncio.start_server(self._handle_client, self.host, self.port)

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None
        await self.serving.stop()

    async def __aenter__(self) -> "OpenAIHTTPServer":
        await self.start()
        return self

    async def __aexit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        await self.stop()

    async def serve_forever(self) -> None:
        if self._server is None:
            await self.start()
        assert self._server is not None
        async with self._server:
            await self._server.serve_forever()

    @staticmethod
    async def _send_json(
        writer: asyncio.StreamWriter, status: int, reason: str, payload: dict[str, Any]
    ) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = (
            f"HTTP/1.1 {status} {reason}\r\n"
            "Content-Type: application/json; charset=utf-8\r\n"
            f"Content-Length: {len(body)}\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Connection: close\r\n\r\n"
        ).encode("ascii")
        writer.write(headers + body)
        await writer.drain()

    async def _handle_client(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            raw_head = await reader.readuntil(b"\r\n\r\n")
        except (asyncio.IncompleteReadError, asyncio.LimitOverrunError, ConnectionResetError):
            writer.close()
            return

        try:
            header_lines = raw_head.decode("iso-8859-1").split("\r\n")
            req_line = header_lines[0].split(" ")
            if len(req_line) < 2:
                await self._send_json(writer, 400, "Bad Request", {"error": "Malformed request"})
                return
            method, raw_path = req_line[0].upper(), req_line[1]
            path = raw_path.split("?", 1)[0]

            headers: dict[str, str] = {}
            for line in header_lines[1:]:
                if ":" in line:
                    k, v = line.split(":", 1)
                    headers[k.strip().lower()] = v.strip()

            content_len = int(headers.get("content-length", "0"))
            body_bytes = await reader.readexactly(content_len) if content_len > 0 else b""

            if method == "OPTIONS":
                resp = (
                    "HTTP/1.1 204 No Content\r\n"
                    "Access-Control-Allow-Origin: *\r\n"
                    "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                    "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
                    "Connection: close\r\n\r\n"
                ).encode("ascii")
                writer.write(resp)
                await writer.drain()
                return

            if method == "GET" and path == "/health":
                await self._send_json(writer, 200, "OK", self.serving.health_snapshot())
                return

            if method == "GET" and path == "/v1/models":
                await self._send_json(
                    writer,
                    200,
                    "OK",
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": self.serving.model_name,
                                "object": "model",
                                "created": int(time.time()),
                                "owned_by": "lite-paged-infer",
                            }
                        ],
                    },
                )
                return

            if method == "POST" and path in ("/v1/completions", "/v1/chat/completions"):
                try:
                    data = json.loads(body_bytes.decode("utf-8")) if body_bytes else {}
                except json.JSONDecodeError as exc:
                    await self._send_json(writer, 400, "Bad Request", {"error": f"Invalid JSON: {exc}"})
                    return
                is_chat = path == "/v1/chat/completions"
                await self._handle_generation(writer, data, is_chat=is_chat)
                return

            await self._send_json(writer, 404, "Not Found", {"error": f"Unknown route {method} {path}"})
        except Exception as exc:
            try:
                await self._send_json(writer, 500, "Internal Server Error", {"error": str(exc)})
            except Exception:
                pass
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass

    async def _handle_generation(
        self, writer: asyncio.StreamWriter, data: dict[str, Any], is_chat: bool
    ) -> None:
        if is_chat:
            messages = data.get("messages")
            if not isinstance(messages, list) or not messages:
                await self._send_json(writer, 400, "Bad Request", {"error": "'messages' must be a non-empty list"})
                return
            prompt_text = _format_chat_prompt(self.serving.tokenizer, messages)
        else:
            prompt = data.get("prompt", "")
            if isinstance(prompt, list):
                prompt = prompt[0] if prompt else ""
            if not isinstance(prompt, str) or not prompt:
                await self._send_json(writer, 400, "Bad Request", {"error": "'prompt' must be a non-empty string"})
                return
            prompt_text = prompt

        prompt_ids = self.serving.tokenizer.encode(prompt_text, add_special_tokens=False)
        if not prompt_ids:
            prompt_ids = [0]

        max_tokens = int(data.get("max_tokens", 64))
        temperature = float(data.get("temperature", 0.0))
        top_p = float(data.get("top_p", 1.0))
        ignore_eos = bool(data.get("ignore_eos", False))
        stream = bool(data.get("stream", False))
        raw_stop = data.get("stop")
        if isinstance(raw_stop, str):
            stop_strings = [raw_stop]
        elif isinstance(raw_stop, list):
            stop_strings = [str(s) for s in raw_stop if s]
        else:
            stop_strings = []

        params = SamplingParams(
            max_new_tokens=max(1, max_tokens),
            temperature=max(0.0, temperature),
            top_p=min(1.0, max(1e-5, top_p)),
            ignore_eos=ignore_eos,
        )
        prefix = "chatcmpl" if is_chat else "cmpl"
        req_id = f"{prefix}-{uuid.uuid4().hex[:12]}"
        created = int(time.time())
        model_id = str(data.get("model") or self.serving.model_name)

        req_id, q = self.serving.submit(
            prompt_token_ids=prompt_ids,
            sampling_params=params,
            stop_strings=stop_strings,
            request_id=req_id,
        )

        if not stream:
            chunks: list[str] = []
            last_delta: StreamDelta | None = None
            try:
                while True:
                    delta = await q.get()
                    if delta.text:
                        chunks.append(delta.text)
                    last_delta = delta
                    if delta.finished:
                        break
            except asyncio.CancelledError:
                self.serving.cancel_request(req_id)
                raise

            full_text = "".join(chunks)
            finish_reason = last_delta.finish_reason if last_delta else "stop"
            prompt_toks = last_delta.prompt_tokens if last_delta else len(prompt_ids)
            comp_toks = last_delta.completion_tokens if last_delta else 0

            if is_chat:
                resp = {
                    "id": req_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": model_id,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": full_text},
                            "finish_reason": finish_reason,
                        }
                    ],
                    "usage": {
                        "prompt_tokens": prompt_toks,
                        "completion_tokens": comp_toks,
                        "total_tokens": prompt_toks + comp_toks,
                    },
                }
            else:
                resp = {
                    "id": req_id,
                    "object": "text_completion",
                    "created": created,
                    "model": model_id,
                    "choices": [
                        {
                            "index": 0,
                            "text": full_text,
                            "finish_reason": finish_reason,
                        }
                    ],
                    "usage": {
                        "prompt_tokens": prompt_toks,
                        "completion_tokens": comp_toks,
                        "total_tokens": prompt_toks + comp_toks,
                    },
                }
            await self._send_json(writer, 200, "OK", resp)
            return

        # Real-time Server-Sent Events (SSE) token streaming
        sse_headers = (
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream; charset=utf-8\r\n"
            "Cache-Control: no-cache\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Connection: close\r\n\r\n"
        ).encode("ascii")
        writer.write(sse_headers)
        await writer.drain()

        first_chunk = True
        try:
            while True:
                delta = await q.get()
                if is_chat:
                    delta_obj: dict[str, Any] = {}
                    if first_chunk:
                        delta_obj["role"] = "assistant"
                        first_chunk = False
                    if delta.text:
                        delta_obj["content"] = delta.text
                    frame = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id,
                        "choices": [
                            {
                                "index": 0,
                                "delta": delta_obj,
                                "finish_reason": delta.finish_reason if delta.finished else None,
                            }
                        ],
                    }
                else:
                    frame = {
                        "id": req_id,
                        "object": "text_completion",
                        "created": created,
                        "model": model_id,
                        "choices": [
                            {
                                "index": 0,
                                "text": delta.text,
                                "finish_reason": delta.finish_reason if delta.finished else None,
                            }
                        ],
                    }
                line = f"data: {json.dumps(frame, ensure_ascii=False)}\n\n".encode("utf-8")
                writer.write(line)
                await writer.drain()
                if delta.finished:
                    break
            writer.write(b"data: [DONE]\n\n")
            await writer.drain()
        except (ConnectionResetError, BrokenPipeError, asyncio.CancelledError):
            self.serving.cancel_request(req_id)


def main() -> None:
    import torch
    from transformers import AutoTokenizer

    from lite_paged_infer.model.awq import DEFAULT_AWQ_CALIB_TEXTS
    from lite_paged_infer.model.hf_loader import load_hf_weights

    parser = argparse.ArgumentParser(description="lite-paged-infer OpenAI-compatible HTTP/SSE server")
    parser.add_argument("--model-dir", type=str, required=True, help="Local HF checkpoint directory")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", type=str, default="float16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--weight-quant", type=str, default="none", choices=["none", "int8", "int4_awq"])
    parser.add_argument("--kv-quant", type=str, default="none", choices=["none", "int8", "int8_had"])
    parser.add_argument("--num-blocks", type=int, default=512)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--max-num-seqs", type=int, default=16)
    parser.add_argument("--speculative-draft-tokens", type=int, default=0)
    parser.add_argument("--no-triton", action="store_true")
    parser.add_argument("--no-cuda-graph", action="store_true")
    args = parser.parse_args()

    dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    model = load_hf_weights(args.model_dir, device=args.device, dtype=dtype_map[args.dtype])
    calib_ids = [tokenizer.encode(t) for t in DEFAULT_AWQ_CALIB_TEXTS] if args.weight_quant == "int4_awq" else None
    use_triton = (not args.no_triton) and args.device.startswith("cuda")
    use_cuda_graph = (not args.no_cuda_graph) and use_triton

    engine = PagedLLMEngine(
        model=model,
        num_blocks=args.num_blocks,
        block_size=args.block_size,
        max_num_seqs=args.max_num_seqs,
        kv_quant=args.kv_quant,
        weight_quant=args.weight_quant,
        awq_calibration_tokens=calib_ids,
        speculative_draft_tokens=args.speculative_draft_tokens,
        use_triton=use_triton,
        use_cuda_graph=use_cuda_graph,
    )
    if use_cuda_graph:
        engine.warmup_cuda_graphs()

    serving = AsyncContinuousServingEngine(engine, tokenizer, model_name=args.model_dir)
    server = OpenAIHTTPServer(serving, host=args.host, port=args.port)
    print(f"Serving {args.model_dir} on http://{args.host}:{args.port} (weight_quant={args.weight_quant}, kv_quant={args.kv_quant})")
    try:
        asyncio.run(server.serve_forever())
    except KeyboardInterrupt:
        pass
    finally:
        engine.close()


if __name__ == "__main__":
    main()
