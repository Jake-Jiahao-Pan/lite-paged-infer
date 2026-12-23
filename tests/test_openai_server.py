from __future__ import annotations

import asyncio
import json
import unittest

import torch

from lite_paged_infer.engine.paged_engine import PagedLLMEngine
from lite_paged_infer.kernels import TRITON_AVAILABLE
from lite_paged_infer.model.config import ModelConfig
from lite_paged_infer.model.llama import DecoderCausalLM
from lite_paged_infer.server import AsyncContinuousServingEngine, OpenAIHTTPServer


class _CharByteTokenizer:
    """Deterministic ASCII byte tokenizer (vocab 128) for fast, offline HTTP/SSE tests."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [min(ord(ch), 125) for ch in text] or [32]

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        chars = []
        for tid in token_ids:
            if skip_special_tokens and tid in (0, 1, 2):
                continue
            chars.append(chr(32 + (tid % 90)))
        return "".join(chars)


async def _http_request(
    host: str,
    port: int,
    method: str,
    path: str,
    payload: dict | None = None,
) -> tuple[int, dict[str, str], bytes]:
    reader, writer = await asyncio.open_connection(host, port)
    body = json.dumps(payload).encode("utf-8") if payload is not None else b""
    req = (
        f"{method} {path} HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        "Content-Type: application/json\r\n"
        f"Content-Length: {len(body)}\r\n"
        "Connection: close\r\n\r\n"
    ).encode("ascii") + body
    writer.write(req)
    await writer.drain()
    raw = await reader.read()
    writer.close()
    await writer.wait_closed()

    head, resp_body = raw.split(b"\r\n\r\n", 1)
    lines = head.decode("iso-8859-1").split("\r\n")
    status = int(lines[0].split(" ")[1])
    headers: dict[str, str] = {}
    for ln in lines[1:]:
        if ":" in ln:
            k, v = ln.split(":", 1)
            headers[k.strip().lower()] = v.strip()
    return status, headers, resp_body


def _build_tiny_engine() -> PagedLLMEngine:
    cfg = ModelConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        eos_token_id=2,
    )
    model = DecoderCausalLM.from_random(cfg, device="cpu", dtype=torch.float32, seed=17)
    return PagedLLMEngine(
        model=model,
        num_blocks=64,
        block_size=8,
        max_num_seqs=8,
        max_num_batched_tokens=256,
        use_triton=False,
        use_cuda_graph=False,
    )


class TestOpenAIServer(unittest.TestCase):
    def test_health_models_and_404(self) -> None:
        async def _run() -> None:
            with _build_tiny_engine() as engine:
                serving = AsyncContinuousServingEngine(engine, _CharByteTokenizer(), model_name="tiny-test")
                async with OpenAIHTTPServer(serving, host="127.0.0.1", port=0) as srv:
                    port = srv.bound_port
                    st, _, body = await _http_request("127.0.0.1", port, "GET", "/health")
                    self.assertEqual(st, 200)
                    health = json.loads(body.decode("utf-8"))
                    self.assertEqual(health["status"], "ok")
                    self.assertEqual(health["model"], "tiny-test")

                    st, _, body = await _http_request("127.0.0.1", port, "GET", "/v1/models")
                    self.assertEqual(st, 200)
                    models = json.loads(body.decode("utf-8"))
                    self.assertEqual(models["data"][0]["id"], "tiny-test")

                    st, _, _ = await _http_request("127.0.0.1", port, "GET", "/nonexistent")
                    self.assertEqual(st, 404)

        asyncio.run(_run())

    def test_concurrent_completions_and_sse_streaming_parity(self) -> None:
        async def _run() -> None:
            with _build_tiny_engine() as engine:
                serving = AsyncContinuousServingEngine(engine, _CharByteTokenizer(), model_name="tiny-test")
                async with OpenAIHTTPServer(serving, host="127.0.0.1", port=0) as srv:
                    port = srv.bound_port

                    # Fire 4 concurrent non-streaming requests sharing a prefix
                    prompts = [
                        "PagedAttention manages blocks cleanly: req0",
                        "PagedAttention manages blocks cleanly: req1",
                        "PagedAttention manages blocks cleanly: req2",
                        "PagedAttention manages blocks cleanly: req3",
                    ]
                    resps = await asyncio.gather(
                        *[
                            _http_request(
                                "127.0.0.1",
                                port,
                                "POST",
                                "/v1/completions",
                                {"prompt": p, "max_tokens": 8, "temperature": 0.0, "ignore_eos": True},
                            )
                            for p in prompts
                        ]
                    )
                    non_stream_texts = []
                    for st, _, body in resps:
                        self.assertEqual(st, 200)
                        data = json.loads(body.decode("utf-8"))
                        self.assertEqual(data["object"], "text_completion")
                        self.assertEqual(data["usage"]["completion_tokens"], 8)
                        non_stream_texts.append(data["choices"][0]["text"])

                    # Re-run prompt[0] with real SSE streaming and verify exact text match
                    st, hdrs, raw_sse = await _http_request(
                        "127.0.0.1",
                        port,
                        "POST",
                        "/v1/completions",
                        {
                            "prompt": prompts[0],
                            "max_tokens": 8,
                            "temperature": 0.0,
                            "ignore_eos": True,
                            "stream": True,
                        },
                    )
                    self.assertEqual(st, 200)
                    self.assertIn("text/event-stream", hdrs.get("content-type", ""))
                    frames = [
                        ln[len("data: ") :]
                        for ln in raw_sse.decode("utf-8").splitlines()
                        if ln.startswith("data: ")
                    ]
                    self.assertGreaterEqual(len(frames), 2)
                    self.assertEqual(frames[-1], "[DONE]")
                    streamed = "".join(json.loads(f)["choices"][0]["text"] for f in frames[:-1])
                    self.assertEqual(streamed, non_stream_texts[0])

                    # Prefix cache hit rate > 0 and zero leaked KV blocks
                    self.assertEqual(engine.block_manager.memory_utilization(), 0.0)
                    self.assertGreater(engine.block_manager.allocator.prefix_cache_hits, 0)

        asyncio.run(_run())

    def test_chat_completions_sse_and_stop_sequence(self) -> None:
        async def _run() -> None:
            with _build_tiny_engine() as engine:
                serving = AsyncContinuousServingEngine(engine, _CharByteTokenizer(), model_name="tiny-chat")
                async with OpenAIHTTPServer(serving, host="127.0.0.1", port=0) as srv:
                    port = srv.bound_port
                    messages = [{"role": "user", "content": "Hello continuous batching"}]

                    st, _, body = await _http_request(
                        "127.0.0.1",
                        port,
                        "POST",
                        "/v1/chat/completions",
                        {"messages": messages, "max_tokens": 10, "temperature": 0.0, "ignore_eos": True},
                    )
                    self.assertEqual(st, 200)
                    full_resp = json.loads(body.decode("utf-8"))
                    full_text = full_resp["choices"][0]["message"]["content"]
                    self.assertEqual(full_resp["object"], "chat.completion")
                    self.assertEqual(full_resp["usage"]["completion_tokens"], 10)

                    # Stream chat completion with a stop string drawn from the middle of full_text
                    stop_tok = full_text[3:5]
                    st, _, raw_sse = await _http_request(
                        "127.0.0.1",
                        port,
                        "POST",
                        "/v1/chat/completions",
                        {
                            "messages": messages,
                            "max_tokens": 10,
                            "temperature": 0.0,
                            "ignore_eos": True,
                            "stop": stop_tok,
                            "stream": True,
                        },
                    )
                    self.assertEqual(st, 200)
                    frames = [
                        ln[len("data: ") :]
                        for ln in raw_sse.decode("utf-8").splitlines()
                        if ln.startswith("data: ")
                    ]
                    self.assertEqual(frames[-1], "[DONE]")
                    parsed = [json.loads(f) for f in frames[:-1]]
                    self.assertEqual(parsed[0]["choices"][0]["delta"].get("role"), "assistant")
                    self.assertEqual(parsed[-1]["choices"][0]["finish_reason"], "stop")
                    streamed_text = "".join(p["choices"][0]["delta"].get("content", "") for p in parsed)
                    self.assertEqual(streamed_text, full_text[: full_text.find(stop_tok)])
                    self.assertEqual(engine.block_manager.memory_utilization(), 0.0)

        asyncio.run(_run())

    @unittest.skipUnless(torch.cuda.is_available() and TRITON_AVAILABLE, "Requires CUDA and Triton")
    def test_cuda_graph_async_overlap_sse_and_stop(self) -> None:
        async def _run() -> None:
            cfg = ModelConfig(
                vocab_size=128,
                hidden_size=128,
                intermediate_size=256,
                num_hidden_layers=2,
                num_attention_heads=8,
                num_key_value_heads=2,
                max_position_embeddings=256,
                eos_token_id=2,
            )
            tok = _CharByteTokenizer()
            model_ref = DecoderCausalLM.from_random(cfg, device="cuda", dtype=torch.float16, seed=31)
            model_g = DecoderCausalLM.from_random(cfg, device="cuda", dtype=torch.float16, seed=31)

            with (
                PagedLLMEngine(
                    model_ref,
                    num_blocks=64,
                    block_size=16,
                    max_num_seqs=4,
                    use_triton=True,
                    use_cuda_graph=False,
                ) as eng_ref,
                PagedLLMEngine(
                    model_g,
                    num_blocks=64,
                    block_size=16,
                    max_num_seqs=4,
                    use_triton=True,
                    use_cuda_graph=True,
                ) as eng_g,
            ):
                eng_g.warmup_cuda_graphs()
                srv_ref = AsyncContinuousServingEngine(eng_ref, tok, model_name="cuda-ref")
                srv_g = AsyncContinuousServingEngine(eng_g, tok, model_name="cuda-graph")
                async with (
                    OpenAIHTTPServer(srv_ref, host="127.0.0.1", port=0) as s_ref,
                    OpenAIHTTPServer(srv_g, host="127.0.0.1", port=0) as s_g,
                ):
                    prompts = [
                        "Async CUDA graph serving test request zero",
                        "Async CUDA graph serving test request one",
                        "Async CUDA graph serving test request two",
                    ]
                    r_ref = await asyncio.gather(
                        *[
                            _http_request(
                                "127.0.0.1",
                                s_ref.bound_port,
                                "POST",
                                "/v1/completions",
                                {"prompt": p, "max_tokens": 12, "temperature": 0.0, "ignore_eos": True},
                            )
                            for p in prompts
                        ]
                    )
                    r_g = await asyncio.gather(
                        *[
                            _http_request(
                                "127.0.0.1",
                                s_g.bound_port,
                                "POST",
                                "/v1/completions",
                                {"prompt": p, "max_tokens": 12, "temperature": 0.0, "ignore_eos": True},
                            )
                            for p in prompts
                        ]
                    )
                    texts_ref = [json.loads(b.decode())["choices"][0]["text"] for _, _, b in r_ref]
                    texts_g = [json.loads(b.decode())["choices"][0]["text"] for _, _, b in r_g]
                    self.assertEqual(texts_g, texts_ref)

                    # Exercise deferred stop-string termination while async decode is overlapped
                    stop_tok = texts_g[0][4:6]
                    st, _, raw_sse = await _http_request(
                        "127.0.0.1",
                        s_g.bound_port,
                        "POST",
                        "/v1/completions",
                        {
                            "prompt": prompts[0],
                            "max_tokens": 12,
                            "temperature": 0.0,
                            "ignore_eos": True,
                            "stop": stop_tok,
                            "stream": True,
                        },
                    )
                    self.assertEqual(st, 200)
                    frames = [
                        ln[len("data: ") :]
                        for ln in raw_sse.decode("utf-8").splitlines()
                        if ln.startswith("data: ")
                    ]
                    self.assertEqual(frames[-1], "[DONE]")
                    streamed = "".join(json.loads(f)["choices"][0]["text"] for f in frames[:-1])
                    self.assertEqual(streamed, texts_g[0][: texts_g[0].find(stop_tok)])
                    self.assertEqual(eng_g.block_manager.memory_utilization(), 0.0)

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
