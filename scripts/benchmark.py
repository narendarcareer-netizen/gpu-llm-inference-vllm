#!/usr/bin/env python3
"""Benchmark the gateway: TTFT, latency, tokens/sec.

    python scripts/benchmark.py --requests 20 --concurrency 4

Prints which engine answered first (from /engine/info) so mock
numbers are never mistaken for GPU numbers.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time

import httpx


async def one_request(client: httpx.AsyncClient, url: str, max_tokens: int) -> dict:
    payload = {
        "messages": [{"role": "user", "content": "Explain continuous batching in one paragraph."}],
        "max_tokens": max_tokens,
        "stream": True,
    }
    started = time.perf_counter()
    ttft: float | None = None
    chunks = 0
    async with client.stream("POST", f"{url}/v1/chat/completions", json=payload) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if not line.startswith("data:") or line.strip() == "data: [DONE]":
                continue
            if ttft is None:
                ttft = time.perf_counter() - started
            chunks += 1
    return {
        "ttft_s": ttft or 0.0,
        "latency_s": time.perf_counter() - started,
        "chunks": chunks,
    }


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--requests", type=int, default=20)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=128)
    args = parser.parse_args()

    # trust_env=False: ambient proxy settings must not reroute these.
    async with httpx.AsyncClient(timeout=300, trust_env=False) as client:
        info = (await client.get(f"{args.url}/engine/info")).json()
        print(f"engine={info.get('engine')} model={info.get('model')} device={info.get('device')}")

        semaphore = asyncio.Semaphore(args.concurrency)

        async def bounded():
            async with semaphore:
                return await one_request(client, args.url, args.max_tokens)

        started = time.perf_counter()
        results = await asyncio.gather(*[bounded() for _ in range(args.requests)])
        wall = time.perf_counter() - started

    ttfts = [r["ttft_s"] for r in results]
    latencies = [r["latency_s"] for r in results]
    total_tokens = sum(r["chunks"] for r in results)

    def pct(values: list[float], p: float) -> float:
        ordered = sorted(values)
        idx = min(len(ordered) - 1, int(round(p / 100 * (len(ordered) - 1))))
        return ordered[idx]

    print(json.dumps({
        "requests": len(results),
        "concurrency": args.concurrency,
        "wall_seconds": round(wall, 2),
        "ttft_p50_s": round(statistics.median(ttfts), 3),
        "ttft_p95_s": round(pct(ttfts, 95), 3),
        "latency_p50_s": round(statistics.median(latencies), 3),
        "latency_p95_s": round(pct(latencies, 95), 3),
        "throughput_tokens_per_s": round(total_tokens / wall, 1) if wall else 0,
    }, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
