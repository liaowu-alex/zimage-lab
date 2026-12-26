"""Z-Image Lab stress test — concurrent load test for image generation API."""

import argparse
import asyncio
import math
import os
import statistics
import time
from collections import Counter

import httpx

PROMPTS = [
    "A majestic golden dragon perched on a crystal mountain peak, surrounded by swirling aurora borealis, cinematic lighting, fantasy art",
    "A futuristic cyberpunk city at night, neon signs reflecting on wet streets, flying cars, volumetric fog, ultra detailed",
    "A serene Japanese garden with cherry blossoms, koi pond, stone bridge, soft morning light, watercolor style",
    "An astronaut floating in deep space near a colorful nebula, Earth in the background, photorealistic, 8k",
    "A cozy cabin in a snowy forest, warm light glowing from windows, northern lights above, illustration style",
    "A steampunk clockwork owl with golden gears and brass feathers, sitting on ancient books, macro photography",
    "An underwater coral reef city with bioluminescent buildings, schools of tropical fish, crystal clear water",
    "A medieval knight standing on a cliff edge, dramatic sunset, armor reflecting light, epic fantasy painting",
]


async def send_request(session, url, req_id, prompt, width, height):
    """Send one generate request, return dict with metrics."""
    payload = {"prompt": prompt, "width": width, "height": height}
    t_start = time.monotonic()

    try:
        async with session.stream("POST", url, json=payload) as resp:
            status = resp.status_code
            stream = resp.aiter_bytes()
            chunk = await anext(stream, b"")
            ttfb = time.monotonic() - t_start
            size = len(chunk)
            async for block in stream:
                size += len(block)
            total_time = time.monotonic() - t_start
            error_msg = (
                chunk[:200].decode("utf-8", errors="replace") if status != 200 else ""
            )
    except (TimeoutError, httpx.TimeoutException):
        status = 0
        ttfb = time.monotonic() - t_start
        total_time = ttfb
        size = 0
        error_msg = "Timeout"
    except (httpx.HTTPError, OSError) as e:
        status = 0
        ttfb = time.monotonic() - t_start
        total_time = ttfb
        size = 0
        error_msg = str(e)[:200]

    return {
        "id": req_id,
        "status": status,
        "ttfb": ttfb,
        "total": total_time,
        "size": size,
        "error": error_msg,
    }


async def run_test(args):
    url = f"http://{args.host}:{args.port}/generate"
    key = os.environ.get("ZIMAGE_API_KEY")
    headers = {"X-API-Key": key} if key else {}
    async with httpx.AsyncClient(
        timeout=300,
        limits=httpx.Limits(max_connections=args.concurrency + 5),
        headers=headers,
        trust_env=False,
    ) as session:
        resp = await session.get(f"http://{args.host}:{args.port}/ready")
        if resp.status_code != 200 or not resp.json().get("ready"):
            raise RuntimeError("Server not ready. Check /health before testing.")

        print(f"\n  Concurrency: {args.concurrency}  |  Duration: {args.duration}s")
        print(
            f"  {'ID':>5}  {'Status':>6}  {'TTFB':>7}  {'Total':>7}  {'Size KB':>8}  {'Note'}"
        )
        print(f"  {'─' * 5}  {'─' * 6}  {'─' * 7}  {'─' * 7}  {'─' * 8}  {'─' * 35}")

        results = []
        start = time.monotonic()
        t_end = start + args.duration
        req_counter = 0
        pending = set()

        # Launch initial batch
        for i in range(args.concurrency):
            req_counter += 1
            prompt = PROMPTS[req_counter % len(PROMPTS)]
            task = asyncio.create_task(
                send_request(session, url, req_counter, prompt, args.width, args.height)
            )
            pending.add(task)

        # Process completions and launch replacements
        while pending:
            done, pending = await asyncio.wait(
                pending, return_when=asyncio.FIRST_COMPLETED
            )

            for task in done:
                r = task.result()
                results.append(r)

                status_str = str(r["status"]) if r["status"] else "ERR"
                note = ""
                if r["status"] == 200:
                    note = ""
                elif r["status"] == 429:
                    note = "queue full"
                elif r["status"] == 503:
                    note = "warming up"
                else:
                    note = r["error"][:35]

                print(
                    f"  {r['id']:>5}  {status_str:>6}  {r['ttfb']:>6.2f}s  "
                    f"{r['total']:>6.2f}s  {r['size'] / 1024:>7.0f}  {note}"
                )

                # Launch replacement if time remains
                if time.monotonic() < t_end:
                    req_counter += 1
                    prompt = PROMPTS[req_counter % len(PROMPTS)]
                    new_task = asyncio.create_task(
                        send_request(
                            session, url, req_counter, prompt, args.width, args.height
                        )
                    )
                    pending.add(new_task)

    elapsed = time.monotonic() - start
    # ── Report ──
    times_200 = [r["total"] for r in results if r["status"] == 200]
    ttfbs_200 = [r["ttfb"] for r in results if r["status"] == 200]
    sizes_200 = [r["size"] for r in results if r["status"] == 200]
    status_counts = Counter(r["status"] for r in results)
    total = len(results)
    success = len(times_200)
    rejected = status_counts.get(429, 0)
    unavailable = status_counts.get(503, 0)
    other = total - success - rejected - unavailable

    print("\n" + "=" * 70)
    print("  STRESS TEST REPORT")
    print("=" * 70)
    print(f"  Target:       {args.host}:{args.port}")
    print(f"  Concurrency:  {args.concurrency}")
    print(f"  Duration including final responses: {elapsed:.2f}s")
    print(f"  Total Reqs:   {total}")
    print("-" * 70)
    print(f"  Success (200):     {success:>4}  ({success / max(total, 1) * 100:.1f}%)")
    print(
        f"  Rejected (429):    {rejected:>4}  ({rejected / max(total, 1) * 100:.1f}%)"
    )
    print(
        f"  Unavailable (503): {unavailable:>4}  ({unavailable / max(total, 1) * 100:.1f}%)"
    )
    print(f"  Other Errors:      {other:>4}  ({other / max(total, 1) * 100:.1f}%)")
    print("-" * 70)

    if times_200:
        times_200.sort()
        avg = sum(times_200) / len(times_200)
        p50 = statistics.median(times_200)
        p90 = times_200[math.ceil(len(times_200) * 0.90) - 1]
        p95 = times_200[math.ceil(len(times_200) * 0.95) - 1]
        p99 = times_200[math.ceil(len(times_200) * 0.99) - 1]
        print(f"  Response Time (200 OK, {len(times_200)} requests):")
        print(f"    Min:     {times_200[0]:>8.2f}s")
        print(f"    Average: {avg:>8.2f}s")
        print(f"    P50:     {p50:>8.2f}s")
        print(f"    P90:     {p90:>8.2f}s")
        print(f"    P95:     {p95:>8.2f}s")
        print(f"    P99:     {p99:>8.2f}s")
        print(f"    Max:     {times_200[-1]:>8.2f}s")
        print("-" * 70)

    if ttfbs_200:
        print(f"  Avg TTFB:          {sum(ttfbs_200) / len(ttfbs_200):.2f}s")
        print(f"  Avg image size:    {sum(sizes_200) / len(sizes_200) / 1024:.0f} KB")
        print("-" * 70)

    if rejected > 0:
        print(
            f"  ⚠️  {rejected} requests rejected (429) — GPU saturated, queue full (max=5)"
        )
    if unavailable > 0:
        print(f"  ⚠️  {unavailable} requests got 503")
    if success > 0:
        avg = sum(times_200) / len(times_200)
        print(
            f"  ✅ Avg HTTP latency: {avg:.2f}s/image  |  ~{success / elapsed:.1f} req/s"
        )
    print("=" * 70)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Z-Image Lab stress test")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2028)
    parser.add_argument("-c", "--concurrency", type=int, default=3)
    parser.add_argument("-d", "--duration", type=int, default=30)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    args = parser.parse_args(argv)
    if min(args.concurrency, args.duration) < 1:
        parser.error("concurrency and duration must be positive")
    try:
        asyncio.run(run_test(args))
    except httpx.HTTPError as exc:
        raise RuntimeError(f"Cannot reach API: {exc}") from exc


if __name__ == "__main__":
    main()
