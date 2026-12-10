"""Answer the parity items with llama-server (GGUF Q8_0 + mmproj) on Colab.

Starts llama-server on the local GPU, sends the 20 parity items with the
harness prompt and the harness JSON schema constraint (mirroring the
constrained vLLM reference run), scores with the harness hit rule, and writes
a predictions JSONL that builds/parity.py compares against the bf16 rows.
"""

from __future__ import annotations

import argparse
import base64
import json
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any

from parity_harness import (
    load_harness,
    report,
    score_record,
    select_examples,
    write_jsonl,
)


def build_chat_request(
    prompt: str,
    image_b64: str,
    schema: dict[str, Any],
    max_tokens: int,
) -> dict[str, Any]:
    """One OpenAI chat request mirroring the harness: image first, greedy,
    schema-constrained JSON, thinking disabled."""
    return {
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{image_b64}"},
                    },
                    {"type": "text", "text": prompt},
                ],
            }
        ],
        "temperature": 0,
        "max_tokens": max_tokens,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "VisualLocalizerOutput", "schema": schema},
        },
        "chat_template_kwargs": {"enable_thinking": False},
    }


def extract_answer(response: dict[str, Any]) -> str:
    return str(response["choices"][0]["message"]["content"])


def wait_for_server(port: int, process: subprocess.Popen, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    url = f"http://127.0.0.1:{port}/health"
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"llama-server exited with code {process.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=5) as response:
                if response.status == 200:
                    return
        except OSError:
            time.sleep(5)
    raise RuntimeError(f"llama-server did not answer on {url} within {timeout}s")


def post_chat(port: int, request: dict[str, Any], timeout: float = 900) -> dict[str, Any]:
    body = json.dumps(request).encode("utf-8")
    http_request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(http_request, timeout=timeout) as response:
        return json.loads(response.read())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server-bin", type=Path, required=True)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--mmproj", type=Path, required=True)
    parser.add_argument("--subset", type=Path, required=True)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18080)  # 8080 is the Colab runtime proxy port
    parser.add_argument("--ctx-size", type=int, default=32768)
    parser.add_argument("--n-gpu-layers", type=int, default=99)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--startup-timeout", type=float, default=900)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    hs = load_harness()
    items = select_examples(hs, args.subset, args.count)

    command = [
        str(args.server_bin),
        "--model",
        str(args.gguf),
        "--mmproj",
        str(args.mmproj),
        "--port",
        str(args.port),
        "--ctx-size",
        str(args.ctx_size),
        "-ngl",
        str(args.n_gpu_layers),
    ]
    print(f"Starting llama-server: {' '.join(command)}", flush=True)
    process = subprocess.Popen(command)
    records = []
    try:
        wait_for_server(args.port, process, args.startup_timeout)
        for index, example in enumerate(items):
            image_path = hs.load_dataset_image(example)
            image_b64 = base64.b64encode(Path(image_path).read_bytes()).decode("ascii")
            prompt = hs.build_prompt(str(example["instruction"]))
            request = build_chat_request(prompt, image_b64, hs.GROUNDING_SCHEMA, args.max_new_tokens)
            answer = extract_answer(post_chat(args.port, request))
            record = score_record(hs, example, answer)
            records.append(record)
            print(
                f"{index + 1}/{len(items)} {record['id']} correct={record['correct']}",
                flush=True,
            )
    finally:
        process.terminate()
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()
    write_jsonl(args.out, records)
    report(records)


if __name__ == "__main__":
    main()
