"""
RunPod serverless handler for Qwen4 on the official day-0 vLLM image.
Starts vLLM in the background, then proxies OpenAI-compatible requests.
"""
import os
import subprocess
import time
import runpod
import requests
from threading import Thread

VLLM_PORT = 8000
VLLM_URL = f"http://127.0.0.1:{VLLM_PORT}"

def start_vllm():
    model = os.getenv("MODEL_NAME", "OpenUncensored/Qwen4-35B-A3B-Uncensored")
    cmd = [
        "vllm", "serve", model,
        "--host", "0.0.0.0",
        "--port", str(VLLM_PORT),
        "--trust-remote-code",
        "--enable-prefix-caching",
        "--kv-cache-dtype", os.getenv("KV_CACHE_DTYPE", "nvfp4"),
        "--reasoning-parser", os.getenv("REASONING_PARSER", "qwen4"),
        "--gpu-memory-utilization", os.getenv("GPU_MEMORY_UTILIZATION", "0.90"),
        "--max-model-len", os.getenv("MAX_MODEL_LEN", "auto"),
    ]
    print("Starting vLLM:", " ".join(cmd))
    subprocess.Popen(cmd)

def wait_for_vllm(timeout=900):
    start = time.time()
    while time.time() - start < timeout:
        try:
            r = requests.get(f"{VLLM_URL}/health", timeout=5)
            if r.status_code == 200:
                print("vLLM is healthy")
                return True
        except Exception:
            pass
        time.sleep(5)
    raise RuntimeError("vLLM failed to become healthy")

def handler(job):
    """Proxy a chat completion request to the local vLLM server."""
    inp = job.get("input", {})
    messages = inp.get("messages", [])
    if not messages:
        return {"error": "messages required"}

    payload = {
        "model": os.getenv("MODEL_NAME"),
        "messages": messages,
        "max_tokens": inp.get("max_tokens", 512),
        "temperature": inp.get("temperature", 0.7),
        "top_p": inp.get("top_p", 0.9),
        "stream": False,
    }
    for k in ("top_k", "repetition_penalty", "stop", "seed"):
        if k in inp:
            payload[k] = inp[k]

    try:
        r = requests.post(
            f"{VLLM_URL}/v1/chat/completions",
            json=payload,
            timeout=300,
        )
        r.raise_for_status()
        return r.json()
    except Exception as e:
        return {"error": str(e)}

# Start vLLM once when the worker boots
Thread(target=start_vllm, daemon=True).start()
wait_for_vllm()

# Run the serverless handler
runpod.serverless.start({"handler": handler})
