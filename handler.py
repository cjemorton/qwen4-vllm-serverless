"""
RunPod serverless handler for Qwen4 on the official day-0 vLLM image.
Registers immediately so jobs are accepted; vLLM loads in the background.
"""
import os
import sys
import subprocess
import time
import runpod
import requests
from threading import Thread, Lock

# Unbuffered output so logs appear immediately
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

VLLM_PORT = 8000
VLLM_URL = f"http://127.0.0.1:{VLLM_PORT}"

vllm_ready = False
vllm_error = None
ready_lock = Lock()

def log(msg):
    print(f"[handler] {msg}", flush=True)

def start_vllm():
    global vllm_ready, vllm_error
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
    log(f"Starting vLLM: {' '.join(cmd)}")
    try:
        proc = subprocess.Popen(cmd, stdout=sys.stdout, stderr=sys.stderr)
        # Wait for health
        for i in range(180):  # up to 15 minutes
            try:
                r = requests.get(f"{VLLM_URL}/health", timeout=5)
                if r.status_code == 200:
                    with ready_lock:
                        vllm_ready = True
                    log("vLLM is healthy and ready")
                    return
            except Exception:
                pass
            if proc.poll() is not None:
                with ready_lock:
                    vllm_error = f"vLLM exited with code {proc.returncode}"
                log(vllm_error)
                return
            time.sleep(5)
        with ready_lock:
            vllm_error = "vLLM failed to become healthy within 15 minutes"
        log(vllm_error)
    except Exception as e:
        with ready_lock:
            vllm_error = str(e)
        log(f"Failed to start vLLM: {e}")

def is_ready():
    with ready_lock:
        return vllm_ready, vllm_error

def handler(job):
    """Proxy a chat completion request to the local vLLM server."""
    ready, err = is_ready()
    if not ready:
        if err:
            return {"error": f"Model failed to load: {err}"}
        return {"error": "Model is still loading. Retry in a few minutes."}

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

# Start vLLM in background immediately
Thread(target=start_vllm, daemon=True).start()
log("Handler starting (vLLM loading in background)")

# Register the serverless handler right away so jobs are accepted
runpod.serverless.start({"handler": handler})
