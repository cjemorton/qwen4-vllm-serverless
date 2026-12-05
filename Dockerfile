FROM vllm/vllm-openai:qwen4

# Install RunPod serverless SDK
RUN pip install --no-cache-dir runpod requests

# Copy handler
COPY handler.py /handler.py

# Default environment
ENV MODEL_NAME="OpenUncensored/Qwen4-35B-A3B-Uncensored" \
    TRUST_REMOTE_CODE="true" \
    ENABLE_PREFIX_CACHING="true" \
    KV_CACHE_DTYPE="nvfp4" \
    REASONING_PARSER="qwen4" \
    GPU_MEMORY_UTILIZATION="0.90" \
    MAX_MODEL_LEN="auto" \
    VLLM_USE_RUST_FRONTEND="1" \
    PYTHONUNBUFFERED=1

# Start the handler (which launches vLLM in the background)
CMD ["python", "-u", "/handler.py"]
