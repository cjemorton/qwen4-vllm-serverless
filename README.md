# Qwen4 Uncensored – Custom RunPod Serverless Worker

Scale-to-zero serverless endpoint for `OpenUncensored/Qwen4-35B-A3B-Uncensored`
using the official day-0 vLLM image (`vllm/vllm-openai:qwen4`).

## Deploy on RunPod
1. In the RunPod console go to **Serverless → New Endpoint**
2. Choose **Import Git Repository**
3. Select this repo (`cjemorton/qwen4-vllm-serverless`)
4. Set GPU to H100 / H200 (or ADA_80_PRO)
5. Set min workers = 0 (scale-to-zero), max = 1
6. Disk ≥ 150 GB
7. Optional env: `HF_TOKEN`, `MODEL_NAME`, `KV_CACHE_DTYPE=nvfp4`

First cold start downloads ~73 GB BF16 weights.
