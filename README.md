# GPT-OSS-120b vLLM Worker for RunPod

Custom vLLM worker for deploying OpenAI's GPT-OSS-120b model on RunPod Serverless with **native MXFP4 quantization support** using **uv** for fast, reliable Python package management.

## ⚠️ Why This Custom Worker is Needed

The **standard vLLM images DO NOT support MXFP4 quantization** used by GPT-OSS models. You must use the special `vllm==0.10.1+gptoss` build installed via **uv** (as recommended by vLLM documentation). This solves the error:

```
Unknown quantization method: mxfp4
```

## What Makes This Solution Special

✅ Uses **uv** for fast, reliable package installation (vLLM's recommendation)  
✅ Installs the **special vLLM build** (`0.10.1+gptoss`) with MXFP4 support  
✅ Properly loads GPT-OSS-120b from your network volume  
✅ Maintains the MXFP4 quantization (63GB model size instead of 240GB)  
✅ Integrates with RunPod Serverless for scalable inference  
✅ Handles async scheduling for maximum GPU utilization

## Project Structure

```
.
├── Dockerfile              # Uses uv to install vLLM 0.10.1+gptoss
├── handler.py             # RunPod entry point
├── runpod.toml           # RunPod configuration
├── .dockerignore         # Docker ignore rules
├── .gitignore            # Git ignore rules
└── src/
    └── vllm_handler.py   # vLLM engine wrapper
```

## Quick Start

### 1. Prerequisites

-   RunPod account
-   Network volume with GPT-OSS-120b at `/runpod-volume/models/gpt-oss-120b`
-   GPU: H100 80GB or H200 80GB (recommended)

### 2. Deploy via GitHub

```bash
# Create GitHub repo
git init
git add .
git commit -m "Initial commit: GPT-OSS vLLM worker with uv"
git remote add origin <your-repo-url>
git push -u origin main
```

Then in RunPod:

1. Go to Serverless → New Endpoint
2. Select "GitHub" source
3. Connect your repository
4. Configure environment variables (see below)
5. Select GPU: **H100 80GB** or **H200 80GB**
6. Attach network volume at `/runpod-volume`
7. Deploy!

### 3. Environment Variables

Configure in RunPod endpoint settings:

```env
MODEL_PATH=/runpod-volume/models/gpt-oss-120b
TENSOR_PARALLEL_SIZE=1
GPU_MEMORY_UTILIZATION=0.90
MAX_MODEL_LEN=32768
DTYPE=bfloat16
MAX_NUM_SEQS=512
```

#### For Multi-GPU (2x H100):

```env
TENSOR_PARALLEL_SIZE=2
GPU_MEMORY_UTILIZATION=0.90
MAX_MODEL_LEN=65536
MAX_NUM_SEQS=512
```

## API Usage

### Python Example

```python
import runpod

runpod.api_key = "your-api-key"
endpoint = runpod.Endpoint("YOUR_ENDPOINT_ID")

response = endpoint.run_sync({
    "input": {
        "prompt": "Explain quantum computing in simple terms:",
        "max_tokens": 256,
        "temperature": 0.7
    }
})

print(response["output"]["text"])
```

### cURL Example

```bash
curl -X POST https://api.runpod.ai/v2/YOUR_ENDPOINT_ID/runsync \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer YOUR_API_KEY" \
  -d '{
    "input": {
      "prompt": "Write a haiku about AI:",
      "max_tokens": 100,
      "temperature": 0.8
    }
  }'
```

### Response Format

```json
{
	"delayTime": 0,
	"executionTime": 1847,
	"id": "sync-abc123",
	"output": {
		"text": "Generated text here...",
		"tokens": 256,
		"finish_reason": "stop"
	},
	"status": "COMPLETED"
}
```

## Troubleshooting

### Error: "Unknown quantization method: mxfp4"

**Cause:** Wrong vLLM version

**Solution:** Verify Dockerfile uses uv to install the correct version:

```dockerfile
RUN uv pip install --pre vllm==0.10.1+gptoss \
    --extra-index-url https://wheels.vllm.ai/gpt-oss/ \
    --extra-index-url https://download.pytorch.org/whl/nightly/cu128 \
    --index-strategy unsafe-best-match
```

### Out of Memory (OOM)

Try reducing memory usage:

```env
MAX_MODEL_LEN=16384
GPU_MEMORY_UTILIZATION=0.85
MAX_NUM_SEQS=256
```

### Model Not Found

Verify your network volume:

```bash
ls /runpod-volume/models/gpt-oss-120b/
```

Should contain:

-   `config.json`
-   `model-00001-of-00015.safetensors` through `model-00015-of-00015.safetensors`
-   `tokenizer.json`
-   `tokenizer_config.json`

### Slow Cold Starts

**Solution:** Set minimum workers in RunPod:

-   Min Workers: **1** (keeps one instance warm)
-   Idle Timeout: **5 minutes**

## Performance Benchmarks

Expected on H100 80GB with MXFP4:

-   **Throughput:** ~800 tokens/sec
-   **Latency:** ~2.5s for 512 tokens
-   **Model size:** ~63 GB (vs 240 GB without MXFP4!)
-   **Memory usage:** ~73-78 GB total (model + KV cache)

## Why Use uv?

As per vLLM's official documentation, **uv** is recommended because:

✅ **Faster installations** - 10-100x faster than pip  
✅ **Better dependency resolution** - Handles complex GPU libraries correctly  
✅ **Reliable** - Ensures correct PyTorch and CUDA versions  
✅ **Recommended by vLLM** - Official guidance for GPT-OSS installation

## Advanced Configuration

### Maximum Throughput (2x H100)

```env
TENSOR_PARALLEL_SIZE=2
MAX_NUM_SEQS=512
GPU_MEMORY_UTILIZATION=0.92
```

### Lowest Latency (Single H100)

```env
TENSOR_PARALLEL_SIZE=1
MAX_NUM_SEQS=128
MAX_MODEL_LEN=16384
```

### Longest Context (Single H200)

```env
TENSOR_PARALLEL_SIZE=1
MAX_MODEL_LEN=65536
MAX_NUM_SEQS=256
GPU_MEMORY_UTILIZATION=0.95
```

## Memory Requirements

| Configuration      | Model        | KV Cache   | Total       | GPU Needed |
| ------------------ | ------------ | ---------- | ----------- | ---------- |
| Standard (32K ctx) | 63 GB        | ~10 GB     | ~73 GB      | H100 80GB  |
| Long context (64K) | 63 GB        | ~15 GB     | ~78 GB      | H200 80GB  |
| Multi-GPU (2x)     | 31.5 GB each | ~5 GB each | ~37 GB each | 2x H100    |

## Cost Optimization

-   **On-Demand:** Immediate availability, higher cost
-   **Spot:** 70% savings, may be interrupted
-   **Min Workers = 1:** Avoid cold start delays
-   **Auto-scaling:** Scale based on queue depth

## What's Next?

Potential improvements:

-   Add Harmony Response Format support
-   Implement tool calling
-   Add streaming support
-   Create OpenAI-compatible endpoint

## License

-   **Worker Code:** MIT License
-   **GPT-OSS-120b Model:** Apache 2.0 (by OpenAI)

## Support

Having issues? Check:

1. Verify `uv` installed vLLM correctly in logs
2. Confirm GPU is Ampere or newer (A100, H100, H200)
3. Ensure network volume is properly mounted
4. Review RunPod logs for detailed error messages

---

**Built with uv + vLLM for the RunPod community 🚀**
