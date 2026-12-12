# vLLM-Nex-N3

`vllm-nex-n3` is a [vLLM](https://github.com/vllm-project/vllm) plugin for serving Nex-N3 base models. It registers `NexN3ForCausalLM` and provides BF16 kernels for sparse attention, KV compression, and Identity HC.

## Supported Models

| Checkpoint | Weights | Training stage | Intended use |
|---|---|---|---|
| Nex-N3-266B-Base | [BF16](https://huggingface.co/nex-agi/Nex-N3-266B-Base) | After annealing, 15.8T tokens | Evaluation and post-training |
| Nex-N3-266B-Phase3 | [BF16](https://huggingface.co/nex-agi/Nex-N3-266B-Phase3) | Before annealing, 15.4T tokens | Continued pre-training and custom annealing |

Both checkpoints are pretrained base models. Use plain-text prompts with
[`/v1/completions`](#request).

## Model Introduction

Nex-N3-266B-Base is a mixture-of-experts (MoE) Transformer based on DeepSeek-V4-Flash. It activates **13.8B of its 265.4B parameters** per token. It was trained from scratch on 15.8T tokens up to a **1M-token context length**.

- **Hybrid attention.** The first two layers use sliding-window attention (SWA) with a 128-token window. The remaining 41 alternate between 21 compressed sparse attention (CSA) layers and 20 heavily compressed attention (HCA) layers.
- **Learned indexer.** In each CSA layer, a 64-head indexer with 128 dimensions per head selects up to 512 compressed positions per query.
- **Dense and MoE layers.** The first three layers use dense SwiGLU feed-forward networks. Each of the 40 MoE layers activates 6 of 256 routed experts and one shared expert per token.
- **Identity HC.** Identity hyper-connections maintain four parallel residual streams across all 43 layers.

See [Section 2 of the technical report](../report.pdf#page=4) and the
[training recipe](../README.md#model-architecture--training-recipe) for details.

## Install

Run these commands from the repository root.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install vllm==0.34.0
uv pip install ./vLLM-Nex-N3
```

vLLM loads `nex_n3` automatically through `vllm.general_plugins`.
If `vllm serve` reports that `NexN3ForCausalLM` is unsupported, check that `vllm-nex-n3` is installed in the same environment as vLLM and that `VLLM_PLUGINS` is unset or includes `nex_n3`.

## Serve

Run the following in the activated environment on a single node with eight GPUs. Each GPU runs one data-parallel attention replica. The MoE experts are distributed across all eight GPUs.

```bash
MODEL=nex-agi/Nex-N3-266B-Base
export OMP_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn

vllm serve "$MODEL" \
    --host 127.0.0.1 --port 8000 \
    --served-model-name nex-n3 \
    --api-server-count 8 \
    --seed 1234 \
    --load-format fastsafetensors \
    --dtype bfloat16 \
    --kv-cache-dtype bfloat16 \
    --data-parallel-size 8 \
    --tensor-parallel-size 1 \
    --enable-expert-parallel \
    --all2all-backend allgather_reducescatter \
    --enable-eplb \
    --eplb-config '{
        "window_size": 256,
        "step_interval": 512,
        "num_redundant_experts": 0,
        "use_async": true,
        "communicator": "symm_mem"
    }' \
    --max-model-len 1048576 \
    --max-num-batched-tokens 12288 \
    --max-num-seqs 64 \
    --enable-chunked-prefill \
    --enable-prefix-caching \
    --compilation-config '{
        "mode": 0,
        "cudagraph_mode": "FULL_DECODE_ONLY",
        "decode_cudagraph_capture_request_sizes": [
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
            20, 24, 28, 32, 40, 48, 56, 64
        ]
    }'
```

To serve Phase3, set `MODEL=nex-agi/Nex-N3-266B-Phase3`. You can also point `MODEL` to a local checkpoint directory. If the KV cache cannot fit the full 1M-token window, lower `--max-model-len` to fit your workload.

## Request

From another terminal, send a few-shot prompt to the server. The examples establish the answer format, and the newline stops generation after one answer.

```bash
curl -sS http://127.0.0.1:8000/v1/completions \
    -H 'Content-Type: application/json' \
    -d '{
        "model": "nex-n3",
        "prompt": "France -> Paris\nJapan -> Tokyo\nItaly ->",
        "temperature": 0,
        "max_tokens": 16,
        "stop": ["\n"]
    }'
```

Read the generated text from `choices[0].text`. If you change
`--served-model-name`, use the same value in the request's `model` field.

## Configuration Tips

- **Context length.** `--max-model-len` covers the prompt and generated tokens together. For example, with `--max-model-len 131072` and a 1,024-token completion budget, the prompt can contain up to 130,048 tokens.
- **Batching.** `--max-num-batched-tokens` sets the token budget per scheduling step. Chunked prefill lets longer prompts span multiple steps. `--max-num-seqs` limits the sequences scheduled per data-parallel rank.
- **Precision.** Use BF16 weights and activations. With `--dtype bfloat16`, both `--kv-cache-dtype auto` and `--kv-cache-dtype bfloat16` store the KV cache in BF16.
- **Expert load balancing.** `--enable-eplb` redistributes experts across GPUs based on observed routing load. The example uses a 256-step observation window and a 512-step rebalance interval.

## Testing

From the repository root, install the test dependencies in the same environment and run the plugin suite. CUDA kernel tests require a compatible GPU.

```bash
uv pip install "vllm==0.34.0" -e './vLLM-Nex-N3[test]'
.venv/bin/python -m pytest vLLM-Nex-N3/tests -v
```

## License

[Apache License 2.0](LICENSE)
