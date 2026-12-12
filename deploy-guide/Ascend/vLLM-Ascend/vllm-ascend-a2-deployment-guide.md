# Nex-N3-266B-Base A2部署指南（vLLM-Ascend）

## 1. 硬件与软件栈信息

### 硬件
- **加速卡**：16 × 昇腾 Ascend 910B2C（单卡 HBM 64 GiB）
- **CPU 架构**：x86_64（Intel Xeon Platinum 8468）
- **操作系统**：openEuler 24.03 sp4（内核 6.6.0）
- **容器运行时**：podman

### 软件栈
| 组件 | 版本 |
|---|---|---|
| vLLM-Ascend | v0.34.0rc1 （NEX 3.0 适配）| 
| CANN | 9.3.0 | 
| 驱动 | 25.0.rc1.1 | 

---

## 2. 镜像与权重获取

```bash
podman pull quay.io/atlas-project/inference:nex-n3-266b-base-910b-vllm

modelscope download --model nex-agi/Nex-N3-266B-Base --local_dir /home/nex_home/models/Nex-N3-266B-Base
modelscope download --model joiin0392/Nex-N3-266B-Base-w8a8 --local_dir /home/nex_home/models/Nex-N3-266B-Base-w8a8
```
---

## 3. BF16 模型部署

容器内执行（已验证通过，health 200 + 推理正常）：

```bash
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=10
export HCCL_OP_EXPANSION_MODE=AIV
export VLLM_WORKER_MULTIPROC_METHOD=spawn

vllm serve /home/nex_home/models/Nex-N3-266B-Base \
  --host 0.0.0.0 --port 8010 \
  --served-model-name Nex-N3-266B-Base \
  --trust-remote-code \
  --dtype bfloat16 \
  --data-parallel-size 2 \
  --tensor-parallel-size 8 \
  --data-parallel-size-local 2 \
  --enable-expert-parallel \
  --enable-chunked-prefill \
  --max-model-len 1048576 \
  --max-num-seqs 32 \
  --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.92 \
  --block-size 128 \
  --safetensors-load-strategy prefetch \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --no-disable-hybrid-kv-cache-manager
```

---

## 4. W8A8 模型部署

容器内执行（已验证通过，health 200 + 推理正常）：

```bash
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=10
export HCCL_OP_EXPANSION_MODE=AIV
export VLLM_WORKER_MULTIPROC_METHOD=spawn

vllm serve /home/nex_home/models/Nex-N3-266B-Base-w8a8 \
  --host 0.0.0.0 --port 8010 \
  --served-model-name Nex-N3-266B-Base-w8a8 \
  --trust-remote-code \
  --dtype bfloat16 \
  --data-parallel-size 1 \
  --tensor-parallel-size 8 \
  --pipeline-parallel-size 2 \
  --enable-expert-parallel \
  --enable-chunked-prefill \
  --max-model-len 65792 \
  --max-num-seqs 512 \
  --max-num-batched-tokens 16384 \
  --gpu-memory-utilization 0.89 \
  --block-size 128 \
  --quantization ascend \
  --safetensors-load-strategy prefetch \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --no-disable-hybrid-kv-cache-manager
```


快速验证：
```bash
curl -s http://127.0.0.1:8010/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Nex-N3-266B-Base-w8a8","prompt":"法国首都是哪里","max_tokens":256,"temperature":0, "repetition_penalty": 1.15}'
```

---