# Nex-N3-266B-Base A5部署指南（vLLM-Ascend）

## 1. 硬件与软件栈信息

### 硬件
- **加速卡**：8 × 昇腾 Ascend 950DT（单卡 HBM 96 GiB）
- **CPU 架构**：aarch64（ARM64）
- **操作系统**：openEuler 24.03 sp4（内核 6.6.0）
- **容器运行时**：podman

### 软件栈
| 组件 | 版本 |
|---|---|---|
| vLLM-Ascend | v0.34.0rc1-a5 （nex n3 适配）|
| CANN | 9.3.0 | 

---

## 2. 镜像与权重获取

```bash
podman pull quay.io/atlas-project/inference:nex-n3-266b-base-950-vllm

modelscope download --model nex-agi/Nex-N3-266B-Base --local_dir /home/nex_home/models/Nex-N3-266B-Base
modelscope download --model joiin0392/Nex-N3-266B-Base-w8a8 --local_dir /home/nex_home/models/Nex-N3-266B-Base-w8a8
```
---

## 3. 启动容器

```bash
#!/usr/bin/env bash
set -e
name=nex_vllm
image=quay.io/atlas-project/inference:nex-n3-266b-base-950-vllm

podman pull --platform linux/arm64 "$image"

podman run --rm -d --pull=never --name "$name" \
  --network host --workdir /nex_home --shm-size=512g --pids-limit=8192 --privileged \
  -e ASCEND_VISIBLE_DEVICES=0-7 \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v /usr/local/sbin/npu-smi:/usr/local/bin/npu-smi:ro \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  -v /home/nex_home/models:/data/weights:ro \
  -v /home/nex_home:/nex_home \
  "$image" sleep infinity >/dev/null

echo "image $image started successfully (container: $name)"
exec podman exec -it "$name" bash
```
---

## 4. BF16 模型部署

```bash
#!/usr/bin/env bash
set -e
export VLLM_USE_V2_MODEL_RUNNER=1 OMP_PROC_BIND=false OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 TASK_QUEUE_ENABLE=1
export HCCL_OP_EXPANSION_MODE=CCU_SCHED HCCL_BUFFSIZE=1024 VLLM_USE_FASTOKENS=1
export VLLM_SERVER_DEV_MODE=1
exec vllm serve /nex_home/models/Nex-N3-266B-Base \
  --host 127.0.0.1 --port 18081 --api-server-count 1 \
  --served-model-name Nex-N3-266B-Base-bf16 \
  --trust-remote-code --dtype bfloat16 \
  --data-parallel-size 8 --pipeline-parallel-size 1 --tensor-parallel-size 1 \
  --prefill-context-parallel-size 1 --enable-expert-parallel --enable-chunked-prefill \
  --max-model-len 16384 --max-num-batched-tokens 4096 --max-num-seqs 2 \
  --gpu-memory-utilization 0.90 --block-size 32 --safetensors-load-strategy prefetch \
  --kv-cache-dtype fp8 --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --no-disable-hybrid-kv-cache-manager \
  --additional-config '{"enable_cpu_binding":"True","multistream_overlap_shared_expert":true,"enable_shared_expert_dp":true}'
```

---

## 5. W8A8 模型部署

```bash
#!/usr/bin/env bash
set -e
export VLLM_USE_V2_MODEL_RUNNER=1 OMP_PROC_BIND=false OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 TASK_QUEUE_ENABLE=1
export HCCL_OP_EXPANSION_MODE=CCU_SCHED HCCL_BUFFSIZE=1024 VLLM_USE_FASTOKENS=1
export VLLM_SERVER_DEV_MODE=1
exec vllm serve /nex_home/models/Nex-N3-266B-Base-w8a8 \
  --host 127.0.0.1 --port 18081 --api-server-count 1 \
  --served-model-name Nex-N3-266B-Base-w8a8 \
  --trust-remote-code --dtype bfloat16 --quantization ascend \
  --data-parallel-size 8 --pipeline-parallel-size 1 --tensor-parallel-size 1 \
  --prefill-context-parallel-size 1 --enable-expert-parallel --enable-chunked-prefill \
  --max-model-len 16384 --max-num-batched-tokens 4096 --max-num-seqs 2 \
  --gpu-memory-utilization 0.90 --block-size 32 --safetensors-load-strategy prefetch \
  --kv-cache-dtype fp8 --attention_config.indexer_kv_dtype fp8 --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --no-disable-hybrid-kv-cache-manager \
  --additional-config '{"enable_cpu_binding":"True","multistream_overlap_shared_expert":true,"enable_shared_expert_dp":true}'
```

快速验证：
```bash
curl -s http://127.0.0.1:18081/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Nex-N3-266B-Base-w8a8","prompt":"The capital of France is","max_tokens":16,"temperature":0}'
```

---