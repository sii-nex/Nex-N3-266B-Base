# Nex-N3-266B-Base A5部署指南（SGLang-Ascend）

## 1. 硬件与软件栈信息

### 硬件
- **加速卡**：8 × 昇腾 Ascend 950DT（单卡 HBM 96 GiB）
- **CPU 架构**：aarch64（ARM64）
- **操作系统**：openEuler 24.03 sp4（内核 6.6.0）
- **容器运行时**：podman

### 软件栈
| 组件 | 版本 |
|---|---|---|
| SGLang | 0.5.21 适配 |  |
| CANN | 9.2.0 |

---

## 2. 镜像与权重获取

```bash
podman pull quay.io/atlas-project/inference:nex-n3-266b-base-950-sglang

modelscope download --model nex-agi/Nex-N3-266B-Base --local_dir /home/nex_home/models/Nex-N3-266B-Base
modelscope download --model joiin0392/Nex-N3-266B-Base-w8a8 --local_dir /home/nex_home/models/Nex-N3-266B-Base-w8a8

```
---

## 3. 启动容器


```bash
#!/usr/bin/env bash
set -e
name=nex_sglang
image=quay.io/atlas-project/inference:nex-n3-266b-base-950-sglang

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
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export OMP_PROC_BIND=false OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=1
export HCCL_OP_EXPANSION_MODE=CCU_SCHED HCCL_BUFFSIZE=1024
exec sglang serve \
  --model-path /nex_home/models/Nex-N3-266B-Base \
  --served-model-name Nex-N3-266B-Base-bf16 \
  --trust-remote-code --host 127.0.0.1 --port 18082 --dtype bfloat16 \
  --tensor-parallel-size 8 --ep-size 8 --data-parallel-size 1 \
  --mem-fraction-static 0.80 --kv-cache-dtype fp8_e4m3 --page-size 32 \
  --context-length 16384 --chunked-prefill-size 8192 \
  --max-prefill-tokens 8192 --max-running-requests 16 \
  --moe-a2a-backend ascend_ops \
  --disable-radix-cache --disable-prefill-cuda-graph --attention-backend ascend
```

---

## 5. W8A8 模型部署

```bash
#!/usr/bin/env bash
set -e
export SGLANG_ENABLE_FAST_INPUT_LOGPROBS=0
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=320
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export OMP_PROC_BIND=false OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=1
export HCCL_OP_EXPANSION_MODE=CCU_SCHED HCCL_BUFFSIZE=1024
exec sglang serve \
  --model-path /nex_home/models/Nex-N3-266B-Base-w8a8 \
  --served-model-name Nex-N3-266B-Base-w8a8 \
  --trust-remote-code --host 127.0.0.1 --port 18082 --dtype bfloat16 \
  --quantization modelslim \
  --tensor-parallel-size 8 --ep-size 8 --data-parallel-size 1 \
  --mem-fraction-static 0.80 --kv-cache-dtype fp8_e4m3 --page-size 32 \
  --context-length 16384 --chunked-prefill-size 16384 \
  --max-prefill-tokens 16384 --max-running-requests 192 \
  --moe-a2a-backend ascend_ops \
  --disable-radix-cache --disable-prefill-cuda-graph --attention-backend ascend
```

快速验证：
```bash
curl -s http://127.0.0.1:18082/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Nex-N3-266B-Base-w8a8","prompt":"The capital of France is","max_tokens":16,"temperature":0}'
```

---