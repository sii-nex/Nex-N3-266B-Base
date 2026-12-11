# Nex-N3-266B-Base-w8a8 A2部署指南（SGLang-Ascend）

## 1.硬件
- **NPU架构**：16 * Ascend 910B（HBM 64G）
- **CPU架构**：x86

## 2.软件镜像下载
docker pull quay.io/atlas-project/inference:nex-n3-266b-base-910b-sglang

## 3. 模型权重下载
modelscope download --model joiin0392/Nex-N3-266B-Base-w8a8 --local_dir ./Nex-N3-266B-Base-w8a8

## 4. 模型部署脚本
### 4.1 单机16卡910B机型部署：
注意修改脚本内的MODEL_PATH和NODE_IPS
```bash
#!/usr/bin/env bash
sysctl -w vm.swappiness=0
sysctl -w kernel.numa_balancing=0

# Runtime environment variables
export HCCL_OP_EXPANSION_MODE=AIV
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export STREAMS_PER_DEVICE=32
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-lo}"
export SGLANG_SET_CPU_AFFINITY=1
export TASK_QUEUE_ENABLE=1
export INF_NAN_MODE_FORCE_DISABLE=1
export HCCL_BUFFSIZE=400

export TORCH_EXTENSIONS_DIR="$(mktemp -d /tmp/dsv41-jit.XXXXXX)"
export CANN_OP_BUILDER_NO_FPRINT_CACHE=1
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

export DEEPEP_HCCL_BUFFSIZE=1800
export DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ=1
export DEEPEP_NORMAL_LONG_SEQ_ROUND=16
export DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=2048
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=150

export SGLANG_OPT_FUSE_WQA_WKV=0
export SGLANG_OPT_BF16_FP32_GEMM_ALGO=torch
export SGLANG_OPT_USE_FUSED_HASH_TOPK=False
export SGLANG_OPT_USE_TILELANG_MHC_PRE=False
export SGLANG_OPT_DEEPGEMM_HC_PRENORM=False
export SGLANG_OPT_USE_TILELANG_MHC_POST=False
export SGLANG_OPT_FP8_WO_A_GEMM=False

export SGLANG_ENABLE_FAST_INPUT_LOGPROBS=0

# Model and distributed deployment settings
export MODEL_PATH="Your model path/Nex-N3-266B-Base-w8a8"
SERVED_MODEL_NAME="Nex-N3-266B-Base-w8a8"
NUM_NPUS_PER_NODE=16
PORT=30000
DIST_PORT=5567

# Single-node
NODE_IPS=("Your node IP")
NODE_RANK=0
HCCL_IF="lo"
NNODES="${#NODE_IPS[@]}"
if (( NNODES < 1 )); then
  echo "ERROR: NODE_IPS must contain at least one IP" >&2
  exit 1
fi
TOTAL_NPUS=$((NNODES * NUM_NPUS_PER_NODE))
TP_SIZE="$TOTAL_NPUS"
DP_SIZE="$TOTAL_NPUS"
MASTER_ADDR="${NODE_IPS[0]}"
DIST_INIT_ADDR="${MASTER_ADDR}:${DIST_PORT}"
export HCCL_SOCKET_IFNAME="$HCCL_IF"
export ASCEND_CUSTOM_OPP_PATH="/usr/local/Ascend/cann-9.1.0/opp/vendors/customize:/usr/local/Ascend/cann-9.1.0/opp/vendors/custom_transformer:/usr/local/python3.12.13/lib/python3.12/site-packages/deep_ep/vendors/hwcomputing"

sglang serve \
  --model-path "$MODEL_PATH" \
  --served-model-name "$SERVED_MODEL_NAME" \
  --host 0.0.0.0 \
  --port "$PORT" \
  --tp-size "$TP_SIZE" \
  --nnodes "$NNODES" \
  --node-rank "$NODE_RANK" \
  --dist-init-addr "$DIST_INIT_ADDR" \
  --page-size 128 \
  --trust-remote-code \
  --device npu \
  --attn-dp-size "$DP_SIZE" \
  --moe-dense-tp-size 1 \
  --enable-dp-lm-head \
  --watchdog-timeout 9000 \
  --max-running-requests 512 \
  --mem-fraction-static 0.75 \
  --max-prefill-tokens 262144 \
  --chunked-prefill-size 16384 \
  --schedule-conservativeness 0.3 \
  --kv-cache-dtype auto \
  --language-model-only \
  --moe-a2a-backend none \
  --deepep-mode auto \
  --enable-metrics \
  --cuda-graph-bs-decode 1 2 4 8 16 32 \
  --disable-custom-all-reduce
```
### 4.2 2台单机8卡910B机型部署：
注意修改两个节点启动脚本内的：MODEL_PATH和NODE_IPS

#### 4.2.1 主节点node0

```bash
#!/usr/bin/env bash
sysctl -w vm.swappiness=0
sysctl -w kernel.numa_balancing=0

export HCCL_OP_EXPANSION_MODE=AIV
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export STREAMS_PER_DEVICE=32
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-eth0}"
export SGLANG_SET_CPU_AFFINITY=1
export TASK_QUEUE_ENABLE=1
export INF_NAN_MODE_FORCE_DISABLE=1
export HCCL_BUFFSIZE=400

export TORCH_EXTENSIONS_DIR="$(mktemp -d /tmp/dsv41-jit.XXXXXX)"
export CANN_OP_BUILDER_NO_FPRINT_CACHE=1
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

export DEEPEP_HCCL_BUFFSIZE=1800
export DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ=1
export DEEPEP_NORMAL_LONG_SEQ_ROUND=16
export DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=2048
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=150
export SGLANG_OPT_FUSE_WQA_WKV=0
export SGLANG_OPT_BF16_FP32_GEMM_ALGO=torch
export SGLANG_OPT_USE_FUSED_HASH_TOPK=False
export SGLANG_OPT_USE_TILELANG_MHC_PRE=False
export SGLANG_OPT_DEEPGEMM_HC_PRENORM=False
export SGLANG_OPT_USE_TILELANG_MHC_POST=False
export SGLANG_OPT_FP8_WO_A_GEMM=False

export SGLANG_ENABLE_FAST_INPUT_LOGPROBS=0

export MODEL_PATH="Your model path/Nex-N3-266B-Base-w8a8"
SERVED_MODEL_NAME="Nex-N3-266B-Base-w8a8"
NUM_NPUS_PER_NODE=8
PORT=30000
DIST_PORT=5567

# 2-node: [node0 = master(rank0), node1 = worker(rank1)]
NODE_IPS=("Your node0 IP" "Your node1 IP")
NODE_RANK=0
HCCL_IF="eth0"
NNODES="${#NODE_IPS[@]}"
if (( NNODES < 1 )); then
  echo "ERROR: NODE_IPS must contain at least one IP" >&2
  exit 1
fi
TOTAL_NPUS=$((NNODES * NUM_NPUS_PER_NODE))
TP_SIZE="$TOTAL_NPUS"
DP_SIZE="$TOTAL_NPUS"
MASTER_ADDR="${NODE_IPS[0]}"
DIST_INIT_ADDR="${MASTER_ADDR}:${DIST_PORT}"
export HCCL_SOCKET_IFNAME="$HCCL_IF"
export ASCEND_CUSTOM_OPP_PATH="/usr/local/Ascend/cann-9.1.0/opp/vendors/customize:/usr/local/Ascend/cann-9.1.0/opp/vendors/custom_transformer:/usr/local/python3.12.13/lib/python3.12/site-packages/deep_ep/vendors/hwcomputing"

sglang serve \
  --model-path "$MODEL_PATH" \
  --served-model-name "$SERVED_MODEL_NAME" \
  --host 0.0.0.0 \
  --port "$PORT" \
  --tp-size "$TP_SIZE" \
  --nnodes "$NNODES" \
  --node-rank "$NODE_RANK" \
  --dist-init-addr "$DIST_INIT_ADDR" \
  --page-size 128 \
  --trust-remote-code \
  --device npu \
  --attn-dp-size "$DP_SIZE" \
  --moe-dense-tp-size 1 \
  --enable-dp-lm-head \
  --watchdog-timeout 9000 \
  --max-running-requests 512 \
  --mem-fraction-static 0.75 \
  --max-prefill-tokens 262144 \
  --chunked-prefill-size 16384 \
  --schedule-conservativeness 0.3 \
  --kv-cache-dtype auto \
  --language-model-only \
  --moe-a2a-backend none \
  --deepep-mode auto \
  --enable-metrics \
  --cuda-graph-bs-decode 1 2 4 8 16 32 \
  --disable-custom-all-reduce
```
#### 2.2.2 从节点node1
```bash
#!/usr/bin/env bash
sysctl -w vm.swappiness=0
sysctl -w kernel.numa_balancing=0

export HCCL_OP_EXPANSION_MODE=AIV
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export STREAMS_PER_DEVICE=32
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-eth0}"
export SGLANG_SET_CPU_AFFINITY=1
export TASK_QUEUE_ENABLE=1
export INF_NAN_MODE_FORCE_DISABLE=1
export HCCL_BUFFSIZE=400

export TORCH_EXTENSIONS_DIR="$(mktemp -d /tmp/dsv41-jit.XXXXXX)"
export CANN_OP_BUILDER_NO_FPRINT_CACHE=1
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

export DEEPEP_HCCL_BUFFSIZE=1800
export DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ=1
export DEEPEP_NORMAL_LONG_SEQ_ROUND=16
export DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=2048
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=150
export SGLANG_OPT_FUSE_WQA_WKV=0
export SGLANG_OPT_BF16_FP32_GEMM_ALGO=torch
export SGLANG_OPT_USE_FUSED_HASH_TOPK=False
export SGLANG_OPT_USE_TILELANG_MHC_PRE=False
export SGLANG_OPT_DEEPGEMM_HC_PRENORM=False
export SGLANG_OPT_USE_TILELANG_MHC_POST=False
export SGLANG_OPT_FP8_WO_A_GEMM=False

export SGLANG_ENABLE_FAST_INPUT_LOGPROBS=0

export MODEL_PATH="Your model path/Nex-N3-266B-Base-w8a8"
SERVED_MODEL_NAME="Nex-N3-266B-Base-w8a8"
NUM_NPUS_PER_NODE=8
PORT=30000
DIST_PORT=5567

# 2-node: [node0 = master(rank0), node1 = worker(rank1)]
NODE_IPS=("Your node0 IP" "Your node1 IP")
NODE_RANK=1
HCCL_IF="eth0"
NNODES="${#NODE_IPS[@]}"
if (( NNODES < 1 )); then
  echo "ERROR: NODE_IPS must contain at least one IP" >&2
  exit 1
fi
TOTAL_NPUS=$((NNODES * NUM_NPUS_PER_NODE))
TP_SIZE="$TOTAL_NPUS"
DP_SIZE="$TOTAL_NPUS"
MASTER_ADDR="${NODE_IPS[0]}"
DIST_INIT_ADDR="${MASTER_ADDR}:${DIST_PORT}"
export HCCL_SOCKET_IFNAME="$HCCL_IF"
export ASCEND_CUSTOM_OPP_PATH="/usr/local/Ascend/cann-9.1.0/opp/vendors/customize:/usr/local/Ascend/cann-9.1.0/opp/vendors/custom_transformer:/usr/local/python3.12.13/lib/python3.12/site-packages/deep_ep/vendors/hwcomputing"

sglang serve \
  --model-path "$MODEL_PATH" \
  --served-model-name "$SERVED_MODEL_NAME" \
  --host 0.0.0.0 \
  --port "$PORT" \
  --tp-size "$TP_SIZE" \
  --nnodes "$NNODES" \
  --node-rank "$NODE_RANK" \
  --dist-init-addr "$DIST_INIT_ADDR" \
  --page-size 128 \
  --trust-remote-code \
  --device npu \
  --attn-dp-size "$DP_SIZE" \
  --moe-dense-tp-size 1 \
  --enable-dp-lm-head \
  --watchdog-timeout 9000 \
  --max-running-requests 512 \
  --mem-fraction-static 0.75 \
  --max-prefill-tokens 262144 \
  --chunked-prefill-size 16384 \
  --schedule-conservativeness 0.3 \
  --kv-cache-dtype auto \
  --language-model-only \
  --moe-a2a-backend none \
  --deepep-mode auto \
  --enable-metrics \
  --cuda-graph-bs-decode 1 2 4 8 16 32 \
  --disable-custom-all-reduce
```

### 5.快速验证：
```bash
curl -s http://127.0.0.1:30000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Nex-N3-266B-Base-w8a8","prompt":"The capital of China is","max_tokens":16,"temperature":0.1}'
```
