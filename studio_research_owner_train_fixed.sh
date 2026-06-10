#!/bin/bash
# 智能GPU抢占脚本 - 修复版

# 配置参数
THRESHOLD=10000
CHECK_INTERVAL=30
MAX_WAIT=2592000

# 训练命令
TRAIN_CMD="python launch_train.py --dataset semantic_kitti --path_dataset /mnt/data/hgy01/xd/data/semanticKitti/ --log_path ./logs/SPMixNet-48-256__kitti --config ./configs/SPMixNet-48-256__kitti.yaml --multiprocessing-distributed --fp16 --restart"

# 检查nvidia-smi
if ! command -v nvidia-smi > /dev/null 2>&1; then
    echo "错误：nvidia-smi 命令不可用"
    exit 1
fi

# 获取GPU数量
GPU_COUNT=$(nvidia-smi -L | wc -l)
if [ $GPU_COUNT -eq 0 ]; then
    echo "错误：未检测到GPU设备"
    exit 1
fi

echo "启动GPU监控 (检测阈值: ${THRESHOLD}MB)"
echo "系统检测到 ${GPU_COUNT} 张GPU卡"

# 寻找可用GPU
find_free_gpu() {
    local gpu_info
    local idx
    local used
    local total
    local available
    
    gpu_info=$(nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null)
    if [ $? -ne 0 ]; then
        echo "-1"
        return
    fi
    
    echo "$gpu_info" | while IFS=',' read idx used total; do
        idx=$(echo "$idx" | tr -d ' ')
        used=$(echo "$used" | tr -d ' ')
        total=$(echo "$total" | tr -d ' ')
        
        # 计算可用显存
        available=$((total - used))
        
        # 当可用显存大于阈值时，认为GPU可用
        if [ "$available" -gt "$THRESHOLD" ]; then
            echo "$idx"
            return
        fi
    done
    echo "-1"
}

# 主循环
start_time=$(date +%s)
while true; do
    current_time=$(date +%s)
    elapsed=$((current_time - start_time))
    
    # 超时检查
    if [ $elapsed -gt $MAX_WAIT ]; then
        echo "错误：等待超过30天仍未获得GPU资源"
        exit 1
    fi
    
    # 查找可用GPU
    gpu_id=$(find_free_gpu)
    
    if [ "$gpu_id" != "-1" ]; then
        echo "检测到 GPU-$gpu_id 可用 (可用显存 > ${THRESHOLD}MB)"
        echo "启动训练程序"
        
        # 执行训练
        export CUDA_VISIBLE_DEVICES=$gpu_id
        eval $TRAIN_CMD
        train_result=$?
        
        if [ $train_result -eq 0 ]; then
            echo "训练任务已完成"
            exit 0
        else
            echo "训练任务执行失败"
            exit 1
        fi
    fi
    
    # 显示等待信息
    wait_min=$((elapsed/60))
    echo "等待可用GPU中... 已等待 ${wait_min} 分钟"
    echo "当前GPU使用情况:"
    nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | awk -F',' '{printf "  GPU-%s: %sMB | %s%%使用率\n", $1, $2, $3}'
    
    sleep $CHECK_INTERVAL
done 