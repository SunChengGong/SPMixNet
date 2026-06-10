#!/bin/bash
# 智能GPU抢占脚本 - 修复版

# 配置参数
MEMORY_THRESHOLD=80      # 内存使用率阈值（百分比）
UTILIZATION_THRESHOLD=50 # GPU利用率阈值（百分比）
CHECK_INTERVAL=30
MAX_WAIT=2592000

# 训练命令模板（GPU ID会在运行时替换）
TRAIN_CMD_TEMPLATE="python launch_train.py --dataset rellis3d --path_dataset /mnt/newhome/hgy01/cgsun/relli3d/RELLIS3D/Rellis-3D --log_path ./logs/SPMixNet-48-256__rellis3d/ --config ./configs/SPMixNet-48-256__rellis3d.yaml --gpu %GPU_ID% --fp16"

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

echo "启动GPU监控 (内存阈值: ${MEMORY_THRESHOLD}%, GPU利用率阈值: ${UTILIZATION_THRESHOLD}%)"
echo "系统检测到 ${GPU_COUNT} 张GPU卡"

# 寻找可用GPU
find_free_gpu() {
    local best_gpu=-1
    local min_usage=100
    
    # 遍历所有GPU
    for ((i=0; i<GPU_COUNT; i++)); do
        local gpu_info=$(nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits -i $i 2>/dev/null)
        if [ $? -ne 0 ]; then
            continue
        fi
        
        # 解析GPU信息
        IFS=',' read -r mem_used mem_total utilization <<< "$gpu_info"
        mem_used=$(echo "$mem_used" | tr -d ' ')
        mem_total=$(echo "$mem_total" | tr -d ' ')
        utilization=$(echo "$utilization" | tr -d ' ')
        
        # 计算内存使用率
        local mem_usage=$((mem_used * 100 / mem_total))
        
        # 检查GPU是否可用（内存使用率 < 阈值 且 GPU利用率 < 阈值）
        if [ $mem_usage -lt $MEMORY_THRESHOLD ] && [ $utilization -lt $UTILIZATION_THRESHOLD ]; then
            # 选择内存使用率最低的GPU
            if [ $mem_usage -lt $min_usage ]; then
                min_usage=$mem_usage
                best_gpu=$i
            fi
        fi
    done
    
    echo $best_gpu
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
        echo "检测到 GPU-$gpu_id 可用"
        echo "启动训练程序"
        
        # 构建训练命令（替换GPU ID）
        TRAIN_CMD=$(echo "$TRAIN_CMD_TEMPLATE" | sed "s/%GPU_ID%/$gpu_id/g")
        
        # 执行训练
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
    
    # 显示所有GPU的详细状态
    for ((i=0; i<GPU_COUNT; i++)); do
        local gpu_info=$(nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits -i $i 2>/dev/null)
        if [ $? -eq 0 ]; then
            IFS=',' read -r mem_used mem_total utilization <<< "$gpu_info"
            mem_used=$(echo "$mem_used" | tr -d ' ')
            mem_total=$(echo "$mem_total" | tr -d ' ')
            utilization=$(echo "$utilization" | tr -d ' ')
            
            local mem_usage=$((mem_used * 100 / mem_total))
            local status="可用"
            
            if [ $mem_usage -ge $MEMORY_THRESHOLD ] || [ $utilization -ge $UTILIZATION_THRESHOLD ]; then
                status="忙碌"
            fi
            
            printf "  GPU-%d: %dMB/%dMB (%d%%) | %d%%使用率 | %s\n" $i $mem_used $mem_total $mem_usage $utilization "$status"
        fi
    done
    
    sleep $CHECK_INTERVAL
done 