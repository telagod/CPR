#!/bin/bash
# Auto-start pipeline when datasets are ready
# Called by cron job to check and kickoff training

set -e
cd /home/dapao/CPR
source venv/bin/activate

LOCKFILE="/tmp/cpr_pipeline.lock"
LOG="/home/dapao/CPR/pipeline.log"

# Prevent duplicate runs
if [ -f "$LOCKFILE" ]; then
    PID=$(cat "$LOCKFILE")
    if kill -0 "$PID" 2>/dev/null; then
        echo "Pipeline already running (PID $PID)"
        exit 0
    else
        rm -f "$LOCKFILE"
    fi
fi

echo "=== $(date) ===" >> "$LOG"

# Check MVTec
MVTEC_READY=false
if [ -d "data/mvtec/bottle/train/good" ]; then
    CAT_COUNT=$(ls -d data/mvtec/*/train 2>/dev/null | wc -l)
    if [ "$CAT_COUNT" -ge 15 ]; then
        MVTEC_READY=true
    fi
fi

# Try to extract if zip exists
if [ "$MVTEC_READY" = false ] && [ -f "data/mvtec_anomaly_detection.zip" ] && [ ! -f "data/mvtec_anomaly_detection.zip.aria2" ]; then
    echo "Extracting MVTec..." >> "$LOG"
    cd data
    unzip -q mvtec_anomaly_detection.zip 2>> "$LOG" || true
    # Handle different zip structures
    if [ -d "mvtec_anomaly_detection" ] && [ ! -d "mvtec" ]; then
        mv mvtec_anomaly_detection mvtec
    fi
    cd ..
    if [ -d "data/mvtec/bottle/train/good" ]; then
        MVTEC_READY=true
        echo "MVTec extracted successfully!" >> "$LOG"
    fi
fi

# Check DTD
DTD_READY=false
if [ -d "data/dtd/images" ]; then
    CLASS_COUNT=$(ls -d data/dtd/images/*/ 2>/dev/null | wc -l)
    if [ "$CLASS_COUNT" -ge 40 ]; then
        DTD_READY=true
    fi
fi

# Try to extract if tar.gz exists
if [ "$DTD_READY" = false ] && [ -f "data/dtd-r1.0.1.tar.gz" ] && [ ! -f "data/dtd-r1.0.1.tar.gz.aria2" ]; then
    echo "Extracting DTD..." >> "$LOG"
    cd data
    tar -xzf dtd-r1.0.1.tar.gz 2>> "$LOG" || true
    cd ..
    CLASS_COUNT=$(ls -d data/dtd/images/*/ 2>/dev/null | wc -l)
    if [ "$CLASS_COUNT" -ge 40 ]; then
        DTD_READY=true
        echo "DTD extracted successfully!" >> "$LOG"
    fi
fi

echo "MVTec: $MVTEC_READY, DTD: $DTD_READY" >> "$LOG"

if [ "$MVTEC_READY" = true ] && [ "$DTD_READY" = true ]; then
    echo "Both datasets ready! Starting pipeline..." >> "$LOG"
    echo $$ > "$LOCKFILE"
    
    # Run baseline first
    if [ ! -f "results/baseline_results.txt" ]; then
        echo "Running baseline pipeline..." >> "$LOG"
        bash run_pipeline.sh baseline >> "$LOG" 2>&1
    fi
    
    # Then optimized
    if [ ! -f "results/optimized_densenet_results.txt" ]; then
        echo "Running optimized_densenet pipeline..." >> "$LOG"
        bash run_pipeline.sh optimized_densenet >> "$LOG" 2>&1
    fi
    
    # Then lightweight
    if [ ! -f "results/mobilenetv3_light_results.txt" ]; then
        echo "Running mobilenetv3_light pipeline..." >> "$LOG"
        bash run_pipeline.sh mobilenetv3_light >> "$LOG" 2>&1
    fi
    
    # Ultra-light
    if [ ! -f "results/mobilenetv3_ultra_results.txt" ]; then
        echo "Running mobilenetv3_ultra pipeline..." >> "$LOG"
        bash run_pipeline.sh mobilenetv3_ultra >> "$LOG" 2>&1
    fi
    
    rm -f "$LOCKFILE"
    echo "All pipelines complete!" >> "$LOG"
else
    echo "Waiting for datasets..." >> "$LOG"
fi
