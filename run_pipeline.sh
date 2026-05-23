#!/bin/bash
# CPR Full Pipeline: Preprocess -> Train -> Evaluate
# Usage: bash run_pipeline.sh [config]
# Configs: baseline | optimized_densenet | mobilenetv3_light | mobilenetv3_ultra

set -e
cd "$(dirname "$0")"

source venv/bin/activate
export PYTHONPATH=.

CONFIG="${1:-baseline}"
DATASET="mvtec"

echo "=========================================="
echo " CPR Pipeline - Config: $CONFIG"
echo " Started: $(date)"
echo "=========================================="

# Verify data
echo "[Step 0] Verifying datasets..."
[ -d "data/mvtec/bottle/train/good" ] || { echo "ERROR: MVTec not found"; exit 1; }
[ -d "data/dtd/images" ] || { echo "ERROR: DTD not found"; exit 1; }
echo "  MVTec: $(ls -d data/mvtec/*/train | wc -l) categories, DTD: $(ls -d data/dtd/images/*/ | wc -l) classes"

# Config settings
case $CONFIG in
    baseline)
        PM="DenseNet"; RESIZE=320; DIM=384; LR=0.001; STEPS=40000
        LAYER="features.denseblock1"
        EXTRA=""
        ;;
    optimized_densenet)
        PM="DenseNet"; RESIZE=320; DIM=384; LR=0.001; STEPS=60000
        LAYER="features.denseblock1"
        EXTRA="--use-cosine-lr --warmup-steps 2000 --hard-ratio 0.5"
        ;;
    mobilenetv3_light)
        PM="MobileNetV3"; RESIZE=320; DIM=256; LR=0.001; STEPS=60000
        LAYER="features.3"
        EXTRA="--use-cosine-lr --warmup-steps 2000 --hard-ratio 0.5 --lightweight-lrb"
        ;;
    mobilenetv3_ultra)
        PM="MobileNetV3"; RESIZE=256; DIM=128; LR=0.001; STEPS=80000
        LAYER="features.3"
        EXTRA="--use-cosine-lr --warmup-steps 3000 --hard-ratio 0.3 --lightweight-lrb"
        ;;
    *) echo "Unknown: $CONFIG"; exit 1 ;;
esac

echo "[Config] PM=$PM RESIZE=$RESIZE DIM=$DIM LR=$LR STEPS=$STEPS"

# Step 1: Foreground
FG_DIR="log/foreground${DATASET}${PM}${LAYER}${RESIZE}"
if [ ! -d "$FG_DIR" ] || [ -z "$(ls -A $FG_DIR 2>/dev/null)" ]; then
    echo "[Step 1] Generating foreground masks -> $FG_DIR"
    python tools/generate_foreground.py \
        --dataset-name $DATASET --pretrained-model $PM --resize $RESIZE --layer "$LAYER"
else
    echo "[Step 1] Foreground exists, skipping"
fi

# Step 2: Retrieval
RET_DIR="log/retrieval_${DATASET}_${PM}_${LAYER}_${RESIZE}"
if [ ! -d "$RET_DIR" ] || [ -z "$(ls -A $RET_DIR 2>/dev/null)" ]; then
    echo "[Step 2] Generating retrieval database -> $RET_DIR"
    python tools/generate_retrieval.py \
        --dataset-name $DATASET --pretrained-model $PM --resize $RESIZE --layer "$LAYER"
else
    echo "[Step 2] Retrieval exists, skipping"
fi

# Step 3: Synthetic data (shared, always 640 resize for augmentation)
SYN_DIR="log/synthetic_${DATASET}_640_12000_True_jpg"
if [ ! -d "$SYN_DIR" ] || [ -z "$(ls -A $SYN_DIR 2>/dev/null)" ]; then
    echo "[Step 3] Generating synthetic data -> $SYN_DIR"
    python tools/generate_synthetic_data.py \
        --dataset-name $DATASET --resize 640 --num 12000
else
    echo "[Step 3] Synthetic data exists, skipping"
fi

# Step 4: Train
LOG_DIR="log/${CONFIG}"
echo "[Step 4] Training -> $LOG_DIR"
mkdir -p "$LOG_DIR" results

python train.py \
    --dataset-name $DATASET \
    --pretrained-model $PM \
    --resize $RESIZE \
    --output-dim $DIM \
    --learning-rate $LR \
    --steps $STEPS \
    --retrieval-dir "$RET_DIR" \
    --data-dir "$SYN_DIR" \
    --log-path "$LOG_DIR" \
    --test-per-steps 5000 \
    $EXTRA \
    2>&1 | tee -a "$LOG_DIR/train_output.log"

echo ""
echo "=========================================="
echo " Pipeline Complete: $CONFIG @ $(date)"
echo "=========================================="
