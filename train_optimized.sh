#!/bin/bash
# CPR Optimized Training Script
# Usage: bash train_optimized.sh [experiment_name]
# Experiments: baseline, enhanced, lightweight, ultra_light

set -e

EXPERIMENT=${1:-enhanced}
VENV=/home/dapao/CPR/venv/bin/python

objects=('bottle' 'cable' 'capsule' 'hazelnut' 'metal_nut' 'pill' 'screw' 'toothbrush' 'transistor' 'zipper')
textures=('carpet' 'grid' 'leather' 'tile' 'wood')

FD="./log/foreground_mvtec_DenseNet_features.denseblock1_320"
DD="log/synthetic_mvtec_640_12000_True_jpg"

case $EXPERIMENT in
    baseline)
        # Original CPR (DenseNet201, Inception LRB, 384d, 320px)
        LOG="log/exp_baseline"
        echo "=== Running BASELINE experiment ==="
        $VENV train.py -lp $LOG --sub-categories "${textures[@]}" \
            -fd $FD --steps 500 -tps 50 --data-dir $DD
        $VENV train.py -lp $LOG --sub-categories "${objects[@]}" \
            -fd $FD --steps 40000 -tps 2000 --data-dir $DD
        ;;

    enhanced)
        # DenseNet201 + Hard Negative Mining + Cosine LR (Phase 1)
        LOG="log/exp_enhanced"
        echo "=== Running ENHANCED experiment (Phase 1) ==="
        $VENV train.py -lp $LOG --sub-categories "${textures[@]}" \
            -fd $FD --steps 500 -tps 50 --data-dir $DD \
            --hard-ratio 0.5 --use-cosine-lr --warmup-steps 50
        $VENV train.py -lp $LOG --sub-categories "${objects[@]}" \
            -fd $FD --steps 40000 -tps 2000 --data-dir $DD \
            --hard-ratio 0.5 --use-cosine-lr --warmup-steps 1000
        ;;

    lightweight)
        # MobileNetV3-Large + Inception LRB + 256d + enhanced training
        LOG="log/exp_lightweight"
        FD_MOBILE="./log/foreground_mvtec_MobileNetV3_features.3_320"
        echo "=== Running LIGHTWEIGHT experiment (Phase 2) ==="
        echo "NOTE: Need to regenerate foreground/retrieval for MobileNetV3 first"
        $VENV train.py -lp $LOG --sub-categories "${textures[@]}" \
            -pm MobileNetV3 -fd $FD_MOBILE --steps 500 -tps 50 --data-dir $DD \
            --output-dim 256 --hard-ratio 0.5 --use-cosine-lr --warmup-steps 50
        $VENV train.py -lp $LOG --sub-categories "${objects[@]}" \
            -pm MobileNetV3 -fd $FD_MOBILE --steps 40000 -tps 2000 --data-dir $DD \
            --output-dim 256 --hard-ratio 0.5 --use-cosine-lr --warmup-steps 1000
        ;;

    ultra_light)
        # MobileNetV3-Large + Lightweight DSConv LRB + 128d + 256px
        LOG="log/exp_ultra_light"
        FD_MOBILE="./log/foreground_mvtec_MobileNetV3_features.3_256"
        echo "=== Running ULTRA LIGHT experiment ==="
        $VENV train.py -lp $LOG --sub-categories "${textures[@]}" \
            -pm MobileNetV3 -fd $FD_MOBILE -r 256 --steps 500 -tps 50 --data-dir $DD \
            --output-dim 128 --lightweight-lrb --hard-ratio 0.5 --use-cosine-lr --warmup-steps 50
        $VENV train.py -lp $LOG --sub-categories "${objects[@]}" \
            -pm MobileNetV3 -fd $FD_MOBILE -r 256 --steps 40000 -tps 2000 --data-dir $DD \
            --output-dim 128 --lightweight-lrb --hard-ratio 0.5 --use-cosine-lr --warmup-steps 1000
        ;;

    *)
        echo "Unknown experiment: $EXPERIMENT"
        echo "Available: baseline, enhanced, lightweight, ultra_light"
        exit 1
        ;;
esac

echo "=== Experiment $EXPERIMENT complete! Logs at $LOG ==="
