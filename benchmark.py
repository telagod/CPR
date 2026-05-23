"""Benchmark script to compare model variants.

Usage:
    python benchmark.py [--all] [--model MODEL] [--output-dim DIM] [--lightweight-lrb] [--resize SIZE]

Outputs: parameter count, FLOPs (estimated), inference latency (GPU), memory usage.
"""
import argparse
import time
import torch
import torch.nn as nn
from models import create_model, MODEL_INFOS

def count_parameters(model):
    """Count trainable and total parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable

def estimate_flops_simple(model, input_size):
    """Simple FLOPs estimation via forward time proxy."""
    # We'll use thop if available, otherwise skip
    try:
        from thop import profile
        x = torch.randn(1, 3, input_size, input_size).cuda()
        flops, params = profile(model.cuda(), inputs=(x,), verbose=False)
        return flops
    except ImportError:
        return None

def benchmark_latency(model, input_size, n_warmup=50, n_runs=200):
    """Measure inference latency on GPU."""
    model = model.cuda().eval()
    x = torch.randn(1, 3, input_size, input_size).cuda()
    
    # Warmup
    with torch.no_grad():
        for _ in range(n_warmup):
            _ = model(x)
    
    torch.cuda.synchronize()
    
    # Benchmark
    times = []
    with torch.no_grad():
        for _ in range(n_runs):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = model(x)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            times.append((t1 - t0) * 1000)  # ms
    
    times.sort()
    # Remove outliers (top/bottom 10%)
    trim = int(n_runs * 0.1)
    times = times[trim:-trim]
    
    return {
        'mean_ms': sum(times) / len(times),
        'median_ms': times[len(times) // 2],
        'p95_ms': times[int(len(times) * 0.95)],
        'min_ms': times[0],
    }

def benchmark_model(model_name, output_dim, input_size, lightweight_lrb):
    """Run full benchmark for a model configuration."""
    model_info = MODEL_INFOS[model_name]
    layers = model_info['layers']
    
    model = create_model(model_name, layers, input_size=input_size, 
                         output_dim=output_dim, lightweight_lrb=lightweight_lrb)
    
    total_params, trainable_params = count_parameters(model)
    
    # Separate backbone vs LRB params
    backbone_params = sum(p.numel() for p in model.backbone.parameters())
    lrb_params = sum(p.numel() for p in model.lrb.parameters())
    
    print(f"\n{'='*60}")
    print(f"Model: {model_name} | LRB: {'Lightweight' if lightweight_lrb else 'Inception'} | Dim: {output_dim} | Res: {input_size}")
    print(f"{'='*60}")
    print(f"  Total params:    {total_params:>12,} ({total_params/1e6:.2f}M)")
    print(f"  Trainable:       {trainable_params:>12,} ({trainable_params/1e6:.2f}M)")
    print(f"  Backbone params: {backbone_params:>12,} ({backbone_params/1e6:.2f}M)")
    print(f"  LRB params:      {lrb_params:>12,} ({lrb_params/1e6:.2f}M)")
    
    # FLOPs
    flops = estimate_flops_simple(model, input_size)
    if flops:
        print(f"  FLOPs:           {flops:>12,.0f} ({flops/1e9:.2f}G)")
    
    # Latency
    if torch.cuda.is_available():
        latency = benchmark_latency(model, input_size)
        print(f"  Latency (mean):  {latency['mean_ms']:>12.2f} ms")
        print(f"  Latency (p50):   {latency['median_ms']:>12.2f} ms")
        print(f"  Latency (p95):   {latency['p95_ms']:>12.2f} ms")
    else:
        print("  [GPU not available, skipping latency benchmark]")
    
    return {
        'model': model_name,
        'lrb': 'lightweight' if lightweight_lrb else 'inception',
        'dim': output_dim,
        'res': input_size,
        'total_params': total_params,
        'trainable_params': trainable_params,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true", help="benchmark all configurations")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--output-dim", type=int, default=384)
    parser.add_argument("--lightweight-lrb", action="store_true")
    parser.add_argument("--resize", type=int, default=320)
    args = parser.parse_args()
    
    if args.all:
        configs = [
            # (model_name, output_dim, input_size, lightweight_lrb)
            ('DenseNet', 384, 320, False),      # Original
            ('DenseNet', 384, 320, True),       # + lightweight LRB
            ('DenseNet', 256, 320, True),       # + reduced dim
            ('EfficientNet', 384, 320, False),  # EfficientNet baseline
            ('EfficientNet', 256, 320, True),   # EfficientNet lightweight
            ('MobileNetV3', 384, 320, False),   # MobileNetV3 + Inception LRB
            ('MobileNetV3', 256, 320, True),    # MobileNetV3 + lightweight
            ('MobileNetV3', 128, 256, True),    # Ultra light
            ('MobileNetV3Small', 128, 256, True),  # Smallest
        ]
        results = []
        for model_name, dim, res, light in configs:
            try:
                r = benchmark_model(model_name, dim, res, light)
                results.append(r)
            except Exception as e:
                print(f"  ERROR: {e}")
        
        # Summary table
        print(f"\n\n{'='*80}")
        print(f"{'Config':<45} {'Params':>10} {'Trainable':>10}")
        print(f"{'='*80}")
        for r in results:
            name = f"{r['model']}+{r['lrb']}+d{r['dim']}+r{r['res']}"
            print(f"{name:<45} {r['total_params']/1e6:>8.2f}M {r['trainable_params']/1e6:>8.2f}M")
    else:
        model_name = args.model or 'DenseNet'
        benchmark_model(model_name, args.output_dim, args.resize, args.lightweight_lrb)


if __name__ == '__main__':
    main()
