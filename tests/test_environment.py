"""环境探测：XPU/CUDA/OpenVINO 可用性 + ultralytics 中 torch.cuda 引用扫描。

用法：
    python tests/test_environment.py            # 设备可用性探测
    python tests/test_environment.py --search-cuda   # 扫描 ultralytics 包内 torch.cuda 引用（XPU 迁移辅助）
"""
import argparse
import os
import site


def probe_devices():
    import torch
    from openvino import Core

    print(f'torch {torch.__version__}')
    print(f'cuda available: {torch.cuda.is_available()}')
    print(f'xpu available: {torch.xpu.is_available()}')
    print(f'xpu device count: {torch.xpu.device_count()}')
    print('OpenVINO devices:', Core().available_devices)


def search_torch_cuda(root_dir):
    import re

    results = []
    for dirpath, _, filenames in os.walk(root_dir):
        for fname in filenames:
            if not fname.endswith('.py'):
                continue
            filepath = os.path.join(dirpath, fname)
            try:
                with open(filepath, 'r', encoding='utf-8') as f:
                    for line_num, line in enumerate(f, 1):
                        if 'torch.cuda' in line:
                            results.append((filepath, line_num, line.strip()))
            except OSError as e:
                print(f'Cannot read {filepath}: {e}')
    return results


def main():
    parser = argparse.ArgumentParser(description='Environment probe: devices + ultralytics cuda refs')
    parser.add_argument('--search-cuda', action='store_true', help='Scan ultralytics package for torch.cuda references')
    args = parser.parse_args()

    probe_devices()

    if args.search_cuda:
        ultralytics_dir = next(
            (os.path.join(p, 'ultralytics') for p in site.getsitepackages() if os.path.isdir(os.path.join(p, 'ultralytics'))),
            None)
        if ultralytics_dir is None:
            print('ultralytics package not found in site-packages')
            return
        findings = search_torch_cuda(ultralytics_dir)
        print(f'\nSearching torch.cuda references in {ultralytics_dir}')
        if not findings:
            print('No torch.cuda references found.')
        else:
            print(f'Found {len(findings)} torch.cuda references:')
            for filepath, line_num, line in findings:
                print(f'  {filepath}:{line_num}  ->  {line}')


if __name__ == '__main__':
    main()
