"""下载 ModelScope 数据集到 dataset/。

用法：
    export MODELSCOPE_TOKEN=<token>   # Windows: set MODELSCOPE_TOKEN=<token>
    python scripts/download_dataset.py

token 一律从环境变量 MODELSCOPE_TOKEN 读取，禁止写入代码或文档。
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--repo', default='ShanghaiSnake/gauge_reader_dataset', help='ModelScope 数据集 id')
    ap.add_argument('--out', default='dataset', help='下载目标目录')
    ap.add_argument('--token', default=None, help='ModelScope token（优先用环境变量 MODELSCOPE_TOKEN）')
    return ap.parse_args()


def main():
    args = parse_args()
    token = args.token or os.environ.get('MODELSCOPE_TOKEN')
    if not token:
        print('警告：未设置 MODELSCOPE_TOKEN，将尝试匿名下载（私有数据集会失败）。')

    from modelscope.hub.api import HubApi
    from modelscope import snapshot_download

    if token:
        HubApi().login(token)
    path = snapshot_download(args.repo, repo_type='dataset', local_dir=args.out)
    print(f'下载完成：{Path(path).resolve()}')


if __name__ == '__main__':
    main()
