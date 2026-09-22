from __future__ import annotations
import argparse
import os
from pathlib import Path

def parse_args():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--repo', default='ShanghaiSnake/gauge_reader_dataset', help='ModelScope dataset id')
    ap.add_argument('--out', default='data', help='Download output directory')
    ap.add_argument('--token', default=None, help='ModelScope token')
    return ap.parse_args()

def main():
    args = parse_args()
    token = args.token or os.environ.get('MODELSCOPE_TOKEN')
    if not token:
        print('Warning: MODELSCOPE_TOKEN is not set, will attempt anonymous download (private datasets will fail).')

    from modelscope.hub.api import HubApi
    from modelscope import snapshot_download

    if token:
        HubApi().login(token)
    path = snapshot_download(args.repo, repo_type='dataset', local_dir=args.out)
    print(f'Download completed: {Path(path).resolve()}')

if __name__ == '__main__':
    main()
