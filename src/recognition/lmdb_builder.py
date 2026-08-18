"""LMDB 数据集构建（移植自 deep-text-recognition-benchmark/create_lmdb_dataset.py，Apache-2.0）。

以 gt.txt（"图片路径\t标签" 每行一个）为索引，把图片原始字节写入 LMDB。
"""
import os
import lmdb
import cv2
import numpy as np


def check_image_is_valid(image_bin):
    if image_bin is None:
        return False
    image_buf = np.frombuffer(image_bin, dtype=np.uint8)
    img = cv2.imdecode(image_buf, cv2.IMREAD_GRAYSCALE)
    img_h, img_w = img.shape[0], img.shape[1]
    if img_h * img_w == 0:
        return False
    return True


def write_cache(env, cache):
    with env.begin(write=True) as txn:
        for k, v in cache.items():
            txn.put(k, v)


def create_dataset(input_path, gt_file, output_path, map_size=1099511627776, check_valid=True):
    """
    创建 LMDB 数据集（训练或评测用）。

    Args:
        input_path : 图片根目录，gt.txt 中的路径相对于此目录
        gt_file    : 每行 "图片路径\t标签" 的文本文件
        output_path: LMDB 输出目录
        map_size   : LMDB 映射大小（字节），默认 1TB（懒分配，不占实际磁盘）
        check_valid: 是否校验每张图片可解码
    """
    os.makedirs(output_path, exist_ok=True)
    env = lmdb.open(output_path, map_size=map_size)
    cache = {}
    cnt = 1

    with open(gt_file, 'r', encoding='utf-8') as data:
        datalist = data.readlines()

    n_samples = len(datalist)
    for i in range(n_samples):
        image_path, label = datalist[i].strip('\n').split('\t')
        image_path = os.path.join(input_path, image_path)

        if not os.path.exists(image_path):
            print('%s does not exist' % image_path)
            continue
        with open(image_path, 'rb') as f:
            image_bin = f.read()
        if check_valid:
            try:
                if not check_image_is_valid(image_bin):
                    print('%s is not a valid image' % image_path)
                    continue
            except Exception:
                print('error occured', i)
                with open(output_path + '/error_image_log.txt', 'a') as log:
                    log.write('%s-th image data occured error\n' % str(i))
                continue

        image_key = 'image-%09d'.encode() % cnt
        label_key = 'label-%09d'.encode() % cnt
        cache[image_key] = image_bin
        cache[label_key] = label.encode()

        if cnt % 1000 == 0:
            write_cache(env, cache)
            cache = {}
            print('Written %d / %d' % (cnt, n_samples))
        cnt += 1
    n_samples = cnt - 1
    cache['num-samples'.encode()] = str(n_samples).encode()
    write_cache(env, cache)
    print('Created dataset with %d samples' % n_samples)
