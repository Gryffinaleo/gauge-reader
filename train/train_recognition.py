"""文本识别训练与评测（进程内集成，不再依赖 deep-text-recognition-benchmark）。

训练逻辑移植自 deep-text-recognition-benchmark/train.py（Apache-2.0）：
- CTC / Attention 损失，Adadelta / Adam 优化器
- 保存 best_accuracy.pth / best_norm_ED.pth / iter_N.pth，输出 opt.txt / log_train.txt / log_dataset.txt
- --eval-only 对应原 test.py：输出 word accuracy / NED / confidence

模型、数据集、转换器位于 src/recognition/。检查点保存到 models/saved_models/<name>/。
"""
import argparse
import os
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.optim as optim
import torch.utils.data

from recognition.dataset import AlignCollate, Batch_Balanced_Dataset, hierarchical_dataset
from recognition.evaluate import validation
from recognition.lmdb_builder import create_dataset as build_lmdb_dataset
from recognition.model import Model
from recognition.utils import AttnLabelConverter, Averager, CTCLabelConverter

DEFAULT_CHARACTER = '-0123456789'
MODEL_SAVE_ROOT = ROOT / 'models' / 'saved_models'


def parse_args():
    parser = argparse.ArgumentParser(description="Train/eval ResNet text recognition (CTC) using the in-repo recognition package")
    parser.add_argument("--device", type=str, default="xpu", choices=["cpu", "cuda", "xpu"], help="Training device: cpu/cuda/xpu")
    parser.add_argument("--batch", type=int, default=64, help="Batch size")
    parser.add_argument("--name", type=str, default="OCR_ResNet_CTC", help="Experiment name, results saved under models/saved_models/<name>")
    parser.add_argument("--data-root", type=str, default="data/text_recognition", help="Root of prepare_recognition.py output")
    parser.add_argument('--skip-lmdb-build', action='store_true', help='Skip LMDB creation')
    parser.add_argument('--rebuild', action='store_true', help='Force rebuild LMDB')
    parser.add_argument('--train-lmdb', type=str, default=None, help='Train LMDB path (default data/text_recognition_lmdb/train)')
    parser.add_argument('--val-lmdb', type=str, default=None, help='Val LMDB path (default data/text_recognition_lmdb/test)')
    parser.add_argument("--num-iter", type=int, default=300000, help="Training iterations")
    parser.add_argument("--val-interval", type=int, default=2000, help="Validation interval")
    parser.add_argument("--workers", type=int, default=0, help="Data loading workers")
    parser.add_argument("--batch-max-length", type=int, default=25, help="Max label length")
    parser.add_argument("--img-h", type=int, default=32, help="Input height")
    parser.add_argument("--img-w", type=int, default=100, help="Input width")
    parser.add_argument("--seq-modeling", type=str, default="None", choices=["None", "BiLSTM"], help="Sequence modeling; None matches pretrained None-ResNet-None-CTC.pth")
    parser.add_argument("--character", type=str, default=DEFAULT_CHARACTER, help=f"Character set; default '{DEFAULT_CHARACTER}' verified from all SyncG labels")
    parser.add_argument("--saved-model", type=str, default="", help="Pretrained .pth to continue from (relative to project root); empty for scratch")
    parser.add_argument("--lr", type=float, default=1.0, help="Learning rate")
    parser.add_argument("--adam", action="store_true", help="Use Adam instead of Adadelta")
    parser.add_argument("--manual-seed", type=int, default=1111, help="Random seed")
    parser.add_argument("--ft", action="store_true", help="Fine-tune: load --saved-model with strict=False")
    parser.add_argument("--rgb", action="store_true", help="Use RGB input (3 channels) instead of grayscale")
    parser.add_argument("--eval-only", action="store_true", help="Evaluate --saved-model on the val LMDB instead of training")
    return parser.parse_args()


def get_hardware_info(device_str):
    cpu_name = platform.processor() or platform.machine()
    device_type = device_str.upper()
    try:
        total_mem = psutil.virtual_memory().total / (1024**3)
        mem_str = f"{total_mem:.1f}GB"
    except ImportError:
        mem_str = "N/A"
    return cpu_name, device_type, mem_str


def get_device(device_str):
    if device_str == 'cuda' and torch.cuda.is_available():
        return torch.device('cuda')
    if device_str == 'xpu' and hasattr(torch, 'xpu') and torch.xpu.is_available():
        return torch.device('xpu')
    if device_str != 'cpu':
        print(f'Warning: {device_str} unavailable, falling back to cpu')
    return torch.device('cpu')


def set_seed(seed, device):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed(seed)
        cudnn.benchmark = True
        cudnn.deterministic = True
    elif device.type == 'xpu':
        torch.xpu.manual_seed(seed)


def build_lmdb(gt_file: Path, images_dir: Path, out_dir: Path, map_size: int = 1099511627776):
    print(f'Building LMDB: {out_dir}')
    build_lmdb_dataset(input_path=str(images_dir), gt_file=str(gt_file), output_path=str(out_dir), map_size=map_size)


def build_opt(args, train_lmdb: Path, val_lmdb: Path, save_dir: Path):
    """把 CLI 参数映射为模型/数据集代码期望的 opt（对应原 benchmark 的 argparse Namespace）。"""
    return argparse.Namespace(
        exp_name=args.name,
        save_dir=str(save_dir),
        train_data=str(train_lmdb),
        valid_data=str(val_lmdb),
        eval_data=str(val_lmdb),
        select_data='/',
        batch_ratio='1.0',
        total_data_usage_ratio='1.0',
        batch_size=args.batch,
        workers=args.workers,
        num_iter=args.num_iter,
        valInterval=args.val_interval,
        batch_max_length=args.batch_max_length,
        imgH=args.img_h,
        imgW=args.img_w,
        rgb=args.rgb,
        input_channel=3 if args.rgb else 1,
        output_channel=512,
        hidden_size=256,
        character=args.character,
        sensitive=False,
        PAD=False,
        data_filtering_off=False,
        Transformation='None',
        FeatureExtraction='ResNet',
        SequenceModeling=args.seq_modeling,
        Prediction='CTC',
        num_fiducial=20,
        saved_model=args.saved_model,
        FT=args.ft,
        adam=args.adam,
        lr=args.lr,
        beta1=0.9,
        rho=0.95,
        eps=1e-8,
        grad_clip=5,
        baiduCTC=False,
        manualSeed=args.manual_seed,
    )


def train(args, device):
    """训练主循环（移植自 deep-text-recognition-benchmark/train.py）。"""
    opt = build_opt(args, args.train_lmdb, args.val_lmdb, args.save_dir)
    os.makedirs(opt.save_dir, exist_ok=True)

    """ dataset preparation """
    opt.select_data = opt.select_data.split('-')
    opt.batch_ratio = opt.batch_ratio.split('-')
    train_dataset = Batch_Balanced_Dataset(opt)

    log = open(os.path.join(opt.save_dir, 'log_dataset.txt'), 'a')
    AlignCollate_valid = AlignCollate(imgH=opt.imgH, imgW=opt.imgW, keep_ratio_with_pad=opt.PAD)
    valid_dataset, valid_dataset_log = hierarchical_dataset(root=opt.valid_data, opt=opt)
    valid_loader = torch.utils.data.DataLoader(
        valid_dataset, batch_size=opt.batch_size,
        shuffle=True,  # 'True' to check training progress with validation function.
        num_workers=int(opt.workers),
        collate_fn=AlignCollate_valid, pin_memory=True)
    log.write(valid_dataset_log)
    print('-' * 80)
    log.write('-' * 80 + '\n')
    log.close()

    """ model configuration """
    if 'CTC' in opt.Prediction:
        converter = CTCLabelConverter(opt.character, device)
    else:
        converter = AttnLabelConverter(opt.character, device)
    opt.num_class = len(converter.character)

    model = Model(opt)
    print('model input parameters', opt.imgH, opt.imgW, opt.num_fiducial, opt.input_channel, opt.output_channel,
          opt.hidden_size, opt.num_class, opt.batch_max_length, opt.Transformation, opt.FeatureExtraction,
          opt.SequenceModeling, opt.Prediction)

    # weight initialization
    for name, param in model.named_parameters():
        if 'localization_fc2' in name:
            print(f'Skip {name} as it is already initialized')
            continue
        try:
            if 'bias' in name:
                nn.init.constant_(param, 0.0)
            elif 'weight' in name:
                nn.init.kaiming_normal_(param)
        except Exception as e:  # for batchnorm.
            if 'weight' in name:
                param.data.fill_(1)
            continue

    # data parallel for multi-GPU (XPU/CPU: no DataParallel)
    if device.type == 'cuda' and torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model).to(device)
    else:
        model = model.to(device)
    model.train()
    if opt.saved_model != '':
        print(f'loading pretrained model from {opt.saved_model}')
        if opt.FT:
            model.load_state_dict(torch.load(opt.saved_model), strict=False)
        else:
            model.load_state_dict(torch.load(opt.saved_model))
    print("Model:")
    print(model)

    """ setup loss """
    if 'CTC' in opt.Prediction:
        criterion = torch.nn.CTCLoss(zero_infinity=True).to(device)
    else:
        criterion = torch.nn.CrossEntropyLoss(ignore_index=0).to(device)  # ignore [GO] token = ignore index 0
    loss_avg = Averager()

    # filter that only require gradient decent
    filtered_parameters = []
    params_num = []
    for p in filter(lambda p: p.requires_grad, model.parameters()):
        filtered_parameters.append(p)
        params_num.append(np.prod(p.size()))
    print('Trainable params num : ', sum(params_num))

    # setup optimizer
    if opt.adam:
        optimizer = optim.Adam(filtered_parameters, lr=opt.lr, betas=(opt.beta1, 0.999))
    else:
        optimizer = optim.Adadelta(filtered_parameters, lr=opt.lr, rho=opt.rho, eps=opt.eps)
    print("Optimizer:")
    print(optimizer)

    """ final options """
    with open(os.path.join(opt.save_dir, 'opt.txt'), 'a') as opt_file:
        opt_log = '------------ Options -------------\n'
        args_dict = vars(args)
        for k, v in args_dict.items():
            opt_log += f'{str(k)}: {str(v)}\n'
        opt_log += '---------------------------------------\n'
        print(opt_log)
        opt_file.write(opt_log)

    """ start training """
    start_iter = 0
    if opt.saved_model != '':
        try:
            start_iter = int(os.path.basename(opt.saved_model).split('_')[-1].split('.')[0])
            print(f'continue to train, start_iter: {start_iter}')
        except Exception:
            pass

    start_time = time.time()
    best_accuracy = -1
    best_norm_ED = -1
    iteration = start_iter

    while True:
        # train part
        image_tensors, labels = train_dataset.get_batch()
        image = image_tensors.to(device)
        text, length = converter.encode(labels, batch_max_length=opt.batch_max_length)
        batch_size = image.size(0)

        if 'CTC' in opt.Prediction:
            preds = model(image, text)
            preds_size = torch.IntTensor([preds.size(1)] * batch_size)
            preds = preds.log_softmax(2).permute(1, 0, 2)
            cost = criterion(preds, text, preds_size, length)
        else:
            preds = model(image, text[:, :-1])  # align with Attention.forward
            target = text[:, 1:]  # without [GO] Symbol
            cost = criterion(preds.view(-1, preds.shape[-1]), target.contiguous().view(-1))

        model.zero_grad()
        cost.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), opt.grad_clip)  # gradient clipping with 5 (Default)
        optimizer.step()

        loss_avg.add(cost)

        # validation part
        if (iteration + 1) % opt.valInterval == 0 or iteration == 0:  # To see training progress, we also conduct validation when 'iteration == 0'
            elapsed_time = time.time() - start_time
            with open(os.path.join(opt.save_dir, 'log_train.txt'), 'a') as log:
                model.eval()
                with torch.no_grad():
                    valid_loss, current_accuracy, current_norm_ED, preds, confidence_score, labels, infer_time, length_of_data = validation(
                        model, criterion, valid_loader, converter, opt, device)
                model.train()

                # training loss and validation loss
                loss_log = f'[{iteration+1}/{opt.num_iter}] Train loss: {loss_avg.val():0.5f}, Valid loss: {valid_loss:0.5f}, Elapsed_time: {elapsed_time:0.5f}'
                loss_avg.reset()

                current_model_log = f'{"Current_accuracy":17s}: {current_accuracy:0.3f}, {"Current_norm_ED":17s}: {current_norm_ED:0.2f}'

                # keep best accuracy model (on valid dataset)
                if current_accuracy > best_accuracy:
                    best_accuracy = current_accuracy
                    torch.save(model.state_dict(), os.path.join(opt.save_dir, 'best_accuracy.pth'))
                if current_norm_ED > best_norm_ED:
                    best_norm_ED = current_norm_ED
                    torch.save(model.state_dict(), os.path.join(opt.save_dir, 'best_norm_ED.pth'))
                best_model_log = f'{"Best_accuracy":17s}: {best_accuracy:0.3f}, {"Best_norm_ED":17s}: {best_norm_ED:0.2f}'

                loss_model_log = f'{loss_log}\n{current_model_log}\n{best_model_log}'
                print(loss_model_log)
                log.write(loss_model_log + '\n')

                # show some predicted results
                dashed_line = '-' * 80
                head = f'{"Ground Truth":25s} | {"Prediction":25s} | Confidence Score & T/F'
                predicted_result_log = f'{dashed_line}\n{head}\n{dashed_line}\n'
                for gt, pred, confidence in zip(labels[:5], preds[:5], confidence_score[:5]):
                    if 'Attn' in opt.Prediction:
                        gt = gt[:gt.find('[s]')]
                        pred = pred[:pred.find('[s]')]

                    predicted_result_log += f'{gt:25s} | {pred:25s} | {confidence:0.4f}\t{str(pred == gt)}\n'
                predicted_result_log += f'{dashed_line}'
                print(predicted_result_log)
                log.write(predicted_result_log + '\n')

        # save model per 1e+5 iter.
        if (iteration + 1) % 1e+5 == 0:
            torch.save(
                model.state_dict(), os.path.join(opt.save_dir, f'iter_{iteration+1}.pth'))

        if (iteration + 1) == opt.num_iter:
            print('end the training')
            break
        iteration += 1


def evaluate(args, device):
    """评测（移植自 deep-text-recognition-benchmark/test.py 的 test 函数）。"""
    opt = build_opt(args, args.train_lmdb, args.val_lmdb, args.save_dir)
    os.makedirs(opt.save_dir, exist_ok=True)

    """ model configuration """
    if 'CTC' in opt.Prediction:
        converter = CTCLabelConverter(opt.character, device)
    else:
        converter = AttnLabelConverter(opt.character, device)
    opt.num_class = len(converter.character)

    model = Model(opt)
    print('model input parameters', opt.imgH, opt.imgW, opt.num_fiducial, opt.input_channel, opt.output_channel,
          opt.hidden_size, opt.num_class, opt.batch_max_length, opt.Transformation, opt.FeatureExtraction,
          opt.SequenceModeling, opt.Prediction)
    if device.type == 'cuda' and torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model).to(device)
    else:
        model = model.to(device)

    # load model
    print('loading pretrained model from %s' % opt.saved_model)
    model.load_state_dict(torch.load(opt.saved_model, map_location=device))

    """ setup loss """
    if 'CTC' in opt.Prediction:
        criterion = torch.nn.CTCLoss(zero_infinity=True).to(device)
    else:
        criterion = torch.nn.CrossEntropyLoss(ignore_index=0).to(device)  # ignore [GO] token = ignore index 0

    """ evaluation """
    model.eval()
    with torch.no_grad():
        log = open(os.path.join(opt.save_dir, 'log_evaluation.txt'), 'a')
        AlignCollate_evaluation = AlignCollate(imgH=opt.imgH, imgW=opt.imgW, keep_ratio_with_pad=opt.PAD)
        eval_data, eval_data_log = hierarchical_dataset(root=opt.eval_data, opt=opt)
        evaluation_loader = torch.utils.data.DataLoader(
            eval_data, batch_size=opt.batch_size,
            shuffle=False,
            num_workers=int(opt.workers),
            collate_fn=AlignCollate_evaluation, pin_memory=True)
        _, accuracy_by_best_model, norm_ED, _, _, _, _, _ = validation(
            model, criterion, evaluation_loader, converter, opt, device)
        log.write(eval_data_log)
        print(f'Accuracy: {accuracy_by_best_model:0.3f}, Norm_ED: {norm_ED:0.3f}')
        log.write(f'Accuracy: {accuracy_by_best_model:0.3f}, Norm_ED: {norm_ED:0.3f}\n')
        log.close()


def main():
    args = parse_args()

    # Windows 下 LMDB + multiprocessing 无法 pickle，强制 workers=0
    if platform.system() == 'Windows' and args.workers > 0:
        print(f"Windows detected: multiprocessing with LMDB causes pickle error. Setting --workers from {args.workers} to 0 automatically.")
        args.workers = 0

    data_root = ROOT / args.data_root
    if not (data_root / 'train_gt.txt').exists():
        raise FileNotFoundError(f"train_gt.txt not found in {data_root}. Run scripts/prepare_recognition.py first.")

    cpu, dev, mem = get_hardware_info(args.device)
    print("=" * 60)
    print(f"Hardware: CPU={cpu}, Device={dev}, Memory={mem}")
    print(f"Params: Batch={args.batch}, Workers={args.workers}, NumIter={args.num_iter}, "
          f"ImgH={args.img_h}, ImgW={args.img_w}, SeqModeling={args.seq_modeling}, "
          f"LR={args.lr}, Adam={args.adam}, EvalOnly={args.eval_only}")
    print("=" * 60)

    train_lmdb = (ROOT / args.train_lmdb).resolve() if args.train_lmdb \
        else (data_root.parent / 'text_recognition_lmdb' / 'train').resolve()
    val_lmdb = (ROOT / args.val_lmdb).resolve() if args.val_lmdb \
        else (data_root.parent / 'text_recognition_lmdb' / 'test').resolve()
    args.train_lmdb = train_lmdb
    args.val_lmdb = val_lmdb

    if not args.skip_lmdb_build:
        if args.rebuild or not train_lmdb.exists():
            build_lmdb(data_root / 'train_gt.txt', data_root / 'images', train_lmdb)
        if args.rebuild or not val_lmdb.exists():
            build_lmdb(data_root / 'test_gt.txt', data_root / 'images', val_lmdb)
    print(f'Train LMDB: {train_lmdb} | Val LMDB: {val_lmdb}')

    if args.saved_model and not Path(args.saved_model).is_absolute():
        args.saved_model = str(ROOT / args.saved_model)
        print(f'Resolved --saved-model to: {args.saved_model}')
    args.save_dir = MODEL_SAVE_ROOT / args.name

    device = get_device(args.device)
    print(f'Using device: {device}')
    set_seed(args.manual_seed, device)

    if args.eval_only:
        if not args.saved_model:
            raise SystemExit('--eval-only requires --saved-model')
        print(f'[Eval] Evaluating {args.saved_model} on {val_lmdb}')
        evaluate(args, device)
    else:
        print(f'[Train] Output will be saved to: {args.save_dir}')
        train(args, device)


if __name__ == '__main__':
    main()
