"""文本识别推理（移植自 deep-text-recognition-benchmark/demo.py，Apache-2.0）。

对图片文件夹中的文本图片做批量识别，输出每张图的预测标签与置信度。
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn.functional as F
import torch.utils.data

from recognition.dataset import AlignCollate, RawDataset
from recognition.model import Model
from recognition.utils import AttnLabelConverter, CTCLabelConverter

DEFAULT_CHARACTER = '-0123456789'


def parse_args():
    parser = argparse.ArgumentParser(description="Recognize text images in a folder")
    parser.add_argument('--image-folder', required=True, help='path to image_folder which contains text images')
    parser.add_argument('--saved-model', required=True, help="path to saved_model (relative to project root or absolute)")
    parser.add_argument('--workers', type=int, default=0, help='number of data loading workers')
    parser.add_argument('--batch-size', type=int, default=64, help='input batch size')
    parser.add_argument('--batch-max-length', type=int, default=25, help='maximum-label-length')
    parser.add_argument('--img-h', type=int, default=32, help='the height of the input image')
    parser.add_argument('--img-w', type=int, default=100, help='the width of the input image')
    parser.add_argument('--rgb', action='store_true', help='use rgb input')
    parser.add_argument('--character', type=str, default=DEFAULT_CHARACTER, help='character label')
    parser.add_argument('--seq-modeling', type=str, default='None', choices=['None', 'BiLSTM'], help='SequenceModeling stage')
    parser.add_argument('--prediction', type=str, default='CTC', choices=['CTC', 'Attn'], help='Prediction stage')
    parser.add_argument('--output', type=str, default='', help='write results to this file (default: print only)')
    return parser.parse_args()


def get_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    if hasattr(torch, 'xpu') and torch.xpu.is_available():
        return torch.device('xpu')
    return torch.device('cpu')


def main():
    args = parse_args()
    device = get_device()
    print(f'Using device: {device}')

    if args.saved_model and not Path(args.saved_model).is_absolute():
        args.saved_model = str(ROOT / args.saved_model)

    if 'CTC' in args.prediction:
        converter = CTCLabelConverter(args.character, device)
    else:
        converter = AttnLabelConverter(args.character, device)

    opt = argparse.Namespace(
        Transformation='None', FeatureExtraction='ResNet', SequenceModeling=args.seq_modeling,
        Prediction=args.prediction, num_fiducial=20, imgH=args.img_h, imgW=args.img_w,
        input_channel=3 if args.rgb else 1, output_channel=512, hidden_size=256,
        num_class=len(converter.character), batch_max_length=args.batch_max_length,
        rgb=args.rgb,
    )
    model = Model(opt)
    model = model.to(device)
    print('loading pretrained model from %s' % args.saved_model)
    model.load_state_dict(torch.load(args.saved_model, map_location=device))

    AlignCollate_demo = AlignCollate(imgH=args.img_h, imgW=args.img_w, keep_ratio_with_pad=False)
    demo_data = RawDataset(root=args.image_folder, opt=opt)  # use RawDataset
    demo_loader = torch.utils.data.DataLoader(
        demo_data, batch_size=args.batch_size,
        shuffle=False,
        num_workers=int(args.workers),
        collate_fn=AlignCollate_demo, pin_memory=True)

    log = open(args.output, 'w') if args.output else None
    dashed_line = '-' * 80
    head = f'{"image_path":25s}\t{"predicted_labels":25s}\tconfidence score'
    print(f'{dashed_line}\n{head}\n{dashed_line}')
    if log:
        log.write(f'{dashed_line}\n{head}\n{dashed_line}\n')

    model.eval()
    with torch.no_grad():
        for image_tensors, image_path_list in demo_loader:
            batch_size = image_tensors.size(0)
            image = image_tensors.to(device)
            # For max length prediction
            length_for_pred = torch.IntTensor([args.batch_max_length] * batch_size).to(device)
            text_for_pred = torch.LongTensor(batch_size, args.batch_max_length + 1).fill_(0).to(device)

            if 'CTC' in args.prediction:
                preds = model(image, text_for_pred)
                # Select max probabilty (greedy decoding) then decode index to character
                preds_size = torch.IntTensor([preds.size(1)] * batch_size)
                _, preds_index = preds.max(2)
                preds_str = converter.decode(preds_index, preds_size)
            else:
                preds = model(image, text_for_pred, is_train=False)
                # select max probabilty (greedy decoding) then decode index to character
                _, preds_index = preds.max(2)
                preds_str = converter.decode(preds_index, length_for_pred)

            preds_prob = F.softmax(preds, dim=2)
            preds_max_prob, _ = preds_prob.max(dim=2)
            for img_name, pred, pred_max_prob in zip(image_path_list, preds_str, preds_max_prob):
                if 'Attn' in args.prediction:
                    pred_EOS = pred.find('[s]')
                    pred = pred[:pred_EOS]  # prune after "end of sentence" token ([s])
                    pred_max_prob = pred_max_prob[:pred_EOS]

                # calculate confidence score (= multiply of pred_max_prob)
                confidence_score = pred_max_prob.cumprod(dim=0)[-1]

                print(f'{img_name:25s}\t{pred:25s}\t{confidence_score:0.4f}')
                if log:
                    log.write(f'{img_name:25s}\t{pred:25s}\t{confidence_score:0.4f}\n')

    if log:
        log.close()


if __name__ == '__main__':
    main()
