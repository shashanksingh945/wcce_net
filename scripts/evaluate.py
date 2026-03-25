"""
scripts/evaluate.py
Evaluation and inference script for WCCE-Net.

Usage:
    # Evaluate on test split
    python scripts/evaluate.py --checkpoint checkpoints/best.pth \
                                --dataset wc1k --split test

    # Enhance a single image
    python scripts/evaluate.py --checkpoint checkpoints/best.pth \
                                --image path/to/image.jpg \
                                --output results/enhanced.png
"""

import sys
import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision       import transforms
from PIL               import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models  import WCCENet
from utils.datasets import WC1KDataset, LOLDataset, MITFiveKDataset
from utils.metrics  import compute_all_metrics


DATASETS = {
    'wc1k':      WC1KDataset,
    'lol':       LOLDataset,
    'mit_fivek': MITFiveKDataset,
}


def load_model(ckpt_path: str, device: torch.device) -> WCCENet:
    model = WCCENet(base_ch=64, bottleneck_depth=4).to(device)
    ckpt  = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt['model'])
    model.eval()
    return model


@torch.no_grad()
def tta_predict(model, inp: torch.Tensor) -> torch.Tensor:
    """
    Test-Time Augmentation: average predictions from 8 augmentations
    (4 rotations x 2 flips).  Consistent orientation is restored by
    applying the inverse transform to each prediction before averaging.
    """
    preds = []
    for k in range(4):                      # 0, 90, 180, 270 degrees
        for flip in [False, True]:
            x = torch.rot90(inp, k=k, dims=[-2, -1])
            if flip:
                x = torch.flip(x, dims=[-1])
            p = model(x)
            if flip:                         # undo flip
                p = torch.flip(p, dims=[-1])
            p = torch.rot90(p, k=-k, dims=[-2, -1])   # undo rotation
            preds.append(p)
    return torch.stack(preds, dim=0).mean(dim=0)


@torch.no_grad()
def evaluate_dataset(model, loader, device, use_tta: bool = True) -> dict:
    totals = {k: 0.0 for k in ['psnr', 'ssim', 'lpips', 'niqe', 'brisque']}
    n = 0
    for batch in loader:
        inp  = batch['input'].to(device)
        tgt  = batch['target'].to(device)
        pred = tta_predict(model, inp) if use_tta else model(inp)
        m    = compute_all_metrics(pred, tgt)
        for k in totals:
            totals[k] += m[k]
        n += 1
    return {k: v / n for k, v in totals.items()}


@torch.no_grad()
def enhance_single(model, image_path: str,
                   output_path: str, device: torch.device):
    to_tensor = transforms.ToTensor()
    img = Image.open(image_path).convert('RGB')
    inp = to_tensor(img).unsqueeze(0).to(device)
    pred = model(inp).squeeze(0).cpu()
    out  = transforms.ToPILImage()(pred.clamp(0, 1))
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    out.save(output_path)
    print(f"Saved enhanced image to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Evaluate / infer WCCE-Net')
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--dataset',    type=str, default=None,
                        choices=['wc1k', 'lol', 'mit_fivek'])
    parser.add_argument('--split',      type=str, default='test')
    parser.add_argument('--image',      type=str, default=None,
                        help='Single image for inference')
    parser.add_argument('--tta',         action='store_true', default=True,
                        help='Use test-time augmentation (default: on)')
    parser.add_argument('--output',     type=str,
                        default='results/qualitative/enhanced.png')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model  = load_model(args.checkpoint, device)
    print(f"Loaded checkpoint: {args.checkpoint}")

    if args.image:
        enhance_single(model, args.image, args.output, device)

    elif args.dataset:
        DS = DATASETS[args.dataset]
        ds = DS(root=f'data/{args.dataset}', split=args.split,
                patch_size=512, augment=False)
        loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=2)

        print(f"Evaluating on {args.dataset}/{args.split} "
              f"({len(loader)} images)... TTA={'ON' if args.tta else 'OFF'}")
        metrics = evaluate_dataset(model, loader, device, use_tta=args.tta)

        print("\n===== Results =====")
        for k, v in metrics.items():
            print(f"  {k.upper():8s}: {v:.4f}")

        # Save to CSV
        out_csv = Path('results/quantitative') / \
                  f"{args.dataset}_{args.split}.csv"
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(out_csv, 'w') as f:
            f.write(','.join(metrics.keys()) + '\n')
            f.write(','.join(f'{v:.4f}' for v in metrics.values()) + '\n')
        print(f"\nSaved to: {out_csv}")


if __name__ == '__main__':
    main()