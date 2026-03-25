"""
scripts/prepare_wc1k.py
Synthesise the WC-1K weak contrast benchmark dataset.

Usage:
    # Download DIV2K and BSDS500 first, then:
    python scripts/prepare_wc1k.py \
        --div2k_train  data/sources/div2k/train_HR \
        --div2k_val    data/sources/div2k/valid_HR \
        --bsds         data/sources/bsds500/images/train \
        --out_root     data/wc1k

Output structure:
    data/wc1k/
        train/  input/ (800 images)  target/ (800 images)
        val/    input/ (100 images)  target/ (100 images)
        test/   input/ (100 images)  target/ (100 images)
"""

import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.datasets import synthesise_wc1k


def main():
    parser = argparse.ArgumentParser(description='Prepare WC-1K dataset')
    parser.add_argument('--div2k_train', type=str,
                        default='data/sources/div2k/train_HR')
    parser.add_argument('--div2k_val',   type=str,
                        default='data/sources/div2k/valid_HR')
    parser.add_argument('--bsds',        type=str,
                        default='data/sources/bsds500/images/train')
    parser.add_argument('--out_root',    type=str, default='data/wc1k')
    args = parser.parse_args()

    print("=== Generating WC-1K training split (800 pairs) ===")
    synthesise_wc1k(args.div2k_train, f'{args.out_root}/train',
                    n_images=800, seed=42)

    print("=== Generating WC-1K validation split (100 pairs) ===")
    synthesise_wc1k(args.div2k_val, f'{args.out_root}/val',
                    n_images=100, seed=43)

    print("=== Generating WC-1K test split (100 pairs) ===")
    synthesise_wc1k(args.bsds, f'{args.out_root}/test',
                    n_images=100, seed=44)

    print("\nWC-1K dataset ready at:", args.out_root)


if __name__ == '__main__':
    main()
