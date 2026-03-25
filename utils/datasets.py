"""
utils/datasets.py
Dataset classes for WCCE-Net training and evaluation.

Supported datasets:
  1. WC-1K   — our novel weak-contrast benchmark (synthetic pairs)
  2. LOL     — low-light enhancement benchmark (485 pairs)
  3. MITFiveK — expert-retouched image dataset (5000 images)
"""

import os
import random
from pathlib import Path
from typing  import Tuple, Optional, List

import torch
from torch.utils.data import Dataset
from torchvision       import transforms
from PIL               import Image
import numpy as np


# ------------------------------------------------------------------ #
#  Base paired dataset
# ------------------------------------------------------------------ #
class PairedImageDataset(Dataset):
    """
    Generic paired image dataset.

    Expects folder structure:
        root/
            input/   ← degraded images
            target/  ← ground-truth images
    File names must match between the two folders.
    """

    def __init__(self,
                 root: str,
                 split: str = 'train',
                 patch_size: int = 256,
                 augment: bool = True):
        self.root       = Path(root) / split
        self.patch_size = patch_size
        self.augment    = augment and (split == 'train')

        self.input_dir  = self.root / 'input'
        self.target_dir = self.root / 'target'

        exts = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}
        self.fnames = sorted([
            f.name for f in self.input_dir.iterdir()
            if f.suffix.lower() in exts
        ])

        if len(self.fnames) == 0:
            raise FileNotFoundError(
                f"No images found in {self.input_dir}. "
                "Check your data directory structure.")

        self.to_tensor = transforms.ToTensor()

    def __len__(self) -> int:
        return len(self.fnames)

    def _random_crop(self,
                     inp: Image.Image,
                     tgt: Image.Image,
                     size: int) -> Tuple[Image.Image, Image.Image]:
        W, H = inp.size
        if W < size or H < size:
            inp = transforms.Resize((size, size))(inp)
            tgt = transforms.Resize((size, size))(tgt)
            return inp, tgt
        x = random.randint(0, W - size)
        y = random.randint(0, H - size)
        return (inp.crop((x, y, x + size, y + size)),
                tgt.crop((x, y, x + size, y + size)))

    def _augment(self,
                 inp: torch.Tensor,
                 tgt: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Horizontal flip
        if random.random() > 0.5:
            inp = torch.flip(inp, [-1])
            tgt = torch.flip(tgt, [-1])
        # Vertical flip
        if random.random() > 0.5:
            inp = torch.flip(inp, [-2])
            tgt = torch.flip(tgt, [-2])
        # 90° rotation
        k = random.randint(0, 3)
        if k > 0:
            inp = torch.rot90(inp, k, [-2, -1])
            tgt = torch.rot90(tgt, k, [-2, -1])
        return inp, tgt

    def __getitem__(self, idx: int) -> dict:
        fname = self.fnames[idx]

        inp_img = Image.open(self.input_dir  / fname).convert('RGB')
        tgt_img = Image.open(self.target_dir / fname).convert('RGB')

        if self.augment:
            inp_img, tgt_img = self._random_crop(
                inp_img, tgt_img, self.patch_size)

        inp = self.to_tensor(inp_img)   # [0, 1]
        tgt = self.to_tensor(tgt_img)

        if self.augment:
            inp, tgt = self._augment(inp, tgt)

        return {'input': inp, 'target': tgt, 'fname': fname}


# ------------------------------------------------------------------ #
#  WC-1K Dataset
# ------------------------------------------------------------------ #
class WC1KDataset(PairedImageDataset):
    """
    WC-1K: Weak Contrast benchmark dataset (our contribution).

    Structure:
        data/wc1k/
            train/ input/ + target/
            val/   input/ + target/
            test/  input/ + target/

    Degradation protocol (applied to generate synthetic pairs):
      1. Gamma compression: I' = I^γ,  γ ~ U(0.35, 0.60)
      2. Mid-grey blend:    I'' = α*0.5 + (1-α)*I',  α ~ U(0.15, 0.35)
      3. Mild haze:         atmospheric scattering model, β ~ U(0.5, 1.2)
    """

    def __init__(self, root: str = 'data/wc1k', **kwargs):
        super().__init__(root, **kwargs)


# ------------------------------------------------------------------ #
#  LOL Dataset
# ------------------------------------------------------------------ #
class LOLDataset(PairedImageDataset):
    """
    LOL: Low-Light dataset (485 pairs, Chen Wei et al. BMVC 2018).

    Download: https://daooshee.github.io/BMVC2018website/

    Structure after extraction:
        data/lol/
            train/ input/ + target/
            val/   input/ + target/
            test/  input/ + target/

    Note: original LOL folder names are 'low' and 'high'.
    Rename to 'input' and 'target' to match this loader,
    or override input_dir / target_dir after construction.
    """

    def __init__(self, root: str = 'data/lol', **kwargs):
        super().__init__(root, **kwargs)


# ------------------------------------------------------------------ #
#  MIT FiveK Dataset
# ------------------------------------------------------------------ #
class MITFiveKDataset(PairedImageDataset):
    """
    MIT FiveK: 5000 raw images, each retouched by 5 experts.
    We use Expert C retouching as the target (common practice).

    Download: https://data.csail.mit.edu/graphics/fivek/

    Structure:
        data/mit_fivek/
            train/ input/ + target/
            val/   input/ + target/
            test/  input/ + target/

    Recommended split: 4500 train / 250 val / 250 test.
    """

    def __init__(self, root: str = 'data/mit_fivek', **kwargs):
        super().__init__(root, **kwargs)


# ------------------------------------------------------------------ #
#  WC-1K Synthesis Script helper
# ------------------------------------------------------------------ #
def synthesise_wc1k(src_dir: str,
                    out_dir: str,
                    n_images: int = 1000,
                    seed: int = 42):
    """
    Generate WC-1K pairs from a clean image source (e.g. DIV2K / BSDS500).

    Call this once before training:
        from utils.datasets import synthesise_wc1k
        synthesise_wc1k('data/div2k/train_HR', 'data/wc1k/train', 800)
        synthesise_wc1k('data/div2k/valid_HR', 'data/wc1k/val',   100)

    Args:
        src_dir  : folder of clean high-quality images
        out_dir  : output folder (will create input/ and target/ subfolders)
        n_images : number of pairs to generate
        seed     : random seed for reproducibility
    """
    import shutil
    rng = np.random.default_rng(seed)

    src_dir = Path(src_dir)
    out_inp = Path(out_dir) / 'input'
    out_tgt = Path(out_dir) / 'target'
    out_inp.mkdir(parents=True, exist_ok=True)
    out_tgt.mkdir(parents=True, exist_ok=True)

    exts   = {'.png', '.jpg', '.jpeg'}
    files  = sorted([f for f in src_dir.iterdir()
                     if f.suffix.lower() in exts])
    files  = files[:n_images]

    for idx, fpath in enumerate(files):
        img = np.array(Image.open(fpath).convert('RGB')).astype(np.float32) / 255.0

        # Step 1: gamma compression
        gamma = rng.uniform(0.35, 0.60)
        compressed = np.power(img, gamma)

        # Step 2: mid-grey blend
        alpha = rng.uniform(0.15, 0.35)
        blended = alpha * 0.5 + (1 - alpha) * compressed

        # Step 3: atmospheric haze
        beta = rng.uniform(0.5, 1.2)
        depth = rng.uniform(0.1, 1.0, size=(img.shape[0], img.shape[1], 1))
        transmission = np.exp(-beta * depth)
        hazy = blended * transmission + (1 - transmission) * 0.9

        hazy  = np.clip(hazy,  0.0, 1.0)
        clean = np.clip(img,   0.0, 1.0)

        name = f'{idx:05d}.png'
        Image.fromarray((clean * 255).astype(np.uint8)).save(out_tgt / name)
        Image.fromarray((hazy  * 255).astype(np.uint8)).save(out_inp / name)

        if (idx + 1) % 100 == 0:
            print(f"  Generated {idx + 1}/{len(files)} pairs")

    print(f"WC-1K synthesis done → {out_dir}")
