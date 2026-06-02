# Adaptive CNN Architecture for Weak Contrast Image Enhancement

Novel contributions: **HGCP module · FGDK block · DDPR loss · WC-1K dataset**

---

## Datasets

### 1. WC-1K (Ours — generate locally)
No download needed. Synthesised from DIV2K + BSDS500.

**Step 1 — Download source images:**
- DIV2K: https://data.div2k.net/DIV2K_train_HR.zip  (800 images, 3.3 GB)
- DIV2K valid: https://data.div2k.net/DIV2K_valid_HR.zip
- BSDS500: https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/BSR/BSR_full.tgz

**Step 2 — Place source images:**
```
data/sources/div2k/train_HR/    ← 800 .png files from DIV2K train
data/sources/div2k/valid_HR/    ← 100 .png files from DIV2K valid
data/sources/bsds500/images/train/  ← BSDS500 train images
```

**Step 3 — Run synthesis script:**
```bash
python scripts/prepare_wc1k.py
```
This creates `data/wc1k/` with 800 train / 100 val / 100 test pairs.

---

### 2. LOL (Low-Light dataset, 485 pairs)
- Paper: Chen Wei et al. BMVC 2018
- Download: https://daooshee.github.io/BMVC2018website/
  → Download "our485" zip

**After download:**
```
data/lol/
    train/
        input/   ← rename from 'low'  (400 images)
        target/  ← rename from 'high' (400 images)
    val/
        input/   (45 images)
        target/  (45 images)
    test/
        input/   (40 images)
        target/  (40 images)
```

---

### 3. MIT FiveK (5000 images, Expert C retouching)
- Paper: Bychkovsky et al. CVPR 2011
- Download: https://data.csail.mit.edu/graphics/fivek/
  → Download full dataset (~50 GB raw) OR pre-processed JPEG version

**Recommended JPEG download (faster, ~4 GB):**
https://data.csail.mit.edu/graphics/fivek/

**After download:**
```
data/mit_fivek/
    train/
        input/   (4500 original images)
        target/  (4500 Expert C retouched)
    val/
        input/   (250 images)
        target/  (250 images)
    test/
        input/   (250 images)
        target/  (250 images)
```

---

## Installation

```bash
git clone <your-repo>
cd wcce_net
pip install -r requirements.txt
```

---

## Training

```bash
# Train on WC-1K (our novel dataset)
python scripts/train.py --dataset wc1k --epochs 150 --batch_size 8

# Train on LOL
python scripts/train.py --dataset lol --epochs 150 --batch_size 8

# Resume from checkpoint
python scripts/train.py --dataset wc1k --resume checkpoints/epoch_050.pth
```

---

## Evaluation

```bash
# Evaluate on test split
python scripts/evaluate.py \
    --checkpoint checkpoints/best.pth \
    --dataset wc1k --split test

# Enhance a single image
python scripts/evaluate.py \
    --checkpoint checkpoints/best.pth \
    --image path/to/low_contrast.jpg \
    --output results/qualitative/enhanced.png
```

---

## Project Structure

```
Adaptive-CNN/
├── models/
│   ├── wcce_net.py          ← Full model (WCCENet)
│   ├── hgcp.py              ← HGCP module        [NOVEL]
│   ├── fgdk.py              ← FGDK block         [NOVEL]
│   ├── restormer_block.py   ← Transformer bottleneck
│   ├── attention_blocks.py  ← RCAB, CBAM
│   └── __init__.py
├── losses/
│   ├── ddpr_loss.py         ← DDPR loss          [NOVEL]
│   └── __init__.py
├── utils/
│   ├── datasets.py          ← WC1K, LOL, MITFiveK loaders
│   └── metrics.py           ← PSNR, SSIM, LPIPS, NIQE, BRISQUE
├── scripts/
│   ├── train.py             ← Training loop
│   ├── evaluate.py          ← Evaluation / inference
│   └── prepare_wc1k.py      ← WC-1K synthesis
├── configs/
│   └── default.yaml         ← Hyperparameters
├── data/
│   ├── wc1k/                ← Generated WC-1K pairs
│   ├── lol/                 ← LOL dataset
│   └── mit_fivek/           ← MIT FiveK dataset
├── checkpoints/             ← Saved model weights
├── results/
│   ├── qualitative/         ← Enhanced image outputs
│   └── quantitative/        ← CSV metric files
├── logs/                    ← Training logs + TensorBoard
└── requirements.txt
```
