"""
scripts/train.py  -  WCCE-Net Training Script v4 (NaN-safe)

Fixes over v3:
  1. Per-batch NaN/Inf detection  - bad batch is skipped, weights never poisoned
  2. Auto-recovery from NaN       - reloads best.pth if NaN persists for >3 epochs
  3. Lower default LR  1e-4       - was 2e-4; prevents explosion when SSIM kicks in
  4. Tighter grad clip  0.5       - was 1.0
  5. Adam eps=1e-7                - safer than 1e-8 for fp16
  6. AMP growth_interval=200      - reduces overflow frequency
  7. FutureWarning fix            - uses torch.amp.autocast / torch.amp.GradScaler

Usage:
    python scripts/train.py --dataset lol --epochs 150 --batch_size 8
"""

import sys, argparse, time, logging, math, platform
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data         import DataLoader
from torch.optim              import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.amp                import autocast, GradScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models           import WCCENet
from losses           import DDPRLoss
from utils.datasets   import WC1KDataset, LOLDataset, MITFiveKDataset
from utils.metrics    import psnr, ssim


def get_logger(log_dir):
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger('wcce_net')
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fh = logging.FileHandler(f'{log_dir}/train.log', encoding='utf-8')
    ch = logging.StreamHandler()
    try:
        ch.stream.reconfigure(encoding='utf-8', errors='replace')
    except AttributeError:
        pass
    fmt = logging.Formatter('[%(asctime)s] %(message)s', '%Y-%m-%d %H:%M:%S')
    fh.setFormatter(fmt); ch.setFormatter(fmt)
    logger.addHandler(fh);  logger.addHandler(ch)
    return logger


DATASETS = {'wc1k': WC1KDataset, 'lol': LOLDataset, 'mit_fivek': MITFiveKDataset}

def build_loaders(args):
    DS = DATASETS[args.dataset]
    train_ds = DS(root=f'data/{args.dataset}', split='train',
                  patch_size=args.patch_size, augment=True)
    val_ds   = DS(root=f'data/{args.dataset}', split='val',
                  patch_size=args.patch_size, augment=False)
    nw     = 0 if platform.system() == 'Windows' else 4
    nw_val = 0 if platform.system() == 'Windows' else 2
    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True,  num_workers=nw,
                              pin_memory=True, drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=1,
                              shuffle=False, num_workers=nw_val,
                              pin_memory=True)
    return train_loader, val_loader


def is_bad(tensor):
    return not torch.all(torch.isfinite(tensor)).item()


def train_one_epoch(model, loader, criterion, optimizer,
                    device, epoch, logger, scaler):
    model.train()
    total_loss  = 0.0
    skipped     = 0
    nan_batches = 0
    t0          = time.time()
    use_amp     = (device.type == 'cuda')

    for step, batch in enumerate(loader):
        inp = batch['input'].to(device,  non_blocking=True)
        tgt = batch['target'].to(device, non_blocking=True)

        if is_bad(inp) or is_bad(tgt):
            logger.info(f"  [bad data step {step}] skipped")
            skipped += 1
            continue

        optimizer.zero_grad()

        try:
            with autocast('cuda', enabled=use_amp):
                # Intermediate supervision active for first 40 epochs
                use_is = (epoch < 40)
                if use_is:
                    pred, aux = model(inp, return_aux=True)
                else:
                    pred      = model(inp, return_aux=False)

                losses   = criterion(pred, tgt, epoch)
                loss_val = losses['total']

                # Add IS auxiliary loss (weight 0.3, L1 on dec2 output)
                if use_is:
                    aux_loss = torch.mean(torch.abs(aux - tgt))
                    loss_val = loss_val + 0.3 * aux_loss

            if is_bad(loss_val):
                nan_batches += 1
                logger.info(f"  [NaN loss step {step}] skipped  nan_batches={nan_batches}")
                optimizer.zero_grad()
                continue

            if use_amp:
                scaler.scale(loss_val).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss_val.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
                optimizer.step()

            total_loss += loss_val.item()

            if (step + 1) % 10 == 0:
                logger.info(
                    f"Epoch {epoch:3d} | Step {step+1:4d}/{len(loader)} | "
                    f"L={losses['total']:.4f}  L1={losses['l1']:.4f}  "
                    f"SSIM={losses['ssim']:.4f}  FFT={losses['fft']:.4f}  "
                    f"lS={losses['lam_s']:.3f}  lF={losses['lam_f']:.3f}"
                )

        except RuntimeError as e:
            if 'out of memory' in str(e).lower():
                torch.cuda.empty_cache()
                skipped += 1
                logger.info(f"  [OOM step {step}] skipped  try --batch_size 2 --patch_size 128")
                continue
            raise

    n_done  = len(loader) - skipped - nan_batches
    avg     = total_loss / max(n_done, 1)
    elapsed = time.time() - t0
    logger.info(f"Epoch {epoch:3d} done | avg_loss={avg:.4f} | "
                f"time={elapsed:.1f}s | skipped={skipped} | nan_batches={nan_batches}")
    return avg, nan_batches


@torch.no_grad()
def validate(model, loader, device, epoch, logger):
    model.eval()
    psnr_sum = ssim_sum = 0.0
    for batch in loader:
        inp = batch['input'].to(device)
        tgt = batch['target'].to(device)
        with autocast('cuda', enabled=(device.type == 'cuda')):
            pred = model(inp)
        pred_f = pred.float().clamp(0, 1)
        tgt_f  = tgt.float().clamp(0, 1)
        p = psnr(pred_f, tgt_f)
        s = ssim(pred_f, tgt_f)
        if math.isfinite(p) and math.isfinite(s):
            psnr_sum += p
            ssim_sum += s
    n = len(loader)
    avg_psnr = psnr_sum / n
    avg_ssim = ssim_sum / n
    logger.info(f"Epoch {epoch:3d} val  | PSNR={avg_psnr:.2f}  SSIM={avg_ssim:.4f}")
    return avg_psnr, avg_ssim


def main():
    parser = argparse.ArgumentParser(description='Train WCCE-Net')
    parser.add_argument('--dataset',    type=str,   default='lol',
                        choices=['wc1k', 'lol', 'mit_fivek'])
    parser.add_argument('--epochs',     type=int,   default=150)
    parser.add_argument('--batch_size', type=int,   default=8)
    parser.add_argument('--patch_size', type=int,   default=128)
    parser.add_argument('--lr',         type=float, default=1e-4)
    parser.add_argument('--base_ch',    type=int,   default=64)
    parser.add_argument('--btl_depth',  type=int,   default=4)
    parser.add_argument('--resume',     type=str,   default=None)
    parser.add_argument('--log_dir',    type=str,   default='logs')
    parser.add_argument('--ckpt_dir',   type=str,   default='checkpoints')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger = get_logger(args.log_dir)
    logger.info(f"Device : {device}")
    logger.info(f"Config : {vars(args)}")

    if device.type == 'cuda':
        torch.cuda.empty_cache()

    model = WCCENet(base_ch=args.base_ch,
                    bottleneck_depth=args.btl_depth).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Parameters: {n_params:,}")

    scaler = GradScaler('cuda', enabled=(device.type == 'cuda'),
                        growth_interval=200)

    criterion = DDPRLoss(lam_s_max=0.15, lam_f_max=0.12,
                         e1=20, e2=60, tau=10.0)

    optimizer = Adam(model.parameters(), lr=args.lr,
                     betas=(0.9, 0.999), eps=1e-7)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    start_epoch = 0
    best_psnr   = 0.0
    best_ckpt   = Path(args.ckpt_dir) / 'best.pth'

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        start_epoch = ckpt['epoch'] + 1
        best_psnr   = ckpt.get('best_psnr', 0.0)
        logger.info(f"Resumed from epoch {ckpt['epoch']}, PSNR={best_psnr:.2f}")

    train_loader, val_loader = build_loaders(args)
    logger.info(f"Train batches: {len(train_loader)} | Val batches: {len(val_loader)}")
    Path(args.ckpt_dir).mkdir(parents=True, exist_ok=True)

    consecutive_nan_epochs = 0

    for epoch in range(start_epoch, args.epochs):
        avg_loss, nan_batches = train_one_epoch(
            model, train_loader, criterion,
            optimizer, device, epoch, logger, scaler
        )
        scheduler.step()

        # Auto-recovery: reload best checkpoint when NaN persists
        if not math.isfinite(avg_loss):
            consecutive_nan_epochs += 1
            logger.info(f"  [NaN epoch {epoch}] consecutive={consecutive_nan_epochs}")
            if consecutive_nan_epochs >= 3 and best_ckpt.exists():
                logger.info(f"  [Recovery] Reloading {best_ckpt}")
                ckpt = torch.load(best_ckpt, map_location=device)
                model.load_state_dict(ckpt['model'])
                optimizer.load_state_dict(ckpt['optimizer'])
                for pg in optimizer.param_groups:
                    pg['lr'] = pg['lr'] * 0.5
                logger.info(f"  [Recovery] LR halved to {optimizer.param_groups[0]['lr']:.2e}")
                consecutive_nan_epochs = 0
            continue
        else:
            consecutive_nan_epochs = 0

        if (epoch + 1) % 5 == 0 or epoch == args.epochs - 1:
            val_psnr, val_ssim = validate(model, val_loader,
                                          device, epoch, logger)
            ckpt = {
                'epoch':     epoch,
                'model':     model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'best_psnr': best_psnr,
            }
            torch.save(ckpt, f'{args.ckpt_dir}/epoch_{epoch:03d}.pth')

            if math.isfinite(val_psnr) and val_psnr > best_psnr:
                best_psnr = val_psnr
                ckpt['best_psnr'] = best_psnr
                torch.save(ckpt, str(best_ckpt))
                logger.info(f"  *** New best PSNR: {best_psnr:.2f} ***")

    logger.info(f"Training complete. Best PSNR: {best_psnr:.2f} dB")


if __name__ == '__main__':
    main()