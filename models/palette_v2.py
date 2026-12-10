"""
PaletteV2: the DiffCR training model (models/model.py -> Palette) with the changes
needed for the experiments. The original files are not modified.

What is different from Palette:
  * Optimizer: parameters whose name contains "sar" get their own learning rate
    (lr * sar_lr_mult). The pretrained DiffCR weights keep the normal lr.
  * Validation after EVERY epoch on the val split, with `val_steps` sampling steps
    (1 = as in the paper). Metrics: MAE and PSNR on RGB in [0, 1], for the EMA weights
    (the ones that are evaluated at the end) and for the raw weights.
  * Checkpoints after every epoch, into one fixed folder per model (`ckpt_dir`):
        last_Network.pth, last_Network_ema.pth, last.state   <- newest epoch, used to resume
        best_Network.pth, best_Network_ema.pth, best.state   <- lowest val MAE (EMA weights)
    Files are written to a temporary name first and then renamed, so a disconnect in
    the middle of saving never leaves a broken checkpoint.
  * history.json in ckpt_dir: one line per epoch (train loss, val metrics, best epoch).
  * n_epoch means the total number of epochs (the original loop ran n_epoch + 1).
"""
import json
import math
import os
import time

import torch
import tqdm

from models.model import Palette


class PaletteV2(Palette):
    def __init__(self, networks, losses, sample_num, task, optimizers, ema_scheduler=None,
                 sar_lr_mult=1.0, val_steps=1, ckpt_dir=None, **kwargs):
        self._defer_resume = True            # Palette.__init__ would resume into the wrong optimizer
        super().__init__(networks, losses, sample_num, task, optimizers, ema_scheduler, **kwargs)
        self._defer_resume = False

        self.val_steps = int(val_steps)
        self.best_score, self.best_epoch = math.inf, 0
        self.ckpt_dir = ckpt_dir or self.opt['path']['checkpoint']
        os.makedirs(self.ckpt_dir, exist_ok=True)

        # ---- optimizer with a separate learning rate for the SAR parameters ----
        net = self.netG.module if self.opt['distributed'] else self.netG
        sar, rest = [], []
        for name, p in net.named_parameters():
            if p.requires_grad:
                (sar if 'sar' in name else rest).append(p)
        opt_args = dict(optimizers[0])
        groups = [{'params': rest}]
        if sar:
            groups.append({'params': sar, 'lr': opt_args['lr'] * sar_lr_mult})
        self.optG = torch.optim.Adam(groups, **opt_args)
        self.optimizers = [self.optG]
        self.logger.info('Optimizer: {:,d} params at lr {:g}, {:,d} SAR params at lr {:g}'.format(
            sum(p.numel() for p in rest), opt_args['lr'],
            sum(p.numel() for p in sar), opt_args['lr'] * (sar_lr_mult if sar else 0)))

        self.resume_training()

    # ------------------------------------------------------------------ resume
    def resume_training(self):
        if getattr(self, '_defer_resume', False):
            return
        super().resume_training()            # loads <resume_state>.state if it exists (epoch, iter, optimizer)
        rs = self.opt['path']['resume_state']
        if self.phase == 'train' and rs and os.path.exists(f'{rs}.state'):
            st = torch.load(f'{rs}.state', map_location='cpu')
            self.best_score = st.get('best_score', math.inf)
            self.best_epoch = st.get('best_epoch', 0)
            self.logger.info(f'Resumed at epoch {self.epoch} (best so far: epoch {self.best_epoch}, val MAE {self.best_score:.5f})')

    # ------------------------------------------------------------------ saving
    def _save(self, obj, path):
        tmp = path + '.tmp'
        torch.save(obj, tmp)
        os.replace(tmp, path)

    def save_tagged(self, tag):
        """Write <tag>_Network.pth, <tag>_Network_ema.pth and <tag>.state into ckpt_dir."""
        if self.opt['global_rank'] != 0:
            return
        unwrap = lambda n: n.module if hasattr(n, 'module') else n
        label = unwrap(self.netG).__class__.__name__
        nets = [(self.netG, label)]
        if self.ema_scheduler is not None:
            nets.append((self.netG_EMA, label + '_ema'))
        for net, lab in nets:
            sd = {k: v.detach().cpu() for k, v in unwrap(net).state_dict().items()}
            self._save(sd, os.path.join(self.ckpt_dir, f'{tag}_{lab}.pth'))
        state = {'epoch': self.epoch, 'iter': self.iter,
                 'optimizers': [o.state_dict() for o in self.optimizers],
                 'schedulers': [s.state_dict() for s in self.schedulers],
                 'best_score': self.best_score, 'best_epoch': self.best_epoch}
        self._save(state, os.path.join(self.ckpt_dir, f'{tag}.state'))

    # -------------------------------------------------------------- validation
    @torch.no_grad()
    def _validate(self, net):
        net.eval()
        maes, psnrs = [], []
        with torch.random.fork_rng(devices=[torch.cuda.current_device()] if torch.cuda.is_available() else []):
            torch.manual_seed(0)             # same starting noise every epoch -> comparable numbers
            for data in self.val_loader:
                cond = self.set_device(data['cond_image'])
                gt = self.set_device(data['gt_image'])
                out, _ = net.restoration(cond, y_0=torch.zeros_like(gt), steps=self.val_steps)
                p = ((out.float() + 1) / 2).clamp(0, 1)
                g = ((gt.float() + 1) / 2).clamp(0, 1)
                for i in range(p.shape[0]):
                    d = p[i] - g[i]
                    maes.append(d.abs().mean().item())
                    psnrs.append((10 * torch.log10(1 / d.pow(2).mean().clamp_min(1e-12))).item())
        return sum(maes) / len(maes), sum(psnrs) / len(psnrs)

    def val_step(self):
        unwrap = lambda n: n.module if hasattr(n, 'module') else n
        res = {}
        nets = [('raw', unwrap(self.netG))]
        if self.ema_scheduler is not None:
            nets.insert(0, ('ema', unwrap(self.netG_EMA)))
        for tag, net in nets:
            dev = next(net.parameters()).device
            net.set_new_noise_schedule(device=dev, phase='test')       # same schedule as evaluate_allclear.py
            mae, psnr = self._validate(net)
            res[f'val_{tag}/mae'], res[f'val_{tag}/psnr'] = mae, psnr
        unwrap(self.netG).set_new_noise_schedule(device=next(self.netG.parameters()).device, phase='train')
        self.netG.train()
        return res

    # ------------------------------------------------------------------- train
    def train(self):
        n_epoch = self.opt['train']['n_epoch']
        hist_path = os.path.join(self.ckpt_dir, 'history.json')
        history = json.load(open(hist_path)) if os.path.exists(hist_path) else []
        history = [h for h in history if h['epoch'] <= self.epoch]     # drop epochs that were not saved
        if self.epoch >= n_epoch:
            self.logger.info(f'Already trained {self.epoch}/{n_epoch} epochs. Nothing to do.')
        while self.epoch < n_epoch:
            self.epoch += 1
            t0 = time.time()
            train_log = self.train_step()
            log = {'epoch': self.epoch, 'iters': self.iter,
                   **{k: float(v) for k, v in train_log.items()}, 'train_min': round((time.time() - t0) / 60, 1)}

            if self.val_loader is not None:
                t1 = time.time()
                log.update(self.val_step())
                log['val_min'] = round((time.time() - t1) / 60, 1)
                score = log.get('val_ema/mae', log.get('val_raw/mae'))
                if score < self.best_score:
                    self.best_score, self.best_epoch = score, self.epoch
                    self.save_tagged('best')
            self.save_tagged('last')
            log.update({'best_epoch': self.best_epoch, 'best_val_mae': self.best_score})

            history.append(log)
            tmp = hist_path + '.tmp'
            json.dump(history, open(tmp, 'w'), indent=1)
            os.replace(tmp, hist_path)
            msg = '  '.join(f'{k} {v:.5f}' if isinstance(v, float) else f'{k} {v}' for k, v in log.items())
            self.logger.info(msg)
            print(msg, flush=True)
        self.logger.info('Number of Epochs has reached the limit, End.')
