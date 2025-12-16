import os, math, time, datetime, subprocess, importlib, gc
import torch
import torch.nn as nn
from torch.nn import functional as F
import lightning as pl
from lightning.pytorch.strategies.deepspeed import DeepSpeedStrategy

from src.logger import print0 as print

def console_clear_last_line():
    print('\033[1A', end='\x1b[2K')

class AvgMetric(nn.Module):
    def __init__(self, key:str):
        self.key = key
        self.clear()

    def update(self, outputs):
        self.running_total += outputs[self.key]
        self.count += 1

    def clear(self):
        self.running_total = 0.0
        self.count = 0

    def compute(self):
        return self.running_total / self.count
    
class L2Wrap(torch.autograd.Function):
    @staticmethod
    def forward(ctx, loss, y):
        ctx.save_for_backward(y)
        return loss

    @staticmethod
    def backward(ctx, grad_output):
        y = ctx.saved_tensors[0]
        # to encourage the logits to be close to 0
        factor = 1e-4 / (y.shape[0] * y.shape[1])
        maxx, ids = torch.max(y, -1, keepdim=True)
        gy = torch.zeros_like(y)
        gy.scatter_(-1, ids, maxx * factor)
        return (grad_output, gy)

class LightningModelWrapper(pl.LightningModule):
    def __init__(self, model:nn.Module, args, trainer):
        super().__init__()
        self.model = model
        self.args = args
        self.val_metrics = {'val/loss':AvgMetric('loss'), 'val/acc':AvgMetric('acc')}
        self.train_metrics = dict(epoch_loss=AvgMetric('loss'), loss=AvgMetric('loss'), acc=AvgMetric('acc'))

    def get_real_global_step(self): return int(self.trainer.global_step + self.args.epoch_begin * self.args.epoch_global_steps)
    def get_real_tokens(self): return self.get_real_global_step() * self.args.ctx_len * self.args.global_step_bsz

    def configure_optimizers(self):       
        args = self.args

        optim_groups = self.model.get_optim_groups()

        has_weight_decay = args.weight_decay > 0

        if importlib.util.find_spec('deepspeed'):
            import deepspeed
            from deepspeed.ops.adam import DeepSpeedCPUAdam, FusedAdam
        opt_kwargs = dict(lr=args.lr_init, betas=args.betas, eps=args.adam_eps, bias_correction=True, weight_decay=0, amsgrad=False)        
        if self.deepspeed_offload:
            opt_kwargs['adamw_mode'] = has_weight_decay
            opt_factory = DeepSpeedCPUAdam
        else:
            opt_kwargs['adam_w_mode'] = has_weight_decay
            opt_factory = FusedAdam
            
        return opt_factory(optim_groups, **opt_kwargs)

    @property
    def deepspeed_offload(self) -> bool:
        strategy = self.trainer.strategy
        if isinstance(strategy, DeepSpeedStrategy):
            cfg = strategy.config["zero_optimization"]
            return cfg.get("offload_optimizer") or cfg.get("offload_param")
        return False
    
    def gather_metrics(self, metrics):
        stacked_metrics = torch.stack([metric.compute() for metric in metrics.values()])
        # gather and reduce
        stacked_metrics = self.all_gather(stacked_metrics).mean(dim=0)
        return {key:stacked_metrics[i] for i, key in enumerate(metrics.keys())}

    def _get_loss(self, batch, batch_idx):
        input_ids, labels = batch
        attention_mask = (labels != -100)
        logits = self.model(input_ids, batch_idx, self.trainer.current_epoch)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1))
        loss = L2Wrap.apply(loss, logits)

        # accumulate metrics
        with torch.no_grad():
            preds = logits.argmax(dim=-1)
            acc = preds.eq(labels).sum() / attention_mask.sum().clamp_min(1)
            reduced_outputs = dict(acc=acc, loss=loss.detach().clone().float())

        return loss, reduced_outputs
    

    def save_ckpt(self, suffix:str):
        if 'deepspeed_stage_3' in self.args.strategy or self.trainer.is_global_zero:
            args = self.args

            path = f"{args.proj_dir}/rwkv-{suffix}.pth"
            print(f"Saving {path}...")

            try:
                if 'deepspeed_stage_3' in self.args.strategy:
                    self.trainer.save_checkpoint(path, weights_only=True)
                elif self.trainer.is_global_zero:
                    if args.data_type == 'wds_img':
                        to_save_dict = {}
                        raw_dict = self.model.state_dict()
                        for k in raw_dict:
                            if k.startswith('encoder.') or k.startswith('decoder.'):
                                to_save_dict[k] = raw_dict[k]
                    else:
                        to_save_dict = self.model.state_dict()
                        torch.save(to_save_dict, path)
                console_clear_last_line()
                print(f"Saving {path}... Complete!")
            except Exception as e:
                print('Error\n\n', e, '\n\n')

    def on_train_start(self) -> None:
        args = self.args
        # set current epoch properly so we don't need annoying calculations later on to adjust it
        self.trainer.fit_loop.epoch_progress.current.ready = args.epoch_begin
        self.trainer.fit_loop.epoch_progress.current.completed = args.epoch_begin

    def on_train_batch_start(self, batch, batch_idx: int) -> int | None:
        trainer = self.trainer
        args = self.args

        if batch_idx % args.accumulate_grad_batches == 0:
            real_tokens = self.get_real_tokens()

            # LR schedule
            w_step = args.warmup_steps

            if args.my_exit_tokens != 0: # cosine decay
                warmup_tokens = w_step * args.ctx_len * args.global_step_bsz
                progress = (real_tokens - warmup_tokens) / (abs(args.my_exit_tokens) - warmup_tokens)
                progress = max(0, min(1, progress))
                lr_final_factor = args.lr_final / args.lr_init                
                lr_mult = (0.5 + lr_final_factor / 2) + (0.5 - lr_final_factor / 2) * math.cos(math.pi * progress)
                lr = args.lr_init * lr_mult
                if progress >= 1:
                    self.save_ckpt('final')
                    exit(0)
            if trainer.global_step < w_step:
                lr = lr * (0.01 + 0.99 * trainer.global_step / w_step)

            wd_now = args.weight_decay

            for param_group in trainer.optimizers[0].param_groups:
                if param_group["weight_decay"] > 0:
                    param_group["weight_decay"] = wd_now
                param_group["lr"] = lr * param_group["my_lr_scale"]

            self.lr = lr
            self.wd = wd_now

        if trainer.global_step == 0:
            if trainer.is_global_zero:  # logging
                self.log_file = open(args.proj_dir + "/train_log.txt", "a")
                self.log_file.write(f"NEW RUN {args.my_timestamp}\n{vars(self.args)}\n")
                try:
                    print(f"\n{trainer.strategy.config}\n")
                    self.log_file.write(f"{trainer.strategy.config}\n")
                except:
                    pass
                self.log_file.flush()
                if len(args.wandb) > 0:
                    print("Login to wandb...")
                    import wandb
                    wandb.init(
                        project=args.wandb,
                        name=args.run_name + " " + args.my_timestamp,
                        config=args,
                        save_code=False,
                    )
                    self.wandb = wandb

    def training_step(self, batch, batch_idx):
        loss, reduced_outputs = self._get_loss(batch, batch_idx)
        for metric in self.train_metrics.values():
            metric.update(reduced_outputs)
        return loss
    
    def on_train_batch_end(self, outputs, batch, batch_idx: int) -> None:   
        trainer = self.trainer
        args = self.args

        if (trainer.global_step + 1) % args.gc_interval_train == 0:
            gc.collect()

        token_per_local_step = args.ctx_len * args.global_step_bsz / args.accumulate_grad_batches
        real_step = self.get_real_global_step()
        real_tokens = self.get_real_tokens()

        t_now = time.time_ns()
        kt_s = 0
        try:
            t_cost = (t_now - self.time_ns) / 1e9
            kt_s = token_per_local_step / t_cost / 1000
            if trainer.is_global_zero:  # logging
                self.log("REAL it/s", 1.0 / t_cost, prog_bar=True, on_step=True)
                self.log("Kt/s", kt_s, prog_bar=True, on_step=True)
        except:
            pass
        self.time_ns = t_now

        if (batch_idx + 1) % args.accumulate_grad_batches == 0:
            # we report ungathered epoch_loss here because gathering every time would be slower
            self.log("lr", self.lr, prog_bar=True, on_step=True)
            self.log("loss", self.train_metrics['epoch_loss'].compute(), prog_bar=True, on_step=True)

            if (self.trainer.global_step + 1) % args.log_every_n_steps == 0:
                gathered_metrics = self.gather_metrics(self.train_metrics)
                if not torch.isfinite(gathered_metrics['loss']):
                    print("NaN loss detected during logging. Aborting training.")
                    exit(0)
                self.train_metrics['loss'].clear()
                self.train_metrics['acc'].clear()

                if trainer.is_global_zero:  # logging
                    if len(args.wandb) > 0:
                        log_dict = {"lr": self.lr, "wd": self.wd, "tokens": real_tokens}
                        if kt_s > 0:
                            log_dict["kt/s"] = kt_s
                        log_dict.update(gathered_metrics)
                        self.wandb.log(log_dict, step=int(real_step))

            if args.magic_prime > 0:
                # FIXME - this check was somehow wrong when we used == but worked with >= ?
                if real_step >= int(args.magic_prime // args.global_step_bsz) - 1:
                    self.save_ckpt('final')
                    exit(0)
        

    def on_train_epoch_end(self) -> None:
        args = self.args
        trainer = self.trainer
        gathered_metrics = self.gather_metrics(self.train_metrics)
        self.train_metrics['epoch_loss'].clear()
        if trainer.is_global_zero:  # logging
            self.log_file.write(f"{trainer.current_epoch} {gathered_metrics['epoch_loss']:.6f} {math.exp(gathered_metrics['epoch_loss']):.4f} {self.lr:.8f} {datetime.datetime.now()} {trainer.current_epoch - args.epoch_begin}\n")
            self.log_file.flush()

        if (trainer.is_global_zero) or ('deepspeed_stage_3' in args.strategy):  # save pth
            if (args.epoch_save > 0 and (trainer.current_epoch+1) % args.epoch_save == 0):
                if self.get_real_global_step() < int(args.magic_prime // args.global_step_bsz) - 1:
                    self.save_ckpt(str(trainer.current_epoch))


    def on_validation_epoch_start(self):
        for metric in self.val_metrics.values():
            metric.clear()

    def on_validation_epoch_end(self):
        trainer = self.trainer
        args = self.args

        real_step = self.get_real_global_step()
        real_tokens = self.get_real_tokens()

        gathered_metrics = self.gather_metrics(self.val_metrics)

        if trainer.is_global_zero:  # logging
            if len(args.wandb) > 0:
                log_dict = {"tokens": real_tokens}
                log_dict.update(gathered_metrics)
                self.wandb.log(log_dict, step=int(real_step))
                print(log_dict)

    def validation_step(self, batch, batch_idx):
        loss, reduced_outputs = self._get_loss(batch, batch_idx)
        for metric in self.val_metrics.values():
            metric.update(reduced_outputs)
        return loss
