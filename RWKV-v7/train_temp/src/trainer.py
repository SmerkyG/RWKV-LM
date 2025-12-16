import os, math, time, datetime, subprocess
import torch
from torch.utils.data import DataLoader
import lightning as pl
from lightning_utilities.core.rank_zero import rank_zero_info, rank_zero_only

# def save_ckpt(args, trainer, save_dict, file):
#     if 'deepspeed_stage_3' in args.strategy:
#         trainer.save_checkpoint(file, weights_only=True)
#     else:
#         torch.save(save_dict, file)

# class train_callback(pl.Callback):
#     def __init__(self, args):
#         super().__init__()
#         self.args = args
#         # self.log_period_loss_sum = 0
#         # self.epoch_loss_sum = 0
#         # self.epoch_loss_count = 0

#     # def on_train_start(self, trainer, pl_module) -> None:
#     #     args = self.args
#     #     # set current epoch properly so we don't need annoying calculations later on to adjust it
#     #     trainer.fit_loop.epoch_progress.current.ready = args.epoch_begin
#     #     trainer.fit_loop.epoch_progress.current.completed = args.epoch_begin

#     # def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
#     #     args = self.args

#     #     if batch_idx % args.accumulate_grad_batches == 0:
#     #         real_tokens = pl_module.get_real_tokens()

#     #         # LR schedule
#     #         w_step = args.warmup_steps

#     #         if args.my_exit_tokens != 0: # cosine decay
#     #             warmup_tokens = w_step * args.ctx_len * args.global_step_bsz
#     #             progress = (real_tokens - warmup_tokens) / (abs(args.my_exit_tokens) - warmup_tokens)
#     #             progress = max(0, min(1, progress))
#     #             lr_final_factor = args.lr_final / args.lr_init                
#     #             lr_mult = (0.5 + lr_final_factor / 2) + (0.5 - lr_final_factor / 2) * math.cos(math.pi * progress)
#     #             lr = args.lr_init * lr_mult
#     #             if progress >= 1:
#     #                 if (trainer.is_global_zero) or ('deepspeed_stage_3' in args.strategy):
#     #                     save_ckpt(
#     #                         args, trainer,
#     #                         pl_module.state_dict(),
#     #                         f"{args.proj_dir}/rwkv-final.pth",
#     #                     )
#     #                     exit(0)
#     #         if trainer.global_step < w_step:
#     #             lr = lr * (0.01 + 0.99 * trainer.global_step / w_step)

#     #         wd_now = args.weight_decay

#     #         for param_group in trainer.optimizers[0].param_groups:
#     #             if param_group["weight_decay"] > 0:
#     #                 param_group["weight_decay"] = wd_now
#     #             param_group["lr"] = lr * param_group["my_lr_scale"]

#     #         self.lr = lr
#     #         self.wd = wd_now

#     #     if trainer.global_step == 0:
#     #         if trainer.is_global_zero:  # logging
#     #             self.log_file = open(args.proj_dir + "/train_log.txt", "a")
#     #             self.log_file.write(f"NEW RUN {args.my_timestamp}\n{vars(self.args)}\n")
#     #             try:
#     #                 print(f"\n{trainer.strategy.config}\n")
#     #                 self.log_file.write(f"{trainer.strategy.config}\n")
#     #             except:
#     #                 pass
#     #             self.log_file.flush()
#     #             if len(args.wandb) > 0:
#     #                 print("Login to wandb...")
#     #                 import wandb
#     #                 wandb.init(
#     #                     project=args.wandb,
#     #                     name=args.run_name + " " + args.my_timestamp,
#     #                     config=args,
#     #                     save_code=False,
#     #                 )
#     #                 self.wandb = wandb

#     # def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
#     #     args = self.args

#     #     token_per_local_step = args.ctx_len * args.global_step_bsz / args.accumulate_grad_batches
#     #     real_step = pl_module.get_real_global_step()
#     #     real_tokens = pl_module.get_real_tokens()

#         # if trainer.is_global_zero:  # logging
#         #     t_now = time.time_ns()
#         #     kt_s = 0
#         #     try:
#         #         t_cost = (t_now - self.time_ns) / 1e9
#         #         kt_s = token_per_local_step / t_cost / 1000
#         #         self.log("REAL it/s", 1.0 / t_cost, prog_bar=True, on_step=True)
#         #         self.log("Kt/s", kt_s, prog_bar=True, on_step=True)
#         #     except:
#         #         pass
#         #     self.time_ns = t_now
#         #     batch_loss = trainer.my_loss_all.float().mean().item()
#         #     self.log_period_loss_sum += batch_loss / (args.accumulate_grad_batches * args.log_every_n_steps)
#         #     self.epoch_loss_sum += batch_loss
#         #     self.epoch_loss_count += 1
#         #     self.epoch_loss = self.epoch_loss_sum / self.epoch_loss_count
#         #     self.log("lr", self.lr, prog_bar=True, on_step=True)
#         #     self.log("loss", self.epoch_loss, prog_bar=True, on_step=True)

#         #     # only write to wandb if we're at the last batch of a global step and last global step of log_every_n_steps
#         #     if (batch_idx + 1) % args.accumulate_grad_batches == 0:
#         #         if (trainer.global_step + 1) % args.log_every_n_steps == 0:
#         #             if len(args.wandb) > 0:
#         #                 lll = {"loss": self.log_period_loss_sum, "lr": self.lr, "wd": self.wd, "Gtokens": real_tokens / 1e9}
#         #                 if kt_s > 0:
#         #                     lll["kt/s"] = kt_s
#         #                 self.wandb.log(lll, step=int(real_step))
#         #             self.log_period_loss_sum = 0

#         # if (trainer.is_global_zero) or ('deepspeed_stage_3' in args.strategy): # save pth
#         #     if args.magic_prime > 0:
#         #         if int(real_step) == int(args.magic_prime // args.global_step_bsz) - 1:
#         #             save_ckpt(
#         #                 args, trainer,
#         #                 pl_module.state_dict(),
#         #                 f"{args.proj_dir}/rwkv-final.pth",
#         #             )
                
#     # def on_train_epoch_end(self, trainer, pl_module):
#     #     args = self.args
#     #     to_save_dict = {}
#     #     if (trainer.is_global_zero) or ('deepspeed_stage_3' in args.strategy):  # save pth
#     #         if (args.epoch_save > 0 and trainer.current_epoch % args.epoch_save == 0) or (trainer.current_epoch == args.epoch_count - 1):
#     #             if args.data_type == 'wds_img':
#     #                 raw_dict = pl_module.state_dict()
#     #                 for k in raw_dict:
#     #                     if k.startswith('encoder.') or k.startswith('decoder.'):
#     #                         to_save_dict[k] = raw_dict[k]
#     #             else:
#     #                 to_save_dict = pl_module.state_dict()
#     #             try:
#     #                 save_ckpt(
#     #                     args, trainer,
#     #                     to_save_dict,
#     #                     f"{args.proj_dir}/rwkv-{trainer.current_epoch}.pth",
#     #                 )
#     #             except Exception as e:
#     #                 print('Error\n\n', e, '\n\n')

#         # if trainer.is_global_zero:  # logging
#         #     self.log_file.write(f"{trainer.current_epoch} {self.epoch_loss:.6f} {math.exp(self.epoch_loss):.4f} {self.lr:.8f} {datetime.datetime.now()} {trainer.current_epoch - args.epoch_begin}\n")
#         #     self.log_file.flush()

#         #     self.epoch_loss_sum = 0
#         #     self.epoch_loss_count = 0

@rank_zero_only
def generate_init_weight(model, init_weight_name):
    mm = model.generate_init_weight()

    if model.args.train_stage == 1:
        if len(model.args.load_model) > 0:
            print(f"Combine weights from {model.args.load_model}...")
            load_dict = torch.load(model.args.load_model, map_location="cpu")
            for k in load_dict:
                try:
                    assert k in mm
                except:
                    print('missing', k)
                    exit(0)
                src = load_dict[k]
                try:
                    mm[k] = src.reshape(mm[k].shape)
                except:
                    tmp = mm[k].squeeze().clone()
                    print(k, src.shape, '-->', mm[k].shape)
                    ss = src.shape[0]
                    dd = tmp.shape[0]
                    for i in range(dd):
                        pos = i / dd * ss
                        if pos >= ss - 1:
                            tmp[i] = src[ss-1]
                        else:
                            p0 = int(math.floor(pos))
                            ii = pos - p0
                            tmp[i] = src[p0] * (1-ii) + src[p0+1] * (ii)
                    mm[k] = tmp.reshape(mm[k].shape)
                    sss = src.squeeze().float().cpu().numpy()
                    print(sss[:10], '...', sss[-10:])
                    mmm = mm[k].squeeze().float().cpu().numpy()
                    print(mmm[:10], '...', mmm[-10:])

    print(f"Save to {init_weight_name}...")
    torch.save(mm, init_weight_name)

    if model.args.train_stage == 1:
        print("Done. Now go for stage 2.")
        exit(0)
