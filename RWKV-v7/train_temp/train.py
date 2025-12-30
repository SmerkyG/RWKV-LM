########################################################################################################
# The RWKV Language Model - https://github.com/BlinkDL/RWKV-LM
########################################################################################################

import logging
logging.basicConfig(level=logging.INFO)

from typing import List, Union, Optional, Dict
from dataclasses import dataclass
import inspect
from pydoc import locate

from src.logger import print0 as print

import torch
from transformers import AutoTokenizer, PreTrainedTokenizer
from datasets import Dataset, IterableDataset, interleave_datasets, load_dataset

def c_div(a:int, b:int): return (a + b - 1) // b

# class ChunkedShuffledDataset:
#     def __init__(self,
#         dataset: Dataset,
#         chunk_len: int = 32,
#         rank: int = 0,
#         world_size: int = 1,
#     ):
#         self.dataset = dataset

#         # instead of sharding then chunking, chunk indices are global so that continuing with different world_size works
#         n_chunk = len(dataset) // chunk_len # skips last partial chunk, if any

#         # single consistent generator is used and we just skip world_size each time

#         # shards are per rank
#         n_shard = c_div(len(dataset), world_size)
#         n_chunk_per_shard = c_div(n_shard, chunk_len)

#         shard = dataset.shard(world_size, rank, contiguous=True)

#         # hmm sharding contiguously will cause us to always sample across the dataset length equally e.g. 8 gpus, the last will always get from last 1/8th
#         # so maybe skipping generator (or prime based) is better

#     def __iter__(self):
#         # iterate this shard's chunks in random order
#         for i in range(n_chunk_per_shard):
#             range(chunk_idx * chunk_len)
#         self.dataset[]
        

class BufferingTokenizingDataset:
    # for efficiency, reads chunked, where each chunk is a contiguous set of examples
    # for shuffle correctness, chunk order is shuffled across the entire dataset and a buffer
    # for shuffle correctness, also keeps a buffer of several chunks and applies an example shuffle buffer across those
    # for attention learning, crops and discards remainder of examples that extend beyond the context window
    def __init__(self,
        dataset: Dataset,
        tokenizer: PreTrainedTokenizer,
        seq_len: int = 2048,
        rank: int = 0,
        world_size: int = 1,
        buffer_size: int = 1024,
    ):
        #self.global_dataset = dataset
        self.tokenizer = tokenizer        
        self.rank = rank
        self.world_size = world_size
        self.buffer_size = buffer_size
        self.seq_len = seq_len

        # FIXME - ensure dataset can be sharded
        self.shard = dataset.shard(world_size, rank)

        self.epoch = 0
        self.generator_state = None

    def __iter__(self):
        # gen = torch.Generator()
        # if self.generator_state is not None:
        #     gen.set_state(self.generator_state)
        # else:
        #     gen.manual_seed(self.epoch + self.rank)
        # self.generator_state = None

        self.shard

        

@dataclass
class TruncatingTokenizingCollator:
    tokenizer: AutoTokenizer
    dataset: Dataset
    max_length: int

    def __call__(self, examples: List[Dict[str, Union[str, List[str]]]]) -> Dict[str, torch.Tensor]:
        texts = [example['text'] for example in examples]
        tokens = self.tokenizer(texts, truncation=True, max_length=self.max_length, padding="max_length")
        input_ids = tokens["input_ids"][:, :-1]
        attention_mask = tokens["attention_mask"][:, :-1]
        labels = tokens["input_ids"][:, 1:].clone()
        labels[attention_mask == 0] = -100
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }



# @dataclass
# class Config:
#     load_model:str = ""  # full path, with .pth
#     wandb:str = "" # wandb project name. if "" then don't use wandb
#     proj_dir:str = "out"
#     random_seed:int = -1

#     data_file:str = ""
#     data_type:str = ""
#     vocab_size:int = 0 # vocab_size = 0 means auto (for char-level LM and .txt data)

#     ctx_len:int = 1024
#     epoch_steps:int = 1000 # a mini "epoch" has [epoch_steps] steps
#     epoch_count:int = 500 # train for this many "epochs". will continue afterwards with lr = lr_final
#     epoch_begin:int = 0 # if you load a model trained for x "epochs", set epoch_begin = x
#     epoch_save:int = 5 # save the model every [epoch_save] "epochs"

#     micro_bsz:int = 12 # micro batch size (batch size per GPU)
#     n_layer:int = 6
#     n_embd:int = 512
#     dim_att:int = 0
#     dim_ffn:int = 0

#     lr_init:float = 6e-4 # 6e-4 for L12-D768, 4e-4 for L24-D1024, 3e-4 for L24-D2048
#     lr_final:float = 1e-5
#     warmup_steps:int = -1 # try 10 if you load a model
#     beta1:float = 0.9
#     beta2:float = 0.99
#     adam_eps:float = 1e-18
#     grad_cp:int = 0 # gradient checkpt: saves VRAM, but slower
#     weight_decay:float = 0 # try 0.1
#     grad_clip:float = 1.0 # reduce it to 0.7 / 0.5 / 0.3 / 0.2 for problematic samples

#     train_stage:int = 0 # my special pile mode
#     ds_bucket_mb:int = 200 # deepspeed bucket size in MB. 200 seems enough

#     head_size:int = 64 # can try larger values for larger models
#     load_partial:int = 0
#     magic_prime:int = 0
#     model_type:str = 'x070'
#     attention_type:str = 'default'
#     my_exit_tokens:int = 0

#     accelerator: Union[str, Accelerator] = "auto"
#     strategy: Union[str, Strategy] = "auto"
#     devices: Union[List[int], str, int] = "auto"
#     num_nodes: int = 1
#     precision: Optional[_PRECISION_INPUT] = None
#     logger: Optional[Union[Logger, Iterable[Logger], bool]] = None
#     callbacks: Optional[Union[List[Callback], Callback]] = None
#     fast_dev_run: Union[int, bool] = False
#     max_epochs: Optional[int] = None
#     min_epochs: Optional[int] = None
#     max_steps: int = -1
#     min_steps: Optional[int] = None
#     max_time: Optional[Union[str, timedelta, Dict[str, int]]] = None
#     limit_train_batches: Optional[Union[int, float]] = None
#     limit_val_batches: Optional[Union[int, float]] = None
#     limit_test_batches: Optional[Union[int, float]] = None
#     limit_predict_batches: Optional[Union[int, float]] = None
#     overfit_batches: Union[int, float] = 0.0
#     val_check_interval: Optional[Union[int, float]] = None
#     check_val_every_n_epoch: Optional[int] = 1
#     num_sanity_val_steps: Optional[int] = None
#     log_every_n_steps: Optional[int] = None
#     enable_checkpointing: Optional[bool] = None
#     enable_progress_bar: Optional[bool] = None
#     enable_model_summary: Optional[bool] = None
#     accumulate_grad_batches: int = 1
#     gradient_clip_val: Optional[Union[int, float]] = None
#     gradient_clip_algorithm: Optional[str] = None
#     deterministic: Optional[Union[bool, _LITERAL_WARN]] = None
#     benchmark: Optional[bool] = None
#     inference_mode: bool = True
#     use_distributed_sampler: bool = True
#     profiler: Optional[Union[Profiler, str]] = None
#     detect_anomaly: bool = False
#     barebones: bool = False
#     plugins: Optional[Union[PLUGIN_INPUT, List[PLUGIN_INPUT]]] = None
#     sync_batchnorm: bool = False
#     reload_dataloaders_every_n_epochs: int = 0
#     default_root_dir: Optional[_PATH] = None

if __name__ == "__main__":
    from argparse import ArgumentParser, SUPPRESS
    from lightning import Trainer
    from lightning_utilities.core.rank_zero import rank_zero_info, rank_zero_only
    import lightning as pl

    rank_zero_info("########## work in progress ##########")

    def argparse_bool(input:str):
        if input == 'True' or input =='true' or input == '1':
            return True
        elif input == 'False' or input =='false' or input == '0':
            return False
        raise ValueError(f'invalid literal for argparse_bool(): {input}')

    parser = ArgumentParser()

    parser.add_argument("--load_model", default="", type=str)  # full path, with .pth
    parser.add_argument("--wandb", default="", type=str)  # wandb project name. if "" then don't use wandb
    parser.add_argument("--proj_dir", default="out", type=str)
    parser.add_argument("--random_seed", default="-1", type=int)

    parser.add_argument("--data_file", default="", type=str)
    parser.add_argument("--data_type", default="utf-8", type=str)
    parser.add_argument("--validation_data_file", default="", type=str)
    parser.add_argument("--validation_data_type", default="utf-8", type=str)
    parser.add_argument("--vocab_size", default=0, type=int)  # vocab_size = 0 means auto (for char-level LM and .txt data)

    parser.add_argument("--ctx_len", default=1024, type=int)
    #parser.add_argument("--epoch_steps", default=1000, type=int)  # a mini "epoch" has [epoch_steps] steps
    parser.add_argument("--epoch_count", default=500, type=int)  # DOES NOTHING IN THIS TRAINER - use to be train for this many "epochs". will continue afterwards with lr = lr_final
    parser.add_argument("--epoch_begin", default=0, type=int)  # if you load a model trained for x "epochs", set epoch_begin = x
    parser.add_argument("--epoch_save", default=5, type=int)  # save the model every [epoch_save] "epochs"

    parser.add_argument("--micro_bsz", default=12, type=int)  # micro batch size (batch size per GPU)
    parser.add_argument("--n_layer", default=6, type=int)
    parser.add_argument("--n_embd", default=512, type=int)
    parser.add_argument("--dim_att", default=0, type=int)
    parser.add_argument("--dim_ffn", default=0, type=int)

    parser.add_argument("--lr_init", default=6e-4, type=float)  # 6e-4 for L12-D768, 4e-4 for L24-D1024, 3e-4 for L24-D2048
    parser.add_argument("--lr_final", default=1e-5, type=float)
    parser.add_argument("--warmup_steps", default=-1, type=int)  # try 10 if you load a model
    parser.add_argument("--beta1", default=0.9, type=float)
    parser.add_argument("--beta2", default=0.99, type=float)
    parser.add_argument("--adam_eps", default=1e-18, type=float)
    parser.add_argument("--grad_cp", default=0, type=int)  # gradient checkpt: saves VRAM, but slower
    parser.add_argument("--weight_decay", default=0, type=float) # try 0.1
    parser.add_argument("--grad_clip", default=1.0, type=float) # reduce it to 0.7 / 0.5 / 0.3 / 0.2 for problematic samples

    parser.add_argument("--train_stage", default=0, type=int)  # my special pile mode
    parser.add_argument("--ds_bucket_mb", default=200, type=int)  # deepspeed bucket size in MB. 200 seems enough

    parser.add_argument("--head_size", default=64, type=int) # can try larger values for larger models
    parser.add_argument("--load_partial", default=0, type=int)
    parser.add_argument("--magic_prime", default=0, type=int)
    parser.add_argument("--model_type", default='rwkv7', type=str)
    parser.add_argument("--attention_type", default='default', type=str)
    parser.add_argument("--my_exit_tokens", default=0, type=int)

    parser.add_argument("--max_position_embeddings", default=0, type=int)
    parser.add_argument("--rope_base", default=10_000.0, type=float)
    parser.add_argument("--sliding_window", default=0, type=int)
    parser.add_argument("--tread_start_layer", default=99999, type=int)
    parser.add_argument("--tread_end_layer", default=-1, type=int)
    parser.add_argument("--tread_routed_ratio", default=0.5, type=float)
    parser.add_argument("--use_tread_per_layer", type=argparse_bool, default=False)
    parser.add_argument("--use_tread_ffn", type=argparse_bool, default=False)
    parser.add_argument("--use_sprint", type=argparse_bool, default=False)
    parser.add_argument("--kv_cache_compression_ratio", type=float, default=16.0)

    parser.add_argument("--gc_interval_train", type=int, default=10)

    parser.add_argument("--tokenizer", default='', type=str)

    parser.add_argument("--accelerator", type=str, default=SUPPRESS)
    parser.add_argument("--strategy", type=str, default=SUPPRESS)
    parser.add_argument("--devices", type=str, default=SUPPRESS)
    parser.add_argument("--num_nodes", type=int, default=SUPPRESS)
    parser.add_argument("--precision", type=str, default=SUPPRESS)
    parser.add_argument("--logger", type=argparse_bool, default=False) # NOTE - we are setting this purposely here
    #parser.add_argument("--callbacks: Optional[Union[List[Callback], Callback]] = None,
    parser.add_argument("--fast_dev_run", type=argparse_bool, default=SUPPRESS) #: Union[int, bool] = False,
    parser.add_argument("--max_epochs", type=int, default=-1) # NOTE - we are setting this purposely here
    parser.add_argument("--min_epochs", type=int, default=SUPPRESS)
    parser.add_argument("--max_steps", type=int, default=SUPPRESS)
    parser.add_argument("--min_steps", type=int, default=SUPPRESS)
    parser.add_argument("--max_time", type=str, default=SUPPRESS) #: Optional[Union[str, timedelta, Dict[str, int]]] = None,
    parser.add_argument("--limit_train_batches", type=int, default=SUPPRESS) #: Optional[Union[int, float]] = None,
    parser.add_argument("--limit_val_batches", type=int, default=SUPPRESS) #: Optional[Union[int, float]] = None,
    parser.add_argument("--limit_test_batches", type=int, default=SUPPRESS) #: Optional[Union[int, float]] = None,
    parser.add_argument("--limit_predict_batches", type=int, default=SUPPRESS)#, default=None) #: Optional[Union[int, float]] = None,
    parser.add_argument("--overfit_batches", type=float, default=SUPPRESS)#, default=0.0) #: Union[int, float] = 0.0,
    parser.add_argument("--val_check_interval", type=int, default=SUPPRESS)#, default=None) #: Optional[Union[int, float]] = None,
    parser.add_argument("--check_val_every_n_epoch", type=int, default=None) # NOTE - we are setting this purposely here but Blink had it at int(1e20)
    parser.add_argument("--num_sanity_val_steps", type=int, default=0) # NOTE - we are setting this purposely here
    parser.add_argument("--log_every_n_steps", type=int, default=50) # NOTE - we are setting this purposely here so we can reference it later
    parser.add_argument("--enable_checkpointing", type=argparse_bool, default=False) # NOTE - we are setting this purposely here
    parser.add_argument("--enable_progress_bar", type=argparse_bool, default=SUPPRESS)
    parser.add_argument("--enable_model_summary", type=argparse_bool, default=SUPPRESS)
    parser.add_argument("--accumulate_grad_batches", type=int, default=1) # NOTE - we are setting this purposely here so we can reference it later
    parser.add_argument("--gradient_clip_val", type=float, default=SUPPRESS)#: Optional[Union[int, float]] = None,
    parser.add_argument("--gradient_clip_algorithm", type=str, default=SUPPRESS)
    parser.add_argument("--deterministic", type=argparse_bool, default=SUPPRESS)#: Optional[Union[bool, _LITERAL_WARN]] = None,
    parser.add_argument("--benchmark", type=argparse_bool, default=SUPPRESS)
    parser.add_argument("--inference_mode", type=argparse_bool, default=SUPPRESS)
    parser.add_argument("--use_distributed_sampler", type=argparse_bool, default=False) # NOTE - we are setting this purposely here because our dataset class deals with multi-rank
    parser.add_argument("--profiler", type=str, default=SUPPRESS)#: Optional[Union[Profiler, str]] = None,
    parser.add_argument("--detect_anomaly", type=argparse_bool, default=SUPPRESS)
    parser.add_argument("--barebones", type=argparse_bool, default=SUPPRESS)
    #parser.add_argument("--plugins: Optional[Union[PLUGIN_INPUT, List[PLUGIN_INPUT]]] = None,
    parser.add_argument("--sync_batchnorm", type=argparse_bool, default=SUPPRESS)
    parser.add_argument("--reload_dataloaders_every_n_epochs", type=int, default=SUPPRESS)
    parser.add_argument("--default_root_dir", type=str, default=SUPPRESS)#: Optional[_PATH] = None,

    args = parser.parse_args()

    ########################################################################################################

    import os, warnings, math, datetime, sys, time
    import numpy as np
    from torch.utils.data import DataLoader
    if "deepspeed" in args.strategy:
        import deepspeed
    from lightning import seed_everything

    if args.random_seed >= 0:
        print(f"########## WARNING: GLOBAL SEED {args.random_seed} THIS WILL AFFECT MULTIGPU SAMPLING ##########\n" * 3)
        seed_everything(args.random_seed)

    np.set_printoptions(precision=4, suppress=True, linewidth=200)
    warnings.filterwarnings("ignore", ".*Consider increasing the value of the `num_workers` argument*")
    warnings.filterwarnings("ignore", ".*The progress bar already tracks a metric with the*")
    # os.environ["WDS_SHOW_SEED"] = "1"

    args.my_timestamp = datetime.datetime.today().strftime("%Y-%m-%d-%H-%M-%S")
    args.replace_sampler_ddp = False
    args.gradient_clip_val = args.grad_clip # FIXME - this is not a great way to copy over to lightning's arg
    args.betas = (args.beta1, args.beta2)
    args.global_step_bsz = int(args.num_nodes) * int(args.devices) * args.micro_bsz * args.accumulate_grad_batches
    os.environ["RWKV_MODEL_TYPE"] = args.model_type
    os.environ["RWKV_ATTENTION_TYPE"] = args.attention_type
    os.environ["RWKV_CTXLEN"] = str(args.ctx_len)
    os.environ["RWKV_HEAD_SIZE"] = str(args.head_size)
    if args.dim_att <= 0:
        args.dim_att = args.n_embd
    if args.dim_ffn <= 0:
        args.dim_ffn = int((args.n_embd * 3.5) // 32 * 32) # default = 3.5x emb size
    if args.max_position_embeddings <= 0:
        args.max_position_embeddings = args.ctx_len

    args.run_name = f"{args.model_type} L{args.n_layer} D{args.n_embd} v{args.vocab_size} ctx{args.ctx_len}"
    if not os.path.exists(args.proj_dir):
        os.makedirs(args.proj_dir)

    args.epoch_count = args.magic_prime // 40320
    args.epoch_global_steps = 40320 // args.global_step_bsz
    assert args.epoch_global_steps * args.global_step_bsz == 40320

    if args.train_stage >= 2:  # find latest saved model
        list_p = []
        for p in os.listdir(args.proj_dir):
            if p.startswith("rwkv") and p.endswith(".pth"):
                p = ((p.split("-"))[1].split("."))[0]
                if p != "final":
                    if p == "init":
                        p = -1
                    else:
                        p = int(p)
                    list_p += [p]
        list_p.sort()
        max_p = list_p[-1]
        if len(list_p) > 1:
            args.my_pile_prev_p = list_p[-2]  # in case max_p is corrupted
        if max_p == -1:
            args.load_model = f"{args.proj_dir}/rwkv-init.pth"
        else:
            args.load_model = f"{args.proj_dir}/rwkv-{max_p}.pth"
            if args.warmup_steps < 0:
                args.warmup_steps = 10
        args.epoch_begin = max_p + 1

    samples_per_epoch = args.epoch_global_steps * args.global_step_bsz
    tokens_per_epoch = samples_per_epoch * args.ctx_len
    try:
        deepspeed_version = deepspeed.__version__
    except:
        deepspeed_version = None
        pass
    rank_zero_info(
        f"""
############################################################################
#
# RWKV-7 {args.precision.upper()} on {args.num_nodes}x{args.devices} {args.accelerator.upper()}, bsz {args.num_nodes}x{args.devices}x{args.micro_bsz}={args.global_step_bsz}, {args.strategy} {'with grad_cp' if args.grad_cp > 0 else ''}
#
# Data = {args.data_file} ({args.data_type}), ProjDir = {args.proj_dir}
#
# Epoch = {args.epoch_begin} to {args.epoch_begin + args.epoch_count - 1} (will continue afterwards), save every {args.epoch_save} epoch
#
# Each "epoch" = {args.epoch_global_steps} global steps, {samples_per_epoch} samples, {tokens_per_epoch} tokens
#
# Model = {args.n_layer} n_layer, {args.n_embd} n_embd, {args.ctx_len} ctx_len
#
# Adam = lr {args.lr_init} to {args.lr_final}, warmup {args.warmup_steps} steps, beta {args.betas}, eps {args.adam_eps}
#
# Found torch {torch.__version__}, recommend latest torch
# Found deepspeed {deepspeed_version}, recommend latest deepspeed
# Found lightning {pl.__version__}, recommend 2+
#
############################################################################
"""
    )
    rank_zero_info(str(vars(args)) + "\n")

    assert args.data_type in ["binidx"]

    if args.lr_final == 0 or args.lr_init == 0:
        rank_zero_info("\n\nNote: lr_final = 0 or lr_init = 0. Using linear LR schedule instead.\n\n")

    assert args.precision in ["fp32", "tf32", "fp16", "bf16"]
    os.environ["RWKV_FLOAT_MODE"] = args.precision
    if args.precision == "fp32":
        for i in range(10):
            rank_zero_info("\n\nNote: you are using fp32 (very slow). Try bf16 / tf32 for faster training.\n\n")
    if args.precision == "fp16":
        rank_zero_info("\n\nNote: you are using fp16 (might overflow). Try bf16 / tf32 for stable training.\n\n")

    os.environ["RWKV_JIT_ON"] = os.environ.get('RWKV_JIT_ON', "1")
    if "deepspeed_stage_3" in args.strategy:
        os.environ["RWKV_JIT_ON"] = "0" # somehow incompatible

    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.enabled = True
    if args.precision == "fp32":
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    else:
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True

    if "32" in args.precision:
        args.precision = 32
    elif args.precision == "fp16":
        args.precision = 16
    else:
        args.precision = "bf16"

    ########################################################################################################

    from src.trainer import generate_init_weight
    from src.dataset import MyDataset, MMapDataset

    if pl.__version__[0] >= "2":
        trainer_param_names = inspect.signature(Trainer).parameters.keys()
        trainer_args = {key:getattr(args, key) for key in trainer_param_names if key in args}
        trainer = Trainer(**trainer_args)
    else:
        trainer = Trainer.from_argparse_args(args)

    args.trainer = trainer

    if args.model_type == 'x070':
        from src.model import RWKV
        model_factory = RWKV
    else:
        model_classpath = f'src.models.{args.model_type}.Model_{args.model_type}'
        model_factory = locate(model_classpath)
        if model_factory is None:
            print(f"Unsupported model type: {model_classpath}")
            exit(0)
    with trainer.init_module(empty_init=True):
        model = model_factory(args)

    if len(args.load_model) == 0 or args.train_stage == 1:  # shall we build the initial weights?
        init_weight_name = f"{args.proj_dir}/rwkv-init.pth"
        generate_init_weight(model, init_weight_name)  # save initial weights
        args.load_model = init_weight_name

    rank_zero_info(f"########## Loading {args.load_model}... ##########")
    try:
        load_dict = torch.load(args.load_model, map_location="cpu")
        load_keys = list(load_dict.keys())
        for k in load_keys:
            if k.startswith('_forward_module.'):
                load_dict[k.replace('_forward_module.','')] = load_dict[k]
                del load_dict[k]
    except:
        rank_zero_info(f"Bad checkpoint {args.load_model}")
        if args.train_stage >= 2:  # try again using another checkpoint
            max_p = args.my_pile_prev_p
            if max_p == -1:
                args.load_model = f"{args.proj_dir}/rwkv-init.pth"
            else:
                args.load_model = f"{args.proj_dir}/rwkv-{max_p}.pth"
            args.epoch_begin = max_p + 1
            rank_zero_info(f"Trying {args.load_model}")
            load_dict = torch.load(args.load_model, map_location="cpu")

    if args.load_partial == 1:
        load_keys = load_dict.keys()
        for k in model.state_dict():
            if k not in load_keys:
                load_dict[k] = model.state_dict()[k]
    model.load_state_dict(load_dict)

    if "deepspeed" in args.strategy:
        trainer.strategy.config["zero_optimization"]["allgather_bucket_size"] = args.ds_bucket_mb * 1000 * 1000
        trainer.strategy.config["zero_optimization"]["reduce_bucket_size"] = args.ds_bucket_mb * 1000 * 1000

    if args.tokenizer != '':
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)

    train_data = MyDataset(args)
    # must set shuffle=False, persistent_workers=False (because worker is in another thread)
    train_data_loader = DataLoader(train_data, shuffle=False, pin_memory=True, batch_size=args.micro_bsz, num_workers=1, persistent_workers=False, drop_last=True)

    if args.validation_data_file != "":
        collate_fn = None
        if args.validation_data_type == 'utf-8':
            validation_data = MMapDataset(args.validation_data_file, args.ctx_len)
        elif args.validation_data_type == 'hf':
            validation_data = datasets.load_dataset(args.validation_data_file) #['train']
            collate_fn=TruncatingTokenizingCollator(tokenizer=tokenizer, dataset=validation_data, max_length=args.ctx_len)
        # FIXME - do we need to ensure this is setup properly for mutliple rank access?
        validation_data_loader = DataLoader(validation_data, shuffle=False, pin_memory=True, batch_size=args.micro_bsz, num_workers=1, persistent_workers=False, drop_last=True, collate_fn=collate_fn)

    print(f'### Preparing for training (loaded {args.load_model}). Please wait...')

    from src.lit import LightningModelWrapper
    lit_model = LightningModelWrapper(model, args, trainer)
    trainer.fit(lit_model, train_data_loader, validation_data_loader)
