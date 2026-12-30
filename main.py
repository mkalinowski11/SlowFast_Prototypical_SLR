import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"  # hard cap — DDP will only ever use these three
os.environ["NCCL_P2P_DISABLE"] = "1"
os.environ["NCCL_IB_DISABLE"] = "1"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import time
from datetime import timedelta
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from model.slowfast_model import SlowFastEmbedding
from dataset.proto_dataset import (
    LSA64Datasetv2,
    SignLanguageDatasetExtended,
    EpisodeSampler,
    EpisodeCollate,
    video_pad,
    ### sources for mixed training
    MixedSignLanguageDataset,
    MixedEpisodeSampler
)

### NEW: continual learning (only used when CL_ENABLED = True)
from dataset.cl_replay import make_replay_buffer_list, ReplayEpisodeSampler, make_episode_loader_factory
from trainer.cl_trainer import ContinualTrainer
from trainer.cl_methods import EmbeddingDistillation, EWC, MAS
# from trainer.cl_examples import RelationalDistillation

# Meta SlowFast model
from SlowFastMeta.slow_fast_model import SlowFast
from SlowFastMeta.yaml_parser import load_config

from loss.proto_loss import prototypical_loss
from trainer.trainer import Trainer
from trainer.callbacks import SaveBestCallback, SaveLastCallback, SaveMetricsCallback
import torch
from torch.utils.data import DataLoader
from functools import partial
import random

import json
import numpy as np


# torch.manual_seed(123)
# random.seed(123)
SEED = 456

# Training Details
N_WAY = 5
K_SUPPORT = 5
Q_QUERY = 3
EPISODES_PER_EPOCH = 100
N_EPOCHS = 100
LR = 1e-4
# Dataset
DATASET_PATH = "/home/mkal/DATA/GSL/preprocessed_train"
# DATASET_PATH = "/home/mkal/DATA/AUTSL/preprocessed_train"
# DATASET_PATH = "/home/mkal/SlowFastPrototypical/SlowFast_Prototypical_SLR-main_v3_latest/repo/train_preprocessed"
### for GSL / AUTSL
DATASET_CONFIG_PATH = "/home/mkal/DATA/GSL/data_split_seed_123_config.json"
# DATASET_CONFIG_PATH = "/home/mkal/DATA/AUTSL/data_split_seed_123_config.json"
### LSA64
# DATASET_PATH = "/home/mkal/DATA/LSA64/preprocessed_train"
# DATASET_CONFIG_PATH = "/home/mkal/DATA/LSA64/data_split_seed_123_config.json"
# DATASET_PATH = "/home/mkal/DATA/LSA64/preprocessed_train_pth"
# DATASET_CONFIG_PATH = "/home/mkal/DATA/LSA64/data_split_seed_123_config_pth.json"

### Mixed dataset configuration
AUTSL_DATASET_PATH = "/home/mkal/DATA/AUTSL/preprocessed_train"
AUTSL_DATASET_CONFIG_PATH = "/home/mkal/DATA/AUTSL/data_split_seed_123_config.json"
LSA64_DATASET_PATH = "/home/mkal/DATA/LSA64/preprocessed_train_pth"
LSA64_DATASET_CONFIG_PATH = "/home/mkal/DATA/LSA64/data_split_seed_123_config_pth.json"
GSL_DATASET_PATH = "/home/mkal/DATA/GSL/preprocessed_train"
GSL_DATASET_CONFIG_PATH = "/home/mkal/DATA/GSL/data_split_seed_123_config.json"

# Models
EMBED_DIM = 128
ALPHA = 8
BETA = 1 / 8
# LOAD_CHECKPOINT = "./checkpoints/gsl_slowfast_nway_3_ksupport_2_qquery_1/model_best.pt"
# LOAD_CHECKPOINT = "./checkpoints/autsl_slowfast_nway_5_ksupport_5_qquery_3_corrected_padding_dimension/model_best.pt"
# LOAD_CHECKPOINT = "/home/mkal/SlowFastPrototypical/SlowFast_Prototypical_SLR-main_v3_latest/repo/checkpoints/lsa64_slowfast_nway_5_ksupport_5_qquery_3_seed_123/model_best.pt"
# LOAD_CHECKPOINT = "/home/mkal/SlowFastPrototypical/SlowFast_Prototypical_SLR-main_v3_latest/repo/checkpoints/lsa64_slowfast_nway_5_ksupport_5_qquery_3_seed_123/model_best.pt" ### this was set previouslyu
LOAD_CHECKPOINT = None

# Save paths
# CHECKPOINT_DIR = "./checkpoints/gsl_slowfast_nway_5_ksupport_5_qquery_3"
# CHECKPOINT_DIR = "./checkpoints/autsl_slowfast_nway_5_ksupport_5_qquery_3_corrected_padding_dimension_v2"
# CHECKPOINT_DIR = "./checkpoints/cl_lsa64_to_autsl_replay_p0.2_buf16" - cl 
# DATASET_NAME = "autsl" ###
DATASET_NAME = "gsl" ###
CHECKPOINT_DIR = f"./checkpoints/new_experiments/{DATASET_NAME}_slow_fast_nway_{N_WAY}_ksupport_{K_SUPPORT}_qquery_{Q_QUERY}_seed_{SEED}_epochs_{N_EPOCHS}"
CHECKPOINT_BEST_NAME = "model_best.pt"
CHECKPOINT_LAST_NAME = "model_last_epoch.pt"

# For meta based model training
SLOW_FAST_DEFINITION_CONFIG_PATH = "SlowFastMeta/SLOWFAST_8X8_R50.yaml"


#########################################################
### CL Sources
#########################################################

### NEW: continual learning configuration ---------------------------------------------------------
# Requires the "mixed training sources" block in __main__ to be the active one
# (current task = AUTSL, old task = LSA64, LOAD_CHECKPOINT = the LSA64 model).
# CL_ENABLED = False  ->  everything CL_* is ignored and training is exactly as before.
CL_ENABLED = False
#   preset              CL_REPLAY_PROB   CL_REPLAY_PER_CLASS   DISTILL   EWC / MAS
#   C1 naive            0.0              -                     0         0
#   C2 bounded replay   0.2              16                    0         0
#   LwF-style           0.0              -                     > 0       0
#   DER-style           0.2              16                    > 0       0
#   EWC or MAS          0.0              -                     0         > 0
#   (C3 joint training = your existing setup: CL_ENABLED = False, replay_prob=0.5, LOAD_CHECKPOINT=None)
CL_REPLAY_PROB = 0.0
CL_REPLAY_PER_CLASS = 16                # clips kept per old class (>= K_SUPPORT + Q_QUERY); None = whole old task
CL_REPLAY_SOURCE_MODE = "per_episode"   # "per_class" = how MixedEpisodeSampler samples
CL_REPLAY_SEED = 123
CL_DISTILL_WEIGHT = 0.0
CL_EWC_LAMBDA = 0.01
CL_MAS_LAMBDA = 0.0
CL_IMPORTANCE_EPISODES = 200
CL_IMPORTANCE_CACHE_DIR = "./checkpoints/importance"
CL_FREEZE_BN = False
CL_RESET_OPTIMIZER = True               # fresh Adam + epoch 0 when the previous-task checkpoint is loaded
CL_STATE_IN = None                      # only for 3+ task sequences: cl_state.pt of the previous stage
######################################################################################################


def load_data_config(config_path):
    with open(config_path, "r") as file:
        config = json.load(file)
    return config

if __name__ == "__main__":
    dist.init_process_group("nccl", timeout=timedelta(minutes=10))
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    is_main_process = local_rank == 0

    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()
    padding_fun = partial(video_pad, mode="zeros")

    local_seed = (SEED * 100 + local_rank)
    torch.manual_seed(local_seed)
    random.seed(local_seed)
    np.random.seed(local_seed)

    torch.cuda.manual_seed_all(local_seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)

    print(f"[rank {local_rank}] {time.strftime('%X')} starting dataset load")

    # config = load_data_config(DATASET_CONFIG_PATH)
    # dataset = SignLanguageDatasetExtended(DATASET_PATH, config["train_samples"])

    # sampler = EpisodeSampler(dataset, N_WAY, K_SUPPORT, Q_QUERY, EPISODES_PER_EPOCH)

    ### mixed training sources
    autsl_data_config = load_data_config(AUTSL_DATASET_CONFIG_PATH)
    lsa64_data_config = load_data_config(LSA64_DATASET_CONFIG_PATH)
    gsl_data_config = load_data_config(GSL_DATASET_CONFIG_PATH)

    autsl_dataset = SignLanguageDatasetExtended(AUTSL_DATASET_PATH, autsl_data_config["train_samples"])
    lsa64_dataset = SignLanguageDatasetExtended(LSA64_DATASET_PATH, lsa64_data_config["train_samples"])
    gsl_dataset = SignLanguageDatasetExtended(GSL_DATASET_PATH, gsl_data_config["train_samples"])

    # dataset = MixedSignLanguageDataset(autsl_dataset, lsa64_dataset) ###
    dataset = MixedSignLanguageDataset(gsl_dataset, lsa64_dataset) ###
    # dataset = MixedSignLanguageDataset(lsa64_dataset, autsl_dataset)
    sampler = MixedEpisodeSampler(
        dataset,
        N=N_WAY,
        K=K_SUPPORT, 
        Q=Q_QUERY,
        episodes_per_epoch=EPISODES_PER_EPOCH,
        replay_prob=0.0 ### for naive training, 0.1 - 0.2 for sample training from the second dataset, 0.5 mixed training
    )
    ### mixed training sources

    ### NEW: continual-learning data — overrides `dataset` / `sampler` from the block above (which stays as is)
    
    if CL_ENABLED:
        if CL_REPLAY_PROB > 0:
            if CL_REPLAY_PER_CLASS is None:
                replay_dataset = lsa64_dataset
            else:
                replay_files = make_replay_buffer_list(
                    lsa64_data_config["train_samples"], CL_REPLAY_PER_CLASS,
                    min_samples=K_SUPPORT + Q_QUERY, seed=CL_REPLAY_SEED,
                )
                replay_dataset = SignLanguageDatasetExtended(LSA64_DATASET_PATH, replay_files)
            dataset = MixedSignLanguageDataset(autsl_dataset, replay_dataset)
            sampler = ReplayEpisodeSampler(
                dataset, N=N_WAY, K=K_SUPPORT, Q=Q_QUERY, episodes_per_epoch=EPISODES_PER_EPOCH,
                replay_prob=CL_REPLAY_PROB, source_mode=CL_REPLAY_SOURCE_MODE,
            )
        else:  # naive / LwF / EWC / MAS: current task only
            dataset = autsl_dataset
            sampler = EpisodeSampler(dataset, N_WAY, K_SUPPORT, Q_QUERY, EPISODES_PER_EPOCH)


    print(f"[rank {local_rank}] {time.strftime('%X')} dataset load done, {len(dataset)} samples")
    dist.barrier()
    if is_main_process:
        print(f"[rank {local_rank}] {time.strftime('%X')} all ranks synced past dataset load")

    collate_fn = EpisodeCollate(N_WAY, K_SUPPORT, Q_QUERY, padding_fun=padding_fun)
    dataloader = DataLoader(
        dataset,
        batch_sampler=sampler,
        collate_fn=collate_fn,
        num_workers=6,
        persistent_workers=True,
        pin_memory=True,
        prefetch_factor=2,
    )

    config = load_config(SLOW_FAST_DEFINITION_CONFIG_PATH)
    model = SlowFast(config)

    print(f"[rank {local_rank}] {time.strftime('%X')} moving model to device")
    model = model.to(device)
    print(f"[rank {local_rank}] {time.strftime('%X')} wrapping in DDP")
    model = DDP(model, device_ids=[local_rank])
    print(f"[rank {local_rank}] {time.strftime('%X')} DDP wrap done")

    if is_main_process:
        print(f"Number of trainable parameters of model: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    callbacks = []
    if is_main_process:
        callbacks = [
            SaveBestCallback(checkpoint_path=CHECKPOINT_DIR, checkpoint_name=CHECKPOINT_BEST_NAME, monitor="loss"),
            SaveLastCallback(checkpoint_path=CHECKPOINT_DIR, checkpoint_name=CHECKPOINT_LAST_NAME),
            SaveMetricsCallback(save_dir=CHECKPOINT_DIR, fig_name="metrics.png", save_metrics=True),
        ]

    ### NEW: continual-learning trainer — replaces the `trainer` above only when CL_ENABLED
    if CL_ENABLED:
        cl_methods = []
        if CL_DISTILL_WEIGHT > 0:
            cl_methods.append(EmbeddingDistillation(CL_DISTILL_WEIGHT))
        if CL_EWC_LAMBDA > 0 or CL_MAS_LAMBDA > 0:
            old_task_loader = make_episode_loader_factory(   # episodes from the FULL old task
                lsa64_dataset, collate_fn, N_WAY, K_SUPPORT, Q_QUERY, CL_IMPORTANCE_EPISODES
            )
            importance_kwargs = dict(
                make_loader=old_task_loader, n_episodes=CL_IMPORTANCE_EPISODES,
                cache_dir=CL_IMPORTANCE_CACHE_DIR, cache_key=f"{LOAD_CHECKPOINT}|{LSA64_DATASET_PATH}",
            )
            if CL_EWC_LAMBDA > 0:
                cl_methods.append(EWC(CL_EWC_LAMBDA, **importance_kwargs))
            if CL_MAS_LAMBDA > 0:
                cl_methods.append(MAS(CL_MAS_LAMBDA, **importance_kwargs))
        # cl_methods.append(RelationalDistillation(1.0))    # <- how a further method is added
        trainer = ContinualTrainer(
            model,
            loss_fn=prototypical_loss,
            optimizer=optimizer,
            device=device,
            train_loader=dataloader,
            callbacks=callbacks,
            methods=cl_methods,
            freeze_bn=CL_FREEZE_BN,
            reset_optimizer_on_load=CL_RESET_OPTIMIZER,
            cl_state_in=CL_STATE_IN,
            cl_state_out=os.path.join(CHECKPOINT_DIR, "cl_state.pt"),
        )

    else:
        trainer = Trainer(
            model,
            loss_fn=prototypical_loss,
            optimizer=optimizer,
            device=device,
            train_loader=dataloader,
            callbacks=callbacks,
        )
    if LOAD_CHECKPOINT:
        trainer.load_checkpoint(LOAD_CHECKPOINT, validation=False)
    # print(f"Loading:: {LOAD_CHECKPOINT}")
    trainer.train(n_epochs=N_EPOCHS, verbose=True)
