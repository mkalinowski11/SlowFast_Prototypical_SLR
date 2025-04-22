from model.slowfast_model import SlowFastEmbedding
from dataset.proto_dataset import (
    LSA64Dataset,
    EpisodeSampler,
    EpisodeCollate,
    video_pad,
)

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


torch.manual_seed(123)
random.seed(123)

# Training Details
N_WAY = 5
K_SUPPORT = 1
Q_QUERY = 1
EPISODES_PER_EPOCH = 1
N_EPOCHS = 2
LR = 0.001
# Dataset
DATASET_PATH = ""
# Models
EMBED_DIM = 128
ALPHA = 8
BETA = 1 / 8
LOAD_CHECKPOINT = ""
# Save paths
CHECKPOINT_DIR = "checkpoints"
CHECKPOINT_BEST_NAME = "model_best.pt"
CHECKPOINT_LAST_NAME = "model_last_epoch.pt"

# For meta based model training
SLOW_FAST_DEFINITION_CONFIG_PATH = "SlowFastMeta/SLOWFAST_8X8_R50.yaml"

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    padding_fun = partial(video_pad, mode="zeros")
    dataset = LSA64Dataset(DATASET_PATH, load_to_memory=False)
    sampler = EpisodeSampler(dataset, N_WAY, K_SUPPORT, Q_QUERY, EPISODES_PER_EPOCH)
    collate_fn = EpisodeCollate(N_WAY, K_SUPPORT, Q_QUERY, padding_fun=padding_fun)
    dataloader = DataLoader(dataset, batch_sampler=sampler, collate_fn=collate_fn)
    # prev slow-fast based model
    # model = SlowFastEmbedding(embedding_dim=EMBED_DIM, alpha=ALPHA, beta=BETA)
    # Meta slow-fast model
    config = load_config(SLOW_FAST_DEFINITION_CONFIG_PATH)
    model = SlowFast(config)

    # Number of trainable parameters
    print(f"Number of trainable parameters of SlowFast model: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    callbacks = [
        SaveBestCallback(
            checkpoint_path=CHECKPOINT_DIR,
            checkpoint_name=CHECKPOINT_BEST_NAME,
            monitor="loss",
        ),
        SaveLastCallback(
            checkpoint_path=CHECKPOINT_DIR, checkpoint_name=CHECKPOINT_LAST_NAME
        ),
        SaveMetricsCallback(
            save_dir=CHECKPOINT_DIR, fig_name="metrics.png", save_metrics=True
        ),
    ]
    trainer = Trainer(
        model,
        loss_fn=prototypical_loss,
        optimizer=optimizer,
        device=device,
        train_loader=dataloader,
        callbacks=callbacks,
    )

    trainer.train(n_epochs=N_EPOCHS, verbose=True)
