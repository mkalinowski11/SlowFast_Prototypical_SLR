from model.slowfast_model import SlowFastEmbedding
from dataset.proto_dataset import (
    LSA64Dataset,
    EpisodeSampler,
    EpisodeCollate,
    video_pad,
)

# Meta slow-fast
from SlowFastMeta.slow_fast_model import SlowFast
from SlowFastMeta.yaml_parser import load_config

#
from loss.proto_loss import prototypical_loss
from trainer.trainer import Trainer
import torch
from torch.utils.data import DataLoader
from functools import partial
import random
import argparse
import os

torch.manual_seed(123)
random.seed(123)

EMBED_DIM = 128
ALPHA = 8
BETA = 1 / 8

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="SlowFast Isolated SLR network validationr"
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--dataset_path",
        type=str,
        required=True,
        help="Path to the dataset directory that contains .mp4 files",
    )
    parser.add_argument(
        "--model_checkpoint",
        type=str,
        required=True,
        help="Path to the checkpoint directory",
    )
    parser.add_argument(
        "--n_way",
        type=int,
        default=5,
        help="N Way (Number of classes  to perform each validation episode on)",
    )
    parser.add_argument(
        "--k_support",
        type=int,
        default=5,
        help="N Support (Number of support samples per class)",
    )
    parser.add_argument(
        "--q_query",
        type=int,
        default=5,
        help="N Query (Number of query samples per class)",
    )
    parser.add_argument(
        "--n_episodes",
        type=int,
        default=1000,
        help="Number of episodes",
    )
    args = parser.parse_args()

    padding_fun = partial(video_pad, mode="zeros")
    dataset = LSA64Dataset(args.dataset_path, load_to_memory=False)
    sampler = EpisodeSampler(
        dataset, args.n_way, args.k_support, args.q_query, args.n_episodes
    )
    collate_fn = EpisodeCollate(
        args.n_way, args.k_support, args.q_query, padding_fun=padding_fun
    )
    dataloader = DataLoader(dataset, batch_sampler=sampler, collate_fn=collate_fn)

    # model = SlowFastEmbedding(embedding_dim=EMBED_DIM, alpha=ALPHA, beta=BETA)
    SLOW_FAST_DEFINITION_CONFIG_PATH = os.path.join(
        "SlowFastMeta", "SLOWFAST_8X8_R50.yaml"
    )
    config = load_config(SLOW_FAST_DEFINITION_CONFIG_PATH)
    model = SlowFast(config)

    trainer = Trainer(
        model,
        loss_fn=prototypical_loss,
        optimizer=None,
        device=device,
        train_loader=None,
        val_loader=dataloader,
    )
    trainer.load_checkpoint(args.model_checkpoint, validation=True)
    loss, acc = trainer.validate(verbose=True)
    print(
        f"Model checkpoint :: [{args.model_checkpoint}] validation results: loss :: {loss}, acc :: {acc}"
    )
    # Example validation command: python validate.py --dataset_path=test --model_checkpoint=checkpoints\\model_best.pt --n_way=5 --k_support=5 --q_query=5 --n_episodes=20
