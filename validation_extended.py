import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

import json
import random
from collections import OrderedDict

import numpy as np
import torch
import torch.nn.functional as F
import tqdm
from torch.utils.data import DataLoader, Dataset
from torchvision.io import read_video

from SlowFastMeta.slow_fast_model import SlowFast
from SlowFastMeta.yaml_parser import load_config


# CHECKPOINT_PATH = "/home/mkal/SlowFastPrototypical/SlowFast_Prototypical_SLR-main_v3_latest/repo/checkpoints/cl_lsa64_to_autsl_replay_p0.2_buf16/model_best.pt"
CHECKPOINT_PATH = "./checkpoints/new_experiments/gsl_slow_fast_nway_5_ksupport_5_qquery_3_seed_123_epochs_100/model_best.pt"

### LSA64
# DATASET_DIR = "/home/mkal/DATA/LSA64/preprocessed_train_pth"
# SPLIT_CONFIG_PATH = "/home/mkal/DATA/LSA64/data_split_seed_123_config_pth.json"


### AUTSL settings
# DATASET_DIR = "/home/mkal/DATA/AUTSL/preprocessed_train"
# SPLIT_CONFIG_PATH = "/home/mkal/DATA/AUTSL/data_split_seed_123_config.json"


### GSL settings
DATASET_DIR = "/home/mkal/DATA/GSL/preprocessed_train"
SPLIT_CONFIG_PATH = "/home/mkal/DATA/GSL/data_split_seed_123_config.json"

RUN_NAME = "embeddings"
USE_SAVED_EMBEDDINGS = False

RUN_ACCURACY = True
RUN_ACCURACY_WITH_SPLITS = True
RUN_EPISODIC = True

# accuracy with splits
N_SPLITS = 5
SPLIT_SEED = 123

# episodic
N_WAY = 5
K_SHOTS = [1, 5, 10]
Q_QUERY = 15
N_EPISODES = 1000
EPISODE_SEED = 123       # episode i uses random.Random(EPISODE_SEED + i) -> same episodes for every checkpoint

# model / data
SLOW_FAST_DEFINITION_CONFIG_PATH = "SlowFastMeta/SLOWFAST_8X8_R50.yaml"
MAX_FRAMES = 224
OUTPUT_DIR = "embeddings"


# =====================================================================================
# Step 1: samples + embeddings
# =====================================================================================
def load_samples():
    """Held-out samples from the split config. File name = <signer>_<class>_<...>.(pth|mp4)"""
    with open(SPLIT_CONFIG_PATH, "r") as f:
        split = json.load(f)

    files = sorted(split["test_samples"])
    missing = [f for f in files if not os.path.isfile(os.path.join(DATASET_DIR, f))]
    if missing:
        raise FileNotFoundError(f"{len(missing)} test samples not found in {DATASET_DIR}, e.g. {missing[:3]}")

    classes = np.array([os.path.splitext(f)[0].split("_")[1] for f in files])

    if set(classes.tolist()) != set(split["test_classes"]):      # same rule the split script used
        raise RuntimeError("Classes parsed from the file names differ from test_classes in the split config.")
    return files, classes


class ClipDataset(Dataset):
    """Supports both .pth (preprocessed tensor, (C,T,H,W)) and .mp4, decided per file."""

    def __init__(self, files):
        self.paths = [os.path.join(DATASET_DIR, f) for f in files]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        p = self.paths[i]
        if p.endswith(".pth"):
            x = torch.load(p, weights_only=True, map_location="cpu")
            T = x.shape[1]
            if T > MAX_FRAMES:                                       # uniform temporal subsampling
                x = x[:, torch.linspace(0, T - 1, MAX_FRAMES).long()]
            return x
        if p.endswith(".mp4"):
            v, _, _ = read_video(p, pts_unit="sec", output_format="TCHW")
            T = v.shape[0]
            v = v[torch.linspace(0, T - 1, min(MAX_FRAMES, T)).long()]
            x = v.to(torch.float32).permute(1, 0, 2, 3)              # (C, T, H, W)
            return F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False) / 255.0
        raise ValueError(f"Cannot resolve data extension of file :: {p}")


@torch.inference_mode()
def compute_embeddings(files):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SlowFast(load_config(SLOW_FAST_DEFINITION_CONFIG_PATH))
    checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
    model.load_state_dict(OrderedDict((k.replace("module.", ""), v)
                                      for k, v in checkpoint["model_state_dict"].items()))
    print("Successfully loaded model's weights", CHECKPOINT_PATH, "| after epoch ::", checkpoint["epoch"])
    model = model.to(device).eval()

    loader = DataLoader(ClipDataset(files), batch_size=1, shuffle=False, num_workers=4)  # bs=1 -> no padding
    out = [model(x.to(device)).float().cpu().reshape(1, -1).numpy() for x in tqdm.tqdm(loader)]
    return np.concatenate(out, axis=0)


def get_embeddings(files):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, f"{RUN_NAME}.npz")
    names = np.array(files)
    if USE_SAVED_EMBEDDINGS and os.path.exists(path):
        data = np.load(path)
        if len(data["names"]) == len(names) and (data["names"] == names).all():
            print("Embeddings loaded from", path)
            return data["embeddings"]
        print("Saved embeddings do not match the current sample list -> recomputing")
    embeddings = compute_embeddings(files)
    np.savez(path, embeddings=embeddings, names=names)
    print("Embeddings saved to", path)
    return embeddings


# =====================================================================================
# Step 2a: accuracy metrics
# =====================================================================================
def compute_metrics(prototypes, test_samples):
    """
    prototypes   : {class_name: prototype vector}
    test_samples : list of (class_name, embedding) that get classified against the prototypes
    """
    class_labels = list(prototypes.keys())
    num_classes = len(class_labels)

    # Inter-class distances
    prototype_list = list(prototypes.values())
    inter_class_distances = []
    for i in range(num_classes):
        for j in range(i + 1, num_classes):
            inter_class_distances.append(np.linalg.norm(prototype_list[i] - prototype_list[j]))
    mean_inter_class_distance = np.mean(inter_class_distances)

    n_incorrect = 0
    misclassified = []                                   # (true class, predicted class)
    prototype_centroid_distance_ratios = []
    intra_class_distances_raw = {cls: [] for cls in class_labels}
    prc_scores = []

    for class_name, embedding in test_samples:
        # Distance to its own prototype
        dist_to_own = np.linalg.norm(embedding - prototypes[class_name])
        intra_class_distances_raw[class_name].append(dist_to_own)

        # Find closest prototype and collect distances to others
        min_dist = np.inf
        closest_class = None
        other_distances = []
        all_proto_dists = []
        for proto_class, proto_embed in prototypes.items():
            d = np.linalg.norm(embedding - proto_embed)
            all_proto_dists.append((proto_class, d))
            if d < min_dist:
                min_dist = d
                closest_class = proto_class
            if proto_class != class_name:
                other_distances.append(d)

        # Accuracy check
        if closest_class != class_name:
            n_incorrect += 1
            misclassified.append((class_name, closest_class))

        # Sample-centroid ratio
        if other_distances:
            prototype_centroid_distance_ratios.append(dist_to_own / min(other_distances))

        # PRC (rank of the true class among all prototypes)
        all_proto_dists.sort(key=lambda x: x[1])
        ranked_classes = [item[0] for item in all_proto_dists]
        rank = ranked_classes.index(class_name) + 1
        prc_scores.append(1.0 - (rank - 1) / (num_classes - 1))

    mean_intra_class_centroid_distance = np.mean(
        [np.mean(dists) for dists in intra_class_distances_raw.values() if dists])

    n_total = len(test_samples)
    return dict(
        n_total=n_total,
        n_incorrect=n_incorrect,
        accuracy=(n_total - n_incorrect) / n_total,
        sample_centroid_ratio=float(np.mean(prototype_centroid_distance_ratios)),
        intra_inter_ratio=float(mean_intra_class_centroid_distance / mean_inter_class_distance),
        prc=float(np.mean(prc_scores)),
        misclassified=misclassified,
    )


def print_metrics(m):
    print(f"Incorrect samples classification: {m['n_incorrect']} / {m['n_total']}")
    print(f"Accuracy: {m['accuracy']:.4f}")
    print(f"Mean Sample-Centroid Ratio: {m['sample_centroid_ratio']:.4f}")
    print(f"Intra / Inter-class Ratio: {m['intra_inter_ratio']:.4f}")
    print(f"PRC Score: {m['prc']:.4f}")


def group_by_class(embeddings, classes):
    classes_samples = {}
    for class_name, embedding in zip(classes, embeddings):
        if class_name not in classes_samples:
            classes_samples[class_name] = []
        classes_samples[class_name].append(embedding)
    return classes_samples


# ---------------------------------------------------------------- without splits
def evaluate_accuracy(embeddings, classes):
    """Prototypes from ALL embeddings; every embedding is then classified against them."""
    classes_samples = group_by_class(embeddings, classes)
    prototypes = {cls: np.mean(entry, axis=0) for cls, entry in classes_samples.items()}
    test_samples = list(zip(classes, embeddings))

    print("\n===================== Accuracy (prototypes from all samples) =====================")
    metrics = compute_metrics(prototypes, test_samples)
    print_metrics(metrics)
    return metrics


# ---------------------------------------------------------------- with splits
def split_data(data_samples, n_splits, rng):
    rng.shuffle(data_samples)
    n = len(data_samples)
    return [
        np.array(data_samples[idx * n // n_splits:(idx + 1) * n // n_splits])
        for idx in range(n_splits)
    ]


def evaluate_accuracy_with_splits(embeddings, classes, n_splits, seed):
    """Per class: shuffle, cut into n_splits chunks. Split i = prototypes from all chunks except i,
    classify the samples of chunk i."""
    rng = random.Random(seed)
    classes_samples = group_by_class(embeddings, classes)
    classes_samples = {k: split_data(v, n_splits, rng) for k, v in classes_samples.items()}

    all_metrics = []
    for split_idx in range(n_splits):
        prototypes = {
            cls: np.mean(
                np.concatenate([entry for idx, entry in enumerate(embs) if idx != split_idx], axis=0),
                axis=0
            )
            for cls, embs in classes_samples.items()
        }
        test_samples = [(cls, emb) for cls, split_list in classes_samples.items()
                        for emb in split_list[split_idx]]

        metrics = compute_metrics(prototypes, test_samples)
        all_metrics.append(metrics)
        print(f"\n===================== Split [{split_idx}] =====================")
        print_metrics(metrics)

    print(f"\n===================== Mean over {n_splits} splits =====================")
    for key in ["accuracy", "sample_centroid_ratio", "intra_inter_ratio", "prc"]:
        v = np.array([m[key] for m in all_metrics])
        print(f"{key:<22s} {v.mean():.4f} ± {v.std(ddof=1):.4f} (std)")
    return all_metrics


# =====================================================================================
# Step 2b: episodic evaluation
# =====================================================================================
def sample_episode(class_to_indices, n_way, k_shot, q_query, rng):
    """Same procedure as your EpisodeSampler, on embedding indices: pick N classes, K+Q random samples
    per class, first K = support, rest = query. Both lists are ordered by (sorted) class."""
    selected_classes = sorted(rng.sample(sorted(class_to_indices), n_way))
    support_indices, query_indices = [], []
    for c in selected_classes:
        picks = rng.sample(class_to_indices[c], k_shot + q_query)
        support_indices += picks[:k_shot]
        query_indices += picks[k_shot:]
    return support_indices, query_indices


def evaluate_episodic(embeddings, classes):
    class_to_indices = {}
    for i, c in enumerate(classes):
        class_to_indices.setdefault(c, []).append(i)

    # a class must be able to supply K_max + Q distinct samples (support and query never overlap)
    k_max = max(K_SHOTS)
    eligible = {c: idx for c, idx in class_to_indices.items() if len(idx) >= k_max + Q_QUERY}
    print(f"\n{len(eligible)} / {len(class_to_indices)} classes have >= {k_max + Q_QUERY} samples (K_max + Q)")
    if len(eligible) < N_WAY:
        raise RuntimeError(f"Only {len(eligible)} eligible classes, need N_WAY={N_WAY}. "
                           f"Lower N_WAY / K_SHOTS / Q_QUERY.")

    truth = np.repeat(np.arange(N_WAY), Q_QUERY)                     # query labels, class order = sorted
    print("\n===================== Episodic =====================")
    for k in K_SHOTS:
        accs = np.empty(N_EPISODES)
        for e in range(N_EPISODES):
            rng = random.Random(EPISODE_SEED + e)
            support, query = sample_episode(eligible, N_WAY, k, Q_QUERY, rng)

            prototypes = embeddings[support].reshape(N_WAY, k, -1).mean(axis=1)            # (N_WAY, D)
            dists = np.linalg.norm(embeddings[query][:, None, :] - prototypes[None, :, :], axis=2)
            accs[e] = (dists.argmin(axis=1) == truth).mean()

        ci = 1.96 * accs.std(ddof=1) / np.sqrt(N_EPISODES)
        print(f"{N_WAY}-way {k:>2d}-shot {Q_QUERY}-query | {N_EPISODES} episodes | "
              f"accuracy {accs.mean():.4f} ± {ci:.4f} (95% CI) | chance {1 / N_WAY:.3f}")
        np.save(os.path.join(OUTPUT_DIR, f"{RUN_NAME}_episodic_N{N_WAY}_K{k}.npy"), accs)


# =====================================================================================
if __name__ == "__main__":
    files, classes = load_samples()
    print(f"{len(files)} held-out samples, {len(set(classes.tolist()))} classes")
    embeddings = get_embeddings(files)
    print("Embeddings shape:", embeddings.shape)

    if RUN_ACCURACY:
        evaluate_accuracy(embeddings, classes)
    if RUN_ACCURACY_WITH_SPLITS:
        evaluate_accuracy_with_splits(embeddings, classes, N_SPLITS, SPLIT_SEED)
    if RUN_EPISODIC:
        evaluate_episodic(embeddings, classes)
