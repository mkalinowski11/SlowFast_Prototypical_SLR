import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
import sys

from model.i3d import InceptionI3d
from model.s3d import S3D
from model.r2plus1d import R2Plus1DClassifier
from model.resnet_3plus2plus1 import Resnet3plus2plus1
from SlowFastMeta.slow_fast_model import SlowFast
from SlowFastMeta.yaml_parser import load_config 

from torch.utils.data import Dataset, DataLoader
from torchvision.io import read_video
import tqdm

MAX_FRAMES = 224

class LSA64Dataset(Dataset):
    def __init__(self, dataset_dir, load_to_memory=True):
        self.dataset_dir = dataset_dir
        # List to store (sample_path, label, sample_name) tuples
        self.samples = []
        self.label_to_indices = {}
        self.load_to_memory = load_to_memory

        for file_name in os.listdir(self.dataset_dir):
            if file_name.endswith(".mp4"):
                label = int(
                    file_name[:3]
                )  # 3 first digits represent class integer (starting with 0)
                sample = os.path.join(self.dataset_dir, file_name)
                if self.load_to_memory:
                    sample = self.__load_video(sample, expected_shape=(224, 224))
                self.samples.append((sample, label, file_name.replace(".mp4", "").strip()))
                sample_index = len(self.samples) - 1
                if label not in self.label_to_indices:
                    self.label_to_indices[label] = []
                self.label_to_indices[label].append(sample_index)
        if self.load_to_memory:
            print(f"Dataset loaded, n samples :: {len(self.samples)}")

    def __len__(self):
        return len(self.samples)

    def __load_video(self, video_path, expected_shape=(224, 224)):
        sample, _, _ = read_video(video_path, pts_unit="sec", output_format="TCHW")
        sample = sample.to(torch.float32)
        sample = sample.permute(1, 0, 2, 3)
        sample = F.interpolate(
            sample, size=expected_shape, mode="bilinear", align_corners=False
        )
        sample = sample / 255.0
        return sample

    def __getitem__(self, index):
        sample, label, sample_name = self.samples[index]
        if not self.load_to_memory:
            sample = self.__load_video(sample, expected_shape=(224, 224))
        return sample, label, sample_name
    

if __name__ == "__main__":
    dataset_dir = "../data/test"
    batch_size = 1 # batch size set to 1 not to adding padding

    # Selected model
    SLOW_FAST_DEFINITION_CONFIG_PATH = "SlowFastMeta/SLOWFAST_8X8_R50.yaml"
    checkpoint_path = "./checkpoints/model_best.pt"

    dataset = LSA64Dataset(dataset_dir=dataset_dir, load_to_memory=False)
    dataloader = DataLoader(dataset, batch_size=batch_size)
    
    config = load_config(SLOW_FAST_DEFINITION_CONFIG_PATH)
    model = SlowFast(config)

    checkpoint = torch.load(checkpoint_path, map_location=torch.device("cpu"), weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    embeddings = []
    embed_names = []

    for sample, _, sample_name in tqdm.tqdm(dataloader):
        with torch.no_grad():
            embeds = model(sample)
        embeddings.append(embeds)
        embed_names.append(sample_name)

    embeddings = [embed if len(embed.shape) == 2 else embed.unsqueeze(0) for embed in embeddings]
    embed_names = [x for labels in embed_names for x in labels]

    embeddings = torch.cat(embeddings)
    embeddings = embeddings.cpu().numpy()
    embed_names = np.array(embed_names, dtype=str).reshape(-1, 1)

    os.makedirs("embeddings", exist_ok=True)
    save_path = "./embeddings/embeddings_data_model_<model-name>.npz"
    np.savez(save_path, embeddings=embeddings, sample_names=embed_names)

    ##########################################
    # Load Embeddings & Calculate Accuracy
    ##########################################
    data = np.load(save_path)

    names = data['sample_names']
    embeddings = data['embeddings']
    classes = np.array([name.item().split("_")[0] for name in names])

    classes_samples = {}
    for class_name, embedding in zip(classes, embeddings):
        if class_name not in classes_samples:
            classes_samples[class_name] = []
        classes_samples[class_name].append(embedding)
    classes_samples = {k: np.array(v) for k, v in classes_samples.items()}

    prototypes = {cls : np.mean(entry, axis=0) for cls, entry in classes_samples.items()}

    n_range = len(classes)
    n_incorrect = 0

    partial_res = []
    
    for class_name, embedding in zip(classes[:n_range], embeddings[:n_range]):
        closest_class = None
        min_dist = np.inf
        for prototype_class, prototype_embedding in prototypes.items():
            dist = np.linalg.norm(embedding - prototype_embedding)
            if dist < min_dist:
                min_dist = dist
                closest_class = prototype_class
        #print(f"Embedding class: {class_name}, closest class prototype: {closest_class}, distance euclidean: {min_dist}")
        if class_name != closest_class:
            n_incorrect += 1
            partial_res.append(
                (class_name, closest_class)
            )

    print(f"Percentage of incorrect classifications: {n_incorrect / n_range}")
    print(f"Number of incorrect classifications: {n_incorrect}")
    print(f"Number of correct classifications: {(n_range - n_incorrect) / n_range}")
