import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
class_weights = torch.tensor([1.0, 1.0, 3.0, 1.0]).to(device)
epochs = 25
batch_size = 64
lr = 0.0001
weight_decay = 1e-4