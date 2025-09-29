import torch
from torch.utils.data import DataLoader, Dataset


class AstronomyDataset(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        return torch.tensor(self.data[index], dtype=torch.float)


def astronomy_dataloader(data, batch_size, num_workers=0):
    return DataLoader(AstronomyDataset(data), batch_size=batch_size, shuffle=True, num_workers=num_workers)
