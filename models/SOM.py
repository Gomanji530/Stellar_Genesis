import torch
import numpy as np
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP


class SOM(nn.Module):
    def __init__(self, input_dim, map_size, num_epochs, distance='euclidean',
                 alpha_0=None, sigma_0=None):
        super(SOM, self).__init__()
        self.input_dim = input_dim
        self.map_size = map_size
        self.num_neurons = map_size[0] * map_size[1]
        self.distance = distance
        self.alpha_0 = 0.3 if alpha_0 is None else alpha_0
        self.sigma_0 = max(map_size) / 2.0 if sigma_0 is None else sigma_0
        self.num_epochs = num_epochs

        # Generate neuron grid locations
        self.neuron_locations = nn.Parameter(self._generate_neuron_locations())

        self.weights = nn.Parameter(torch.randn(self.num_neurons, self.input_dim))
        torch.nn.init.xavier_uniform_(self.weights)

    def _generate_neuron_locations(self):
        locations = []
        for i in range(self.map_size[0]):
            for j in range(self.map_size[1]):
                locations.append([i, j])
        return torch.Tensor(locations)

    def get_distances(self, x, y):
        if self.distance.lower() == 'euclidean':
            distances = torch.norm(x - y, dim=1)
            return distances

    def find_bmu(self, x):
        distances = self.get_distances(x, self.weights)
        # Find index of the best matching unit (BMU)
        bmu_index = torch.argmin(distances)
        return bmu_index

    def forward(self, x, iteration):
        # Find the BMU index for the input sample
        bmu_index = self.find_bmu(x)
        # Retrieve BMU grid location
        bmu_location = self.neuron_locations[bmu_index.int()]

        # Update learning rate and neighborhood size
        alpha_q = self.alpha_0 * (1 - iteration / self.num_epochs)
        sigma_q = self.sigma_0 * (1 - iteration / self.num_epochs)

        # Calculate distances of other neurons to the BMU
        distances_to_bmu = self.get_distances(self.neuron_locations, bmu_location)

        # Calculate influence on weights based on distances and neighborhood size
        influence = torch.exp(-distances_to_bmu**2 / sigma_q**2)

        # If training, update weights
        if self.training:
            delta_weights = alpha_q * influence.view(-1, 1) * (x - self.weights)
            self.weights.data += delta_weights
            return bmu_index, delta_weights
        else:
            return bmu_index

    def calculate_u_matrix(self):
        # get weight matrix
        weight = self.get_weights()

        # get diff in cols and rows
        diff_row = torch.sum(torch.pow(torch.diff(weight, dim=0), 2), dim=-1)
        diff_col = torch.sum(torch.pow(torch.diff(weight, dim=1), 2), dim=-1)

        # calculate u matrix
        u_matrix = diff_row[:, :-1] + diff_col[:-1, :]

        return u_matrix

    def get_weights(self):
        return self.weights.view(self.map_size + (self.input_dim,))


def train_som(som, dataloader, num_epochs, device):
    # Put model into device
    som.to(device)
    som.train()

    # Train loop
    for epoch in range(num_epochs):
        total_weight_change = 0.0

        with torch.no_grad():
            for batch in dataloader:
                torch.cuda.empty_cache()
                inputs = batch
                inputs = inputs.to(device)

                # Perform SOM updates for each data point in the batch
                batch_size = inputs.shape[0]
                for i in range(batch_size):
                    bmu_index, delta_weights = som(inputs[i], epoch)
                    total_weight_change += delta_weights

        # Calculate and print the average weight change for this iteration
        avg_weight_change = torch.mean(torch.abs(total_weight_change))
        print(f"epoch [{epoch + 1}/{num_epochs}] - Avg Weight Change: {avg_weight_change.item():.4f}")

        # Clear intermediate results to release memory
        torch.cuda.empty_cache()


def map_bmu(som, data, device):
    som.to(device)
    som.eval()
    bmu_list = []
    for i in range(data.shape[0]):
        with torch.no_grad():
            input = torch.Tensor(data[i]).to(device)
            bmu_index = som.find_bmu(input)
        bmu_list.append(som.neuron_locations[bmu_index.int()].cpu().type(torch.int).tolist())

    return np.array(bmu_list)
