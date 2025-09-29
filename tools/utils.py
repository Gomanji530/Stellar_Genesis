import torch
import numpy as np
import pandas as pd
from astropy.io import fits


def device_selector(use_gpu: bool):
    # choose device
    if use_gpu:
        if torch.cuda.is_available():
            print("GPU Accelerate Enabled, Using CUDA Accelerate")
            device = torch.device('cuda')
        elif torch.backends.mps.is_built():
            print("GPU Accelerate Enabled, Using MPS Accelerate")
            device = torch.device('mps')
        else:
            print("No GPU Available, Using CPU")
            device = torch.device('cpu')
    else:
        print("Using CPU")
        device = torch.device('cpu')

    return device


def calculate_xyz(b, l, parallax):
    x = 1000 / parallax * np.cos(np.radians(b) * np.pi / 180) * np.cos(np.radians(l) * np.pi / 180)
    y = 1000 / parallax * np.cos(np.radians(b) * np.pi / 180) * np.sin(np.radians(l) * np.pi / 180)
    z = 1000 / parallax * np.sin(np.radians(b) * np.pi / 180)

    return x, y, z


def read_fits_data(data_path):
    hdul = fits.open(data_path)
    data = hdul[1].data
    hdul.close()
    return pd.DataFrame(data)
