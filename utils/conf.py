import os
import random
import torch
import numpy as np


def get_device(device_id) -> torch.device:
    return torch.device("cuda:" + str(device_id) if torch.cuda.is_available() else "cpu")


def data_path() -> str:
    return '/data/tchen/pic_cls/'

def data_path_file(domain, mode) -> str:
    return f'prepare_dataset/data_path_files/{domain.upper()}/{mode}.txt'


def base_path() -> str:
    return './experiments/'


def checkpoint_path() -> str:
    return './checkpoint/'


def set_random_seed(seed: int, use_cuda: bool=True) -> None:
    """
    Sets the seeds at a certain value.
    :param seed: the value to be set
    """
    # random.seed(seed)
    # np.random.seed(seed)
    # torch.manual_seed(seed)
    # torch.cuda.manual_seed(seed)
    # torch.cuda.manual_seed_all(seed)

    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if use_cuda:
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)      # 多GPU  MULTI-GPU
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
