# =========================================================
#
#  
#
# =========================================================
import numpy as np
import os
from pathlib import Path
from common import get_path_list, write_path_file


if __name__ == '__main__':
    cwd = Path(__file__).parent
    os.chdir(cwd)
    np.random.seed(2024)
    # ------------Path of the dataset --------------------------------
    data_root_path = Path('/data/tchen/')
    if not data_root_path.exists():
        raise ValueError('data path is not exist, Please make sure your data path is correct')
    data_config = {
        'img': 'CHASEDB1/images',
        'mask': 'CHASEDB1/1st_label',
        'fov': 'CHASEDB1/mask',
        'patterns': {
            'img': r'Image_(\d*[L|R])',
            'mask': r'Image_(\d*[L|R])_1stHO',
            'fov': r'Image_(\d*[L|R])'
        }
    }

    # ---------------save path-----------------------------------------
    save_path = Path('./data_path_files/CHASEDB1/')
    save_path.mkdir(parents=True, exist_ok=True)
    # -----------------------------------------------------------------
    data = get_path_list(data_root_path, data_config)
    # tree pseudo
    data_length = len(data['img'])
    print('Numbers of all imgs:', data_length)
    indices = np.arange(data_length)

    train_data = {k: v[:-8] for k, v in data.items()}
    test_data = {k: v[-8:] for k, v in data.items()}

    print('Number of train imgs:', len(train_data['img']))
    write_path_file(train_data, save_path, 'train.txt')

    print('Number of test imgs:', len(test_data['img']))
    write_path_file(test_data, save_path, 'test.txt')

    print('Finish!')
