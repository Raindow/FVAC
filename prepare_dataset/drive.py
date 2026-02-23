#=========================================================
#
#  
#
#=========================================================
import numpy as np
import os
from pathlib import Path
from common import get_path_list, write_path_file

if __name__ == "__main__":
    cwd = Path(__file__).parent
    os.chdir(cwd)
    np.random.seed(2024)
    #------------Path of the dataset -------------------------
    data_root_path = Path('/data/tchen/')
    if not data_root_path.exists():
        raise ValueError("data path is not exist, Please make sure your data path is correct")
    #train
    train_config = {
        "img": "DRIVE/training/images/",
        "mask": "DRIVE/training/1st_manual/",
        "fov": "DRIVE/training/mask/",
        "patterns": {
            "img": r"(.*)_training",
            "mask": r"(.*)_manual1",
            "fov": r"(.*)_training_mask"
        }
    }
    #test
    test_config = {
        "img": "DRIVE/test/images/",
        "mask": "DRIVE/test/1st_manual/",
        "fov": "DRIVE/test/mask/",
        "patterns": {
            "img": r"(.*)_test",
            "mask": r"(.*)_manual1",
            "fov": r"(.*)_test_mask"
        }
    }

    #----------------------------------------------------------
    save_path = Path("./data_path_files/DRIVE/")
    save_path.mkdir(parents=True, exist_ok=True)

    train_data = get_path_list(data_root_path, train_config)
    print('Number of train imgs:',len(train_data['img']))
    write_path_file(train_data, save_path, 'train.txt')

    test_data = get_path_list(data_root_path, test_config)
    print('Number of test imgs:',len(test_data['img']))
    write_path_file(test_data, save_path, 'test.txt')

    print("Finish!")
    
