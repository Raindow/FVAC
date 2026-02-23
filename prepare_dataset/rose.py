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
    
    # region ROSE 1 SVC+DVC
    # =============== ROSE 1 SVC+DVC ===============
    # train
    train_config = {
        "img": "ROSE/ROSE-1/SVC_DVC/train/img",
        "mask": "ROSE/ROSE-1/SVC_DVC/train/gt",
        "patterns": {
            "img": r"(\d*)",
            "mask": r"(\d*)",
        }
    }
    #test
    test_config = {
        "img": "ROSE/ROSE-1/SVC_DVC/test/img",
        "mask": "ROSE/ROSE-1/SVC_DVC/test/gt",
        "patterns": {
            "img": r"(\d*)",
            "mask": r"(\d*)",
        }
    }

    #----------------------------------------------------------
    save_path = Path("./data_path_files/ROSE-1_SVC-DVC/")
    save_path.mkdir(parents=True, exist_ok=True)
    # endregion
    
    
    # region ROSE 1 SVC
    # =============== ROSE 1 SVC===============
    # # train
    # train_config = {
    #     "img": "ROSE/ROSE-1/SVC/train/img",
    #     "mask": "ROSE/ROSE-1/SVC/train/gt",
    #     "patterns": {
    #         "img": r"(\d*)",
    #         "mask": r"(\d*)",
    #     }
    # }
    # #test
    # test_config = {
    #     "img": "ROSE/ROSE-1/SVC/test/img",
    #     "mask": "ROSE/ROSE-1/SVC/test/gt",
    #     "patterns": {
    #         "img": r"(\d*)",
    #         "mask": r"(\d*)",
    #     }
    # }

    # #----------------------------------------------------------
    # save_path = Path("./data_path_files/ROSE-1_SVC/")
    # save_path.mkdir(parents=True, exist_ok=True)
    # endregion

    # region ROSE 1 DVC
    # =============== ROSE 1 DVC===============
    # # train
    # train_config = {
    #     "img": "ROSE/ROSE-1/DVC/train/img",
    #     "mask": "ROSE/ROSE-1/DVC/train/gt",
    #     "patterns": {
    #         "img": r"(\d*)",
    #         "mask": r"(\d*)",
    #     }
    # }
    # #test
    # test_config = {
    #     "img": "ROSE/ROSE-1/DVC/test/img",
    #     "mask": "ROSE/ROSE-1/DVC/test/gt",
    #     "patterns": {
    #         "img": r"(\d*)",
    #         "mask": r"(\d*)",
    #     }
    # }

    # #----------------------------------------------------------
    # save_path = Path("./data_path_files/ROSE-1_DVC/")
    # save_path.mkdir(parents=True, exist_ok=True)
    # endregion

    train_data = get_path_list(data_root_path, train_config)
    print('Number of train imgs:',len(train_data['img']))
    write_path_file(train_data, save_path, 'train.txt')

    test_data = get_path_list(data_root_path, test_config)
    print('Number of test imgs:',len(test_data['img']))
    write_path_file(test_data, save_path, 'test.txt')

    print("Finish!")
    
