import numpy as np
import re
import json
def get_path_list(data_root, data_config):
    keys = [key for key in data_config.keys() if key in ['img', 'mask', 'fov']]
    dirs = {k: data_root / data_config[k] for k in keys}
    patterns = data_config['patterns']

    paths = {}
    for key in keys:
        pattern = patterns[key]
        filename_list = []
        for file in dirs[key].iterdir():
            filename_list.append(file)
        filename_list.sort(key=lambda x: re.match(pattern, x.stem).group(1))
        paths[key] = np.asarray(filename_list, dtype=object)
    return paths

def write_path_file(paths, save_path, file_name):
    paths = {k: [str(p) for p in v] for k, v in paths.items()}
    with (save_path / file_name).open('w') as f:
        json.dump(paths, f)