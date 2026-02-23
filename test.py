import argparse
import numpy as np
import torch
from pathlib import Path
from PIL import Image

from datasets import Priv_NAMES as DATASET_NAMES
from datasets import get_prive_dataset
from models import get_model, get_all_models
from utils.args import add_management_args
from utils.best_args import best_args
from utils.conf import set_random_seed
from utils.metrics import Evaluate
from utils.training import global_evaluate


def main(args):
    save_path = Path(args.save)
    save_path.mkdir(parents=True, exist_ok=True)

    priv_dataset = get_prive_dataset(args)

    backbones_list = priv_dataset.get_backbone(args.parti_num, None)

    model = get_model(backbones_list, args)
    if hasattr(model, 'ini'):
        model.ini()
    model.load_weights(save_path / 'last.pt')

    _, test_loaders = priv_dataset.get_data_loaders()
    
    evaluator = Evaluate(args.save)

    metrics_dict = {}
    mean_metrics_list = []
    metrics, collect_preds, collect_weights = global_evaluate(model, test_loaders, evaluator, rtn_pred=True)
    # metrics, collect_preds = global_evaluate(model, test_loaders, evaluator, rtn_pred=True)


    # for key, value in collect_preds.items():
    #     vis_path = save_path / f'{key}'
    #     vis_path.mkdir(parents=True, exist_ok=True)
    #     for i, img in enumerate(value):
    #         img = (img >= 0.5) * 255
    #         img = img.astype(np.uint8)
    #         img = Image.fromarray(img)
    #         img.save(vis_path / f'{i}.png')
    #         pass

    from matplotlib import pyplot as plt
    weight_save_path = save_path / 'weights'
    weight_save_path.mkdir(parents=True, exist_ok=True)
    for key, value in collect_weights.items():
        vis_path = weight_save_path / f'{key}'
        vis_path.mkdir(parents=True, exist_ok=True)
        for i, img in enumerate(value):
            # plt.imsave(vis_path / f'{i}.png', img)
            # pass
            cmap = plt.cm.viridis
            fig, ax = plt.subplots(figsize=(6, 6)) # 绘制热力图

            img_plot = ax.imshow(img, cmap=cmap, interpolation='nearest') # 添加颜色条
            cbar = plt.colorbar(img_plot, ax=ax, fraction=0.05, pad=0.04)
            ax.axis('off')
            # plt.imshow()
            fig.savefig(vis_path / f'{i}.png', bbox_inches='tight', pad_inches=0.1, transparent=True)
            pass


    # mean_metrics = {k: round(np.mean([m[k] for m in metrics]), 4) for k in metrics[0].keys()}
    # mean_metrics_list.append(mean_metrics)
    # for dl, m in zip(test_loaders, metrics):
    #     data_name = dl.dataset.data_name
    #     if data_name in metrics_dict:
    #         metrics_dict[data_name].append(m)
    #     else:
    #         metrics_dict[data_name] = [m]
    #     print(f'{dl.dataset.data_name}: {m}')
    # print('')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Test the model')
    parser.add_argument('--seed', type=int, default=0, help='The random seed.')
    parser.add_argument('--save', type=str, default='experiments/fl_vessel/fedowee/para3',
                        help='experiments output directory')
    parser.add_argument('--device_id', type=int, default=0, help='The Device Id for Experiment')
    parser.add_argument('--communication_epoch', type=int, default=100, help='The Communication Epoch in Federated Learning')
    parser.add_argument('--local_epoch', type=int, default=5, help='The Local Epoch for each Participant')
    parser.add_argument('--parti_num', type=int, default=1, help='The Number for Participants')
    parser.add_argument('--online_ratio', type=float, default=1, help='The Ratio for Online Clients')
    parser.add_argument('--model', type=str, default='fedper',  # moon fedinfonce
                        help='Model name.', choices=get_all_models())
    parser.add_argument('--structure', type=str, default='homogeneity')
    parser.add_argument('--dataset', type=str, default='fl_vessel',  # fl_officecaltech fl_digits fl_vessel
                        choices=DATASET_NAMES, help='Which scenario to perform experiments on.')

    parser.add_argument('--train_patch_h', type=int, default=256, help='The Patch Height for Training')
    parser.add_argument('--train_patch_w', type=int, default=256, help='The Patch Width for Training')
    parser.add_argument('--test_patch_h', type=int, default=128, help='The Patch Height for Testing')
    parser.add_argument('--test_patch_w', type=int, default=128, help='The Patch Width for Testing')
    parser.add_argument('--test_stride_h', type=int, default=32, help='The Stride Height for Testing')
    parser.add_argument('--test_stride_w', type=int, default=32, help='The Stride Width for Testing')

    torch.set_num_threads(4)
    add_management_args(parser)
    args = parser.parse_args()
    best = best_args[args.dataset][args.model]

    for key, value in best.items():
        setattr(args, key, value)
    set_random_seed(args.seed)

    main(args)
    print('test done')