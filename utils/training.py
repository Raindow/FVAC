import torch
from argparse import Namespace
from models.utils.federated_model import FederatedModel
from datasets.utils.federated_dataset import FederatedDataset
from typing import Tuple
from torch.utils.data import DataLoader
import numpy as np
from utils.logger import CsvWriter
from utils.metrics import Evaluate
from collections import Counter


def global_evaluate(model: FederatedModel, test_dl: DataLoader, evaluator: Evaluate, rtn_pred=False) -> Tuple[list, list]:
    if hasattr(model, 'global_evaluate'):
        return model.global_evaluate(test_dl, evaluator, rtn_pred)
    net = model.global_net
    status = net.training
    net.eval()
    metrics = []
    collect_preds = {}
    with torch.no_grad():
        for j, dl in enumerate(test_dl):
            preds = []
            for batch_idx, (images, masks) in enumerate(dl):
                images, masks = images.to(model.device), masks.to(model.device)
                outputs = net(images)
                outputs = torch.softmax(outputs, dim=1)
                outputs = outputs[:,1].data.cpu().numpy()
                preds.append(outputs)
            preds = np.concatenate(preds, axis=0)
            preds = dl.dataset.recompone_overlap(preds)
            if rtn_pred:
                collect_preds[dl.dataset.data_name] = preds
            evaluator.add_batch(dl.dataset.data['mask'][..., 0], preds)
            _, accuracy, specificity, sensitivity, precision = evaluator.confusion_matrix()

            metric = {
                'AUC_ROC': evaluator.auc_roc(),
                'AUC_PR': evaluator.auc_pr(),
                'Jaccard': evaluator.jaccard_index(),
                'F1': evaluator.f1_score(),
                'ACC': accuracy,
                'SE': sensitivity,
                'SP': specificity,
                'PR': precision
            }
            evaluator.clear()
            metric = {k: round(float(v), 3) for k, v in metric.items()}
            metrics.append(metric)
    net.train(status)
    if rtn_pred:
        return metrics, collect_preds
    return metrics


def train(model: FederatedModel, private_dataset: FederatedDataset, evaluator:Evaluate,
          args: Namespace) -> None:
    if args.csv_log:
        csv_writer = CsvWriter(args, private_dataset)

    model.N_CLASS = private_dataset.N_CLASS
    domains_list = private_dataset.DOMAINS_LIST
    domains_len = len(domains_list)

    if args.rand_dataset:
        max_num = 10
        is_ok = False

        while not is_ok:
            if model.args.dataset == 'fl_officecaltech':
                selected_domain_list = np.random.choice(domains_list, size=args.parti_num - domains_len, replace=True, p=None)
                selected_domain_list = list(selected_domain_list) + domains_list
            elif model.args.dataset == 'fl_digits':
                selected_domain_list = np.random.choice(domains_list, size=args.parti_num, replace=True, p=None)
            elif model.args.dataset == 'fl_vessel':
                selected_domain_list = np.random.choice(domains_list, size=args.parti_num - domains_len, replace=True, p=None)
                selected_domain_list = list(selected_domain_list) + domains_list

            result = dict(Counter(selected_domain_list))

            for k in result:
                if result[k] > max_num:
                    is_ok = False
                    break
            else:
                is_ok = True

    else:
        selected_domain_dict = {'mnist': 6, 'usps': 4, 'svhn': 3, 'syn': 7}  # base
        # selected_domain_dict = {'mnist': 1, 'usps': 1, 'svhn': 9, 'syn': 9}  # 20

        # selected_domain_dict = {'mnist': 3, 'usps': 2, 'svhn': 1, 'syn': 4}  # 10

        selected_domain_list = []
        for k in selected_domain_dict:
            domain_num = selected_domain_dict[k]
            for i in range(domain_num):
                selected_domain_list.append(k)

        selected_domain_list = np.random.permutation(selected_domain_list)

        result = Counter(selected_domain_list)
    print(result)

    print(selected_domain_list)
    pri_train_loaders, test_loaders = private_dataset.get_data_loaders(selected_domain_list)
    model.trainloaders = pri_train_loaders
    if hasattr(model, 'ini'):
        model.ini()

    metrics_dict = {}
    mean_metrics_list = []

    Epoch = args.communication_epoch
    for epoch_index in range(Epoch):
        model.epoch_index = epoch_index
        if hasattr(model, 'loc_update'):
            epoch_loc_loss_dict = model.loc_update(pri_train_loaders, test_loaders, evaluator)

        metrics = global_evaluate(model, test_loaders, evaluator)
        mean_metrics = {k: round(float(np.mean([m[k] for m in metrics])), 3) for k in metrics[0].keys()}
        mean_metrics_list.append(mean_metrics)

        print(f'The {str(epoch_index)} Communcation Metrics: {mean_metrics}, Method: {model.args.model}')
        for dl, m in zip(test_loaders, metrics):
            data_name = dl.dataset.data_name
            if data_name in metrics_dict:
                metrics_dict[data_name].append(m)
            else:
                metrics_dict[data_name] = [m]
            print(f'{dl.dataset.data_name}: {m}')
        print('')

    if args.csv_log:
        csv_writer.write_metrics(metrics_dict, mean_metrics_list)
    
    if args.save_model:
        model.save(csv_writer.para_foloder_path)