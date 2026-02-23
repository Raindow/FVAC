import numpy as np
import torch
import torch.optim as optim
import torch.nn as nn
from tqdm import tqdm
import copy
from utils.args import *
from models.utils.federated_model import FederatedModel


class FedAvG(FederatedModel):
    NAME = 'fedavg'
    COMPATIBILITY = ['homogeneity']

    def __init__(self, nets_list, args):
        super(FedAvG, self).__init__(nets_list, args)

    def ini(self):
        self.global_net = copy.deepcopy(self.nets_list[0])
        global_w = self.nets_list[0].state_dict()
        for _, net in enumerate(self.nets_list):
            net.load_state_dict(global_w)

    def loc_update(self, priloader_list, test_loaders, evaluator):
        total_clients = list(range(self.args.parti_num))
        online_clients = self.rng.choice(
            total_clients, self.online_num, replace=False).tolist()
        self.online_clients = online_clients

        for i in online_clients:
            self._train_net(i, self.nets_list[i], priloader_list[i])

        self.aggregate_nets(None)

        return None

    def _train_net(self, index, net: torch.nn.Module, train_loader):
        net = net.to(self.device)
        net.train()
        optimizer = optim.AdamW(
            net.parameters(), lr=self.local_lr, eps=1e-8, weight_decay=1e-5)
        criterion = nn.CrossEntropyLoss()
        # criterion.to(self.device)
        # region client number
        # para 1-4 6 4 8 10 CF
        # endregion
        iterator = tqdm(range(self.local_epoch))
        for _ in iterator:
            for batch_idx, (images, labels) in enumerate(train_loader):
                images = images.to(self.device)
                labels = labels.to(self.device)
                outputs = net(images)
                loss = criterion(outputs, labels)
                optimizer.zero_grad()
                loss.backward()
                iterator.desc = f'Local Pariticipant {index} loss = {loss:.3f}'
                optimizer.step()

    def _test_net(self, index, net, test_loader, evaluator):
        net = net.to(self.device)
        net.eval()
        criterion = nn.CrossEntropyLoss()
        criterion.to(self.device)
        preds = []
        with torch.no_grad():
            for batch_idx, (images, labels) in enumerate(test_loader):
                images = images.to(self.device)
                labels = labels.to(self.device)
                outputs = net(images)
                loss = criterion(outputs, labels)
                outputs = torch.softmax(outputs, dim=1)
                outputs = outputs[:,1].data.cpu().numpy()
                preds.append(outputs)
        preds = np.concatenate(preds, axis=0)
        preds = test_loader.dataset.recompone_overlap(preds)
        evaluator.add_batch(test_loader.dataset.data['mask'][..., 0], preds)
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
        metric = {k: round(v, 3) for k, v in metric.items()}
        print(f'Local Participant {index} on {test_loader.dataset.data_name} evaluation result is\n{metric}')