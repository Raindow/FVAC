import numpy as np
import torch
import torch.optim as optim
import torch.nn as nn
from tqdm import tqdm
import copy
from utils.args import *
from models.utils.federated_model import FederatedModel


class Wrapper(nn.Module):
    def __init__(self, net, n_head):
        super(Wrapper, self).__init__()
        self.net = net
        self.n_head = n_head
        self.heads = nn.ModuleList(
            [copy.deepcopy(self.net.Conv_1x1) for _ in range(n_head)])
        self.net.Conv_1x1 = nn.Identity()

    def forward(self, x):
        x = self.net(x)
        xs = [head(x) for head in self.heads]
        return xs

    def parameters(self, recurse=True, index=None):
        if index is None:
            for param in super().parameters(recurse=recurse):
                yield param
        else:
            for name, param in super().named_parameters(recurse=recurse):
                if 'heads.' in name and str(index) not in name and str(self.n_head-1) not in name:
                    continue
                yield param


class FedPer(FederatedModel):
    NAME = 'fedper'
    COMPATIBILITY = ['homogeneity']

    def __init__(self, nets_list, args):
        super(FedPer, self).__init__(nets_list, args)
        self.mu = args.mu


    def ini(self):
        self.global_net = copy.deepcopy(self.nets_list[0])
        global_w = self.nets_list[0].state_dict()
        for _, net in enumerate(self.nets_list):
            net.load_state_dict(global_w)

        self.global_net = Wrapper(self.global_net, len(self.nets_list)+1)
        self.nets_list = [Wrapper(net, len(self.nets_list)+1)
                          for net in self.nets_list]
        
        
    def loc_update(self, priloader_list, test_loaders, evaluator):
        total_clients = list(range(self.args.parti_num))
        online_clients = self.rng.choice(
            total_clients, self.online_num, replace=False).tolist()
        self.online_clients = online_clients

        for i in online_clients:
            self._train_net(i, self.nets_list[i], priloader_list[i])
            pass
            # data_name = priloader_list[i].dataset.data_name
            # test_loader = next(
            #     (loader for loader in test_loaders if loader.dataset.data_name == data_name))
            # self._test_net(i, self.nets_list[i], test_loader, evaluator)

        self.aggregate_nets(None)

        return None

    def aggregate_nets(self, freq=None):
        global_net = self.global_net
        nets_list = self.nets_list

        online_clients = self.online_clients
        global_w = self.global_net.state_dict()

        if self.args.averaging == 'weight':
            online_clients_dl = [self.trainloaders[online_clients_index]
                                 for online_clients_index in online_clients]
            online_clients_len = [
                dl.sampler.indices.size for dl in online_clients_dl]
            online_clients_all = np.sum(online_clients_len)
            freq = online_clients_len / online_clients_all
        else:
            # if freq == None:
            parti_num = len(online_clients)
            freq = [1 / parti_num for _ in range(parti_num)]

        for k in global_w:
            global_w[k]
        for index, net_id in enumerate(online_clients):
            net = nets_list[net_id]
            net_para = net.net.state_dict()
            head_para = net.heads.state_dict()

            if index == 0:
                # 第一次初始化，直接设置值
                for key in net_para:
                    global_w[f'net.{key}'] = net_para[key] * freq[index]

                for key in head_para:
                    if str(net_id) in key:
                        global_w[f'heads.{key}'] = head_para[key]
                    elif str(len(online_clients)) in key:
                        global_w[f'heads.{key}'] = head_para[key] * freq[index]
            else:
                # 不是第一次，累加值
                for key in net_para:
                    global_w[f'net.{key}'] += net_para[key] * freq[index]

                for key in head_para:
                    if str(net_id) in key:
                        global_w[f'heads.{key}'] = head_para[key]
                    elif str(len(online_clients)) in key:
                        global_w[f'heads.{key}'] += head_para[key] * freq[index]

        global_net.load_state_dict(global_w)

        for _, net in enumerate(nets_list):
            net.load_state_dict(global_net.state_dict())

    def _train_net(self, index, net: torch.nn.Module, train_loader):
        net = net.to(self.device)
        net.train()
        optimizer = optim.AdamW(
            net.parameters(index=None if self.epoch_index == 0 else index), lr=self.local_lr, eps=1e-8, weight_decay=1e-5)
        criterion = nn.CrossEntropyLoss()
        criterion = criterion.to(self.device)
        iterator = tqdm(range(self.local_epoch))
        self.global_net = self.global_net.to(self.device)
        self.global_net.eval()
        global_weight_collector = list(self.global_net.parameters())
        for i in iterator:
            weights = [np.cos((np.pi / 2) * (i / (self.local_epoch - 1))) for _ in range(net.n_head)]
            weights[index] = 1.0
            weights[-1] = 1.0
            for batch_idx, (images, labels) in enumerate(train_loader):
                images = images.to(self.device)
                labels = labels.to(self.device)
                outputs = net(images)
                loss = sum([w * criterion(o, labels)
                            for w, o in zip(weights, outputs)])
                fed_prox_reg = 0.0
                for param_index, param in enumerate(net.parameters()):
                    fed_prox_reg += ((0.01 / 2) * torch.norm((param - global_weight_collector[param_index])) ** 2)
                loss += self.mu * fed_prox_reg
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
                loss = sum([criterion(o, labels) for o in outputs])
                outputs = torch.softmax(outputs[-1], dim=1)
                outputs = outputs[:, 1].data.cpu().numpy()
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
        print(
            f'Local Participant {index} on {test_loader.dataset.data_name} evaluation result is\n{metric}')

    def global_evaluate(self, test_dls, evaluator):
        net = self.global_net
        status = net.training
        net.eval()
        metrics = []
        for j, dl in enumerate(test_dls):
            preds = []
            for batch_idx, (images, masks) in enumerate(dl):
                with torch.no_grad():
                    images, masks = images.to(
                        self.device), masks.to(self.device)
                    outputs = net(images)
                    outputs = [torch.softmax(o, dim=1) for o in outputs]
                    outputs = outputs[-1][:, 1].data.cpu().numpy()
                    preds.append(outputs)
            preds = np.concatenate(preds, axis=0)
            preds = dl.dataset.recompone_overlap(preds)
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
            metric = {k: round(v, 3) for k, v in metric.items()}
            metrics.append(metric)

        net.train(status)
        return metrics
