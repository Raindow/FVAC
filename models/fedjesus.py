import numpy as np
import torch
import torch.optim as optim
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
import copy
from utils.args import *
from models.utils.federated_model import FederatedModel

class FedJesus(FederatedModel):
    NAME = 'fedjesus'
    COMPATIBILITY = ['homogeneity']

    def __init__(self, nets_list, args):
        super(FedJesus, self).__init__(nets_list, args)

    def ini(self):
        self.global_net = copy.deepcopy(self.nets_list[0])
        self.global_net.eval()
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

    def _hook(self):
        feats = []
        def _fn(m, i, o):
            feats.append(o)
        return _fn, feats
    
    def register_layer_hook(self, layer:nn.Module):
        hook_fn, feats = self._hook()
        hook = layer.register_forward_hook(hook_fn)
        return hook, feats

    def _train_net(self, index, net: torch.nn.Module, train_loader):
        net = net.to(self.device)
        net.train()
        global_net = self.global_net.to(self.device)
        global_net.eval()
        optimizer = optim.AdamW(
            net.parameters(), lr=self.local_lr, eps=1e-8, weight_decay=1e-5)
        ce_crit = nn.CrossEntropyLoss(reduction='none').to(self.device)
        ce_crit.to(self.device)
        # kd_crit = nn.KLDivLoss(log_target=True)
        # kd_crit.to(self.device)
        # kd_base = 1.2
        hook, flst = self.register_layer_hook(net.Up_conv3)
        g_hook, g_flst = self.register_layer_hook(global_net.Up_conv3)
        iterator = tqdm(range(self.local_epoch))
        for _iter in iterator:
            for batch_idx, (images, labels) in enumerate(train_loader):
                images = images.to(self.device)
                labels = labels.to(self.device)
                outputs = net(images)
                with torch.no_grad():
                    g_outputs = global_net(images)
                    g_pseudos = torch.softmax(g_outputs, dim=1)
                    g_weights = torch.amin(g_pseudos, dim=1)
                    binary_pseudos = torch.argmax(g_outputs, dim=1)
                    g_unsatisfied = torch.logical_xor(binary_pseudos, labels)
                    g_weights[g_unsatisfied] = torch.amax(g_pseudos, dim=1)[g_unsatisfied]
                    l_pseudos = torch.softmax(outputs, dim=1)
                    l_weights = torch.amin(l_pseudos, dim=1)
                    binary_pseudos = torch.argmax(outputs, dim=1)
                    l_unsatisfied = torch.logical_xor(binary_pseudos, labels)
                    l_weights[l_unsatisfied] = torch.amax(l_pseudos, dim=1)[l_unsatisfied]
                    weights = 0.8 * g_weights + 0.2 * l_weights
                    weights = weights / torch.sum(weights, dim=(-2, -1), keepdim=True)
                    feats = flst.pop()
                    g_feats = g_flst.pop()

                    
                loss = torch.mean(torch.sum(weights * ce_crit(outputs, labels), dim=(-2, -1)))
                
                optimizer.zero_grad()
                loss.backward()
                iterator.desc = f'Local Pariticipant {index} loss = {loss:.3f}'
                optimizer.step()
        hook.remove()
        g_hook.remove()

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