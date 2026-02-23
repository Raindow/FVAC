import numpy as np
import torch
import torch.optim as optim
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
import copy
from utils.args import *
from models.utils.federated_model import FederatedModel

class FedKd(FederatedModel):
    NAME = 'fedkd'
    COMPATIBILITY = ['homogeneity']

    def __init__(self, nets_list, args):
        super(FedKd, self).__init__(nets_list, args)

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

    def _train_net(self, index, net: torch.nn.Module, train_loader):
        net = net.to(self.device)
        net.train()
        global_net = self.global_net.to(self.device)
        global_net.eval()
        # optimizer = optim.SGD(
        #     net.parameters(), lr=self.local_lr, momentum=0.9, weight_decay=1e-5)
        optimizer = optim.AdamW(
            net.parameters(), lr=self.local_lr, eps=1e-8, weight_decay=1e-5)
        # lr = self.local_lr
        # if self.epoch_index > 74:
        #     lr *= 0.1
        # optimizer = optim.AdamW(
        #     net.parameters(), lr=lr, eps=1e-8, weight_decay=1e-5)
        ce_crit = nn.CrossEntropyLoss()
        ce_crit.to(self.device)
        kd_crit = nn.KLDivLoss(log_target=True)
        kd_crit.to(self.device)
        kd_T = 1
        lambda_kd = 1
        nce_crit = nn.CrossEntropyLoss(reduction='none').to(self.device)
        iterator = tqdm(range(self.local_epoch))
        for _iter in iterator:
            for batch_idx, (images, labels) in enumerate(train_loader):
                images = images.to(self.device)
                labels = labels.to(self.device)
                # with torch.no_grad():
                #     pseudos = global_net(images)
                # loss = ce_crit(outputs, labels) + (kd_T**2) * kd_crit(F.log_softmax(outputs / kd_T, dim=1), F.log_softmax(pseudos / kd_T, dim=1))
                # loss = ce_crit(outputs, labels) +  lambda_kd * kd_crit(F.log_softmax(outputs / kd_T, dim=1), F.log_softmax(pseudos / kd_T, dim=1))

                # with torch.no_grad():
                #     pseudos = global_net(images)
                #     pseudos = torch.softmax(pseudos, dim=1)
                #     b, c, h, w = pseudos.shape
                #     pseudos = pseudos.view(b, c, -1)
                #     bin_pseu = pseudos.argmax(dim=1)
                #     count = torch.sum(bin_pseu, dim=1)
                #     topk = torch.clamp((0.8 * count).to(torch.long), min=1)
                #     indices = [torch.topk(p, k)[1] for p, k in zip(pseudos[:, 1], topk)]
                #     bin_pseu = torch.zeros_like(bin_pseu)
                #     for b_p, idx in zip(bin_pseu, indices):
                #         b_p[idx] = 1
                #     bin_pseu = bin_pseu.view(b, h, w)
                # loss = ce_crit(outputs, labels) + 0.05 * ce_crit(outputs, bin_pseu)

                # with torch.no_grad():
                #     pseudos = global_net(images)
                #     pseudos = torch.softmax(pseudos, dim=1)
                #     weights = torch.amin(pseudos, dim=1)
                #     weights = weights / (torch.sum(weights, dim=(-2, -1), keepdim=True) + 1e-8)
                # loss = ce_crit(outputs, labels) + torch.mean(torch.sum(weights * nce_crit(outputs, pseudos), dim=(-2, -1)))

                # with torch.no_grad():
                #     g_outputs = global_net(images)
                #     pseudos = torch.softmax(g_outputs, dim=1)
                #     weights = torch.amin(pseudos, dim=1)
                #     weights = weights / torch.sum(weights, dim=(-2, -1), keepdim=True)
                # loss = ce_crit(outputs, labels) + torch.mean(torch.sum(weights * nce_crit(outputs, labels), dim=(-2, -1))) + (kd_T**2) * kd_crit(F.log_softmax(outputs / kd_T, dim=1), F.log_softmax(g_outputs / kd_T, dim=1))
                
                outputs = net(images)
                with torch.no_grad():
                    g_outputs = global_net(images)
                    pseudos = torch.softmax(g_outputs, dim=1)
                    g_weights = torch.amin(pseudos, dim=1)
                    binary_pseudos = torch.argmax(g_outputs, dim=1)
                    unsatisfied = torch.logical_xor(binary_pseudos, labels)
                    g_weights[unsatisfied] = torch.amax(pseudos, dim=1)[unsatisfied]
                    # weights = weights / torch.sum(weights, dim=(-2, -1), keepdim=True)
                    pseudos = torch.softmax(outputs, dim=1)
                    l_weights = torch.amin(pseudos, dim=1)
                    binary_pseudos = torch.argmax(outputs, dim=1)
                    unsatisfied = torch.logical_xor(binary_pseudos, labels)
                    l_weights[unsatisfied] = torch.amax(pseudos, dim=1)[unsatisfied]
                    # l_weights = l_weights / torch.sum(l_weights, dim=(-2, -1), keepdim=True)
                    weights = 0.8 * g_weights + 0.2 * l_weights
                    weights = weights / torch.sum(weights, dim=(-2, -1), keepdim=True)
                
                loss = torch.mean(torch.sum(weights * nce_crit(outputs, labels), dim=(-2, -1))) \
                    + (kd_T**2) * kd_crit(F.log_softmax(outputs / kd_T, dim=1), F.log_softmax(g_outputs / kd_T, dim=1))

                # with torch.no_grad():
                #     g_outputs = global_net(images)
                #     pseudos = torch.softmax(g_outputs, dim=1)
                #     weights = torch.amin(pseudos, dim=1)
                #     weights = weights / torch.sum(weights, dim=(-2, -1), keepdim=True)
                # loss = torch.mean(torch.sum(weights * nce_crit(outputs, labels), dim=(-2, -1))) + (kd_T**2) * kd_crit(F.log_softmax(outputs / kd_T, dim=1), F.log_softmax(g_outputs / kd_T, dim=1))

                # with torch.no_grad():
                #     g_outputs = global_net(images)
                #     pseudos = torch.softmax(g_outputs, dim=1)
                #     weights = torch.zeros_like(pseudos[:,0])
                    
                #     for i in range(weights.shape[0]):
                #         m = labels[i].bool()
                #         if m.sum() == 0:
                #             weights[i] = 1
                #             continue
                #         w0 = (1 - pseudos[i, 0])[~m] / (1 - pseudos[i, 0])[~m].max()
                #         w1 = (1 - pseudos[i, 1])[m] / (1 - pseudos[i, 1])[m].max()
                #         weights[i][~m] = w0
                #         weights[i][m] = w1
                #     weights = weights / torch.sum(weights, dim=(-2, -1), keepdim=True)

                # loss = torch.mean(torch.sum(weights * nce_crit(outputs, labels), dim=(-2, -1))) + (kd_T**2) * kd_crit(F.log_softmax(outputs / kd_T, dim=1), F.log_softmax(g_outputs / kd_T, dim=1))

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

    # def global_evaluate(self, test_dls, evaluator):
    #     net = self.global_net.to(self.device)
    #     status = net.training
    #     net.eval()
    #     metrics = []
    #     for j, dl in enumerate(test_dls):
    #         preds = []
    #         for batch_idx, (images, masks) in enumerate(dl):
    #             with torch.no_grad():
    #                 images, masks = images.to(self.device), masks.to(self.device)
    #                 outputs, _ = net(images)
    #                 outputs = torch.softmax(outputs, dim=1)
    #                 outputs = outputs[:, 1].data.cpu().numpy()
    #                 preds.append(outputs)
    #         preds = np.concatenate(preds, axis=0)
    #         preds = dl.dataset.recompone_overlap(preds)
    #         evaluator.add_batch(dl.dataset.data['mask'][..., 0], preds)
    #         _, accuracy, specificity, sensitivity, precision = evaluator.confusion_matrix()

    #         metric = {
    #             'AUC_ROC': evaluator.auc_roc(),
    #             'AUC_PR': evaluator.auc_pr(),
    #             'Jaccard': evaluator.jaccard_index(),
    #             'F1': evaluator.f1_score(),
    #             'ACC': accuracy,
    #             'SE': sensitivity,
    #             'SP': specificity,
    #             'PR': precision
    #         }
    #         evaluator.clear()
    #         metric = {k: round(v, 3) for k, v in metric.items()}
    #         metrics.append(metric)

    #     net.train(status)
    #     return metrics