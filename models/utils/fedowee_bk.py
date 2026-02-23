import numpy as np
import os
import torch
import torch.optim as optim
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
import copy
from utils.args import *
from models.utils.federated_model import FederatedModel

class Wrapper(nn.Module):
    def __init__(self, net):
        super(Wrapper, self).__init__()
        self.net = net

    def forward(self, x):
        latents  = self.net.encoder(x)
        outputs = self.net.decoder(latents)
        latents.extend(outputs[:-1])
        return outputs[-1], latents

class FedOwee(FederatedModel):
    NAME = 'fedowee'
    COMPATIBILITY = ['homogeneity']

    def __init__(self, nets_list, args):
        super(FedOwee, self).__init__(nets_list, args)

    def ini(self):
        self.global_net = copy.deepcopy(self.nets_list[0])
        self.global_net.eval()
        global_w = self.nets_list[0].state_dict()
        for _, net in enumerate(self.nets_list):
            net.load_state_dict(global_w)

        self.global_net = Wrapper(self.global_net).eval()
        self.nets_list = [Wrapper(net) for net in self.nets_list]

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
        optimizer = optim.AdamW(
            net.parameters(), lr=self.local_lr, eps=1e-8, weight_decay=1e-5)
        
        ce_crit = nn.CrossEntropyLoss(reduction='none').to(self.device)
        mse_crit = nn.MSELoss(reduction='none').to(self.device)
        ch_idx = 2
        beta = 1

        iterator = tqdm(range(self.local_epoch))
        for _iter in iterator:
            for batch_idx, (images, labels) in enumerate(train_loader):
                images = images.to(self.device)
                labels = labels.to(self.device)
                outputs, latents = net(images)
                with torch.no_grad():
                    g_outputs, g_latents = global_net(images)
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
                    fte_weights = 1 - g_weights
                    weights = weights / torch.sum(weights, dim=(-2, -1), keepdim=True)
                    # b, w_h, w_w = weights.shape
                    # weights = torch.softmax(weights.view(b, -1), dim=-1).view(b, w_h, w_w)
                    fte_weights = F.interpolate(fte_weights[:, None], scale_factor=.5**(ch_idx-1), mode='bilinear', antialias=True)[:, 0]
                    scaled_labels = F.interpolate(labels[:, None].float(), scale_factor=.5**(ch_idx-1))[:, 0]
                    _, f_h, f_w = fte_weights.shape

                # 13 /sum w_ce+单fg 15 0.5+0.5 16 ce + 仅fg 17 正常的损失 19 soft weight
                # loss = torch.mean(torch.sum(weights * ce_crit(outputs, labels), dim=(-2, -1))) \
                # + beta * torch.mean(torch.sum(fte_weights * torch.mean(mse_crit(latents[-ch_idx], g_latents[-ch_idx]), dim=1), dim=(-2, -1)))

                # loss = torch.mean(torch.mean(ce_crit(outputs, labels), dim=(-2, -1))) \
                #     + beta * torch.mean(torch.stack([(torch.softmax(fw[l], dim=0) * mse_crit(lt[:, l], glt[:, l]).mean(dim=0)).sum(dim=0) for fw, lt, glt, l in zip(fte_weights, latents[-ch_idx], g_latents[-ch_idx], scaled_labels.bool())]))
                
                # loss = torch.mean(torch.sum(weights * ce_crit(outputs, labels), dim=(-2, -1))) \
                #     + beta * torch.mean(torch.stack([(torch.softmax(fw[l], dim=0) * mse_crit(lt[:, l], glt[:, l]).mean(dim=0)).sum(dim=0) for fw, lt, glt, l in zip(fte_weights, latents[-ch_idx], g_latents[-ch_idx], scaled_labels.bool())])) \
                #     + beta * torch.mean(torch.stack([(torch.softmax(fw[l], dim=0) * mse_crit(lt[:, l], glt[:, l]).mean(dim=0)).sum(dim=0) for fw, lt, glt, l in zip(fte_weights, latents[-ch_idx], g_latents[-ch_idx], ~(scaled_labels.bool()))]))
                
                # loss = torch.mean(torch.sum(weights * ce_crit(outputs, labels), dim=(-2, -1))) \
                #     + 0.5 * torch.mean(torch.stack([(torch.softmax(fw[l], dim=0) * mse_crit(lt[:, l], glt[:, l]).mean(dim=0)).sum(dim=0) for fw, lt, glt, l in zip(fte_weights, latents[-ch_idx], g_latents[-ch_idx], scaled_labels.bool())])) \
                #     + 0.5 * torch.mean(torch.stack([(torch.softmax(fw[l], dim=0) * mse_crit(lt[:, l], glt[:, l]).mean(dim=0)).sum(dim=0) for fw, lt, glt, l in zip(fte_weights, latents[-ch_idx], g_latents[-ch_idx], ~(scaled_labels.bool()))]))

                # loss = (weights * ce_crit(outputs, labels)).sum(dim=(-2, -1)).mean()  + (torch.softmax(fte_weights.view(b, -1), dim=-1).view(b, f_h, f_w) * mse_crit(latents[-ch_idx], g_latents[-ch_idx]).mean(dim=1)).sum(dim=(-2, -1)).mean()
                loss = (weights * ce_crit(outputs, labels)).sum(dim=(-2, -1)).mean()
                
                    # + beta * torch.mean(torch.stack([(fw[l] / fw[l].sum(dim=-1, keepdim=True) * mse_crit(lt[:, l], glt[:, l]).mean(dim=0)).sum(dim=0) for fw, lt, glt, l in zip(fte_weights, latents[-ch_idx], g_latents[-ch_idx], scaled_labels.bool())])) \
                    # + beta * torch.mean(torch.stack([(fw[l] / fw[l].sum(dim=-1, keepdim=True) * mse_crit(lt[:, l], glt[:, l]).mean(dim=0)).sum(dim=0) for fw, lt, glt, l in zip(fte_weights, latents[-ch_idx], g_latents[-ch_idx], ~(scaled_labels.bool()))]))
                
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

    def global_evaluate(self, test_dls, evaluator):
        net = self.global_net.to(self.device)
        status = net.training
        net.eval()
        metrics = []
        for j, dl in enumerate(test_dls):
            preds = []
            for batch_idx, (images, masks) in enumerate(dl):
                with torch.no_grad():
                    images, masks = images.to(self.device), masks.to(self.device)
                    outputs, _ = net(images)
                    outputs = torch.softmax(outputs, dim=1)
                    outputs = outputs[:, 1].data.cpu().numpy()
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
    
    def save(self, path, name='last.pt'):
        global_model = self.global_net.net
        torch.save(global_model, os.path.join(path, name))