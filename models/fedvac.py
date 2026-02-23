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

class FedVAC(FederatedModel):
    NAME = 'fedvac'
    COMPATIBILITY = ['homogeneity']

    def __init__(self, nets_list, args):
        super(FedVAC, self).__init__(nets_list, args)

    def ini(self):
        self.global_net = copy.deepcopy(self.nets_list[0])
        self.global_net.eval()
        global_w = self.nets_list[0].state_dict()
        for _, net in enumerate(self.nets_list):
            net.load_state_dict(global_w)

        self.global_net = Wrapper(self.global_net).eval()
        self.nets_list = [Wrapper(net) for net in self.nets_list]
    
    def load_weights(self, path):
        state_dict = torch.load(path)
        self.global_net.net.load_state_dict(state_dict)
        for net in self.nets_list:
            net.net.load_state_dict(state_dict)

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
        _lambda = 0.5
        beta = 2

        # region 试验记录
        # para1 limit10000 k4 para2 limit60000 k4 para3 limit30000 k3 para4 weighted protos
        # 5 one proto 6 base ce 7 base + one proto
        # 8 1:1 9 2:1 10 5:1 11 only weight ce
        # endregion
        

        # region: 拆分之后的
        # Retinal
        # para1 普通ce para2 普通ce+feature align
        # para3 weighted ce+feature align 1:1 para4 1:2 best para6 only 前景
        # XA
        # para5 5e-4 para6 5e-3 para7 5e-3 完整损失
        # OCTA
        # para14 1e-4 Captillary para13 5e-5 Large para12 1e-6 Large para11 1e-5 para10 1e-3 para9 octa 1:2 para8 octa 1:1
        # endregion

        # region hyperparameters
        # para 1-6 _lamda 0.5 - 1
        # para 7-12 beta 0.5 1 2 3 4 5
        # retinal 1e-4 para 13-18  beta 0.5 1 2 3 4 5
        # OCTA 1e-5 para 19-24 beta 0.5 1 2 3 4 5
        # endregion

        # region ablation study
        # para1 ce para2 weighted ce para3 ce+feature align para4 weighted ce+feature align retinal
        # para5 ce para6 weighted ce para7 ce+feature align para8 weighted ce+feature align octa

        # region g 和 l 比例
        # para 1-11 _lambda 0.0 - 1 CF
        # para 12 - 22 _lambda 0.0 - 1 OCTA
        # endregion

        # region client number
        # para 23-26 6 4 8 10 CF
        # para 27-30 6 4 8 10 OCTA
        # endregion

        # region local epoch
        # para 1-3 1 5 10 CF
        # endregion

        # region local epoch
        # para 1-4 ch_idx 1 2 3 4 CF
        # para 5 le 15
        # endregion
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
                    weights = _lambda * g_weights + (1-_lambda) * l_weights

                    # g_outputs, g_latents = global_net(images)
                    # g_pseudos = torch.softmax(g_outputs, dim=1)
                    # g_entropy = -torch.sum(g_pseudos * torch.log(g_pseudos + 1e-8), dim=1)
                    # g_weights = g_entropy / np.log(2)
                    # binary_pseudos = torch.argmax(g_outputs, dim=1)
                    # g_unsatisfied = torch.logical_xor(binary_pseudos, labels)
                    # g_weights[g_unsatisfied] = 1 - g_entropy[g_unsatisfied]
                    # l_pseudos = torch.softmax(outputs, dim=1)
                    # l_entropy = -torch.sum(l_pseudos * torch.log(l_pseudos + 1e-8), dim=1)
                    # l_weights = l_entropy / np.log(2)
                    # binary_pseudos = torch.argmax(outputs, dim=1)
                    # l_unsatisfied = torch.logical_xor(binary_pseudos, labels)
                    # l_weights[l_unsatisfied] = 1 - l_entropy[l_unsatisfied]
                    # weights = _lambda * g_weights + (1-_lambda) * l_weights

                    scaled_labels = F.interpolate(labels[:, None].float(), scale_factor=.5**(ch_idx-1))[:, 0]
                    g_latents = g_latents[-ch_idx]
                    g_fgs = g_latents.permute(0, 2, 3, 1)[scaled_labels.bool(), :]
                    g_bgs = g_latents.permute(0, 2, 3, 1)[~scaled_labels.bool(), :]
                    g_fg_protos = g_fgs.mean(dim=0)
                    g_bg_protos = g_bgs.mean(dim=0)
                
                l_latents = latents[-ch_idx]
                l_fgs = l_latents.permute(0, 2, 3, 1)[scaled_labels.bool(), :]
                l_bgs = l_latents.permute(0, 2, 3, 1)[~scaled_labels.bool(), :]
                l_fg_protos = l_fgs.mean(dim=0)
                l_bg_protos = l_bgs.mean(dim=0)

                weights = weights / torch.sum(weights, dim=(-2, -1), keepdim=True)

                # loss = ce_crit(outputs, labels).mean()
                # loss = (weights * ce_crit(outputs, labels)).sum(dim=(-2, -1)).mean()
                # loss = ce_crit(outputs, labels).mean() \
                #     + beta * (mse_crit(l_fg_protos, g_fg_protos).mean() + mse_crit(l_bg_protos, g_bg_protos).mean())
                loss = (weights * ce_crit(outputs, labels)).sum(dim=(-2, -1)).mean() \
                    + beta * (mse_crit(l_fg_protos, g_fg_protos).mean() + mse_crit(l_bg_protos, g_bg_protos).mean())

                optimizer.zero_grad()
                loss.backward()
                iterator.desc = f'Local Pariticipant {index} loss = {loss:.3f}'
                optimizer.step()
            torch.cuda.empty_cache()
            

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

    # def global_evaluate(self, test_dls, evaluator, rtn_pred=False):
    #     net = self.global_net.to(self.device)
    #     status = net.training
    #     net.eval()
    #     metrics = []
    #     collect_preds = {}
    #     with torch.no_grad():
    #         for j, dl in enumerate(test_dls):
    #             preds = []
    #             for batch_idx, (images, masks) in enumerate(dl):
    #                     images, masks = images.to(self.device), masks.to(self.device)
    #                     outputs, _ = net(images)
    #                     outputs = torch.softmax(outputs, dim=1)
    #                     outputs = outputs[:, 1].data.cpu().numpy()
    #                     preds.append(outputs)
    #             preds = np.concatenate(preds, axis=0)
    #             preds = dl.dataset.recompone_overlap(preds)
    #             if rtn_pred:
    #                 collect_preds[dl.dataset.data_name] = preds
    #             evaluator.add_batch(dl.dataset.data['mask'][..., 0], preds)
    #             _, accuracy, specificity, sensitivity, precision = evaluator.confusion_matrix()

    #             metric = {
    #                 'AUC_ROC': evaluator.auc_roc(),
    #                 'AUC_PR': evaluator.auc_pr(),
    #                 'Jaccard': evaluator.jaccard_index(),
    #                 'F1': evaluator.f1_score(),
    #                 'ACC': accuracy,
    #                 'SE': sensitivity,
    #                 'SP': specificity,
    #                 'PR': precision
    #             }
    #             evaluator.clear()
    #             metric = {k: round(v, 6) for k, v in metric.items()}
    #             metrics.append(metric)
    #     net.train(status)
    #     if rtn_pred:
    #         return metrics, collect_preds
    #     return metrics

    def global_evaluate(self, test_dls, evaluator, rtn_pred=False):
        net = self.global_net.to(self.device)
        status = net.training
        net.eval()
        metrics = []
        collect_preds = {}
        collect_weights = {}
        with torch.no_grad():
            for j, dl in enumerate(test_dls):
                preds = []
                w_weights = []
                for batch_idx, (images, masks) in enumerate(dl):
                        images, masks = images.to(self.device), masks.to(self.device)
                        outputs, latent = net(images)
                        outputs = torch.softmax(outputs, dim=1)
                        weights = torch.amin(outputs, dim=1)
                        binary_pseudos = torch.argmax(outputs, dim=1)
                        unsatisfied = torch.logical_xor(binary_pseudos, masks)
                        weights[unsatisfied] = torch.amax(outputs, dim=1)[unsatisfied]
                        w_weights.append(weights.cpu().numpy())
                        outputs = outputs[:, 1].data.cpu().numpy()
                        preds.append(outputs)
                preds = np.concatenate(preds, axis=0)
                preds = dl.dataset.recompone_overlap(preds)
                w_weights = np.concatenate(w_weights, axis=0)
                w_weights = dl.dataset.recompone_overlap(w_weights)
                if rtn_pred:
                    collect_preds[dl.dataset.data_name] = preds
                    collect_weights[dl.dataset.data_name] = w_weights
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
        if rtn_pred:
            return metrics, collect_preds, collect_weights
        return metrics
    
    def save(self, path, name='last.pt'):
        global_model = self.global_net.net
        torch.save(global_model.state_dict(), os.path.join(path, name))