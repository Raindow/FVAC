import torch.optim as optim
import torch.nn as nn
from torch.distributions import Bernoulli
from tqdm import tqdm
import copy
from utils.args import *
from models.utils.federated_model import FederatedModel
import torch
from utils.finch import FINCH
import numpy as np


def get_parser() -> ArgumentParser:
    parser = ArgumentParser(description='Federated learning via FedMask.')
    add_management_args(parser)
    add_experiment_args(parser)
    return parser


def agg_func(protos):
    """
    Returns the average of the weights.
    """
    for [label, proto_list] in protos.items():
        if len(proto_list) > 1:
            proto = 0 * proto_list[0].data
            for i in proto_list:
                proto += i.data
            protos[label] = proto / len(proto_list)
        else:
            protos[label] = proto_list[0]
    return protos


class FedMask(FederatedModel):
    NAME = 'fedmask'
    COMPATIBILITY = ['homogeneity']

    def __init__(self, nets_list, args, transform):
        super(FedMask, self).__init__(nets_list, args, transform)
        self.T = args.T
        self.infoNCET = args.infoNCET
        self.weight = args.weight
        self.global_protos = []
        self.global_protos_all=[]
        self.local_protos = {}

        self.reserv_ratio = args.reserv_ratio
        self.mask = None
        self.feature_dim = 512

    def ini(self):
        self.global_net = copy.deepcopy(self.nets_list[0])
        global_w = self.nets_list[0].state_dict()
        for _, net in enumerate(self.nets_list):
            net.load_state_dict(global_w)

    def proto_aggregation(self,local_protos_list):
        agg_protos_label = dict()
        for idx in self.online_clients:
            local_protos = local_protos_list[idx]
            for label in local_protos.keys():
                if label in agg_protos_label:
                    agg_protos_label[label].append(local_protos[label])
                else:
                    agg_protos_label[label] = [local_protos[label]]

        for [label, proto_list] in agg_protos_label.items():
            if len(proto_list) > 1:
                proto_list = [item.squeeze(0).detach().cpu().numpy().reshape(-1) for item in proto_list]
                proto_list = np.array(proto_list)

                c, num_clust, req_c = FINCH(proto_list, initial_rank=None, req_clust=None, distance='cosine',
                                            ensure_early_exit=False, verbose=True)
                class_cluster_list = list(np.unique(c[:,-1]))
                class_cluster_array=np.array(class_cluster_list)
                uniqure_cluster = np.unique(class_cluster_array).tolist()

                agg_selected_proto = []
                for _, cluster_index in enumerate(uniqure_cluster):
                    selected_array = np.where(class_cluster_array == cluster_index)

                    selected_proto_list = proto_list[selected_array]

                    proto = np.mean(selected_proto_list, axis=0, keepdims=True)

                    agg_selected_proto.append(torch.tensor(proto).view(1,-1))

                agg_protos_label[label]=agg_selected_proto
            else:
                agg_protos_label[label] = [proto_list[0].data]

        return agg_protos_label

    def calculate_dual_loss(self, f_now, label, all_f, mean_f, all_global_protos_keys):
        f_pos = np.array(all_f)[all_global_protos_keys == label.item()][0].to(self.device)
        f_neg = torch.cat(list(np.array(all_f)[all_global_protos_keys != label.item()])).to(self.device)
        info_loss = self.calculate_infonce(f_now,f_pos,f_neg)

        mean_f_pos = np.array(mean_f)[all_global_protos_keys == label.item()][0].to(self.device)
        mean_f_pos = mean_f_pos.view(1, -1)

        loss_mse = nn.MSELoss()
        conosistent_loss = loss_mse(f_now,mean_f_pos)

        dual_loss = info_loss+conosistent_loss
        return dual_loss

    def calculate_infonce(self,f_now,f_pos,f_neg):
        f_proto = torch.cat((f_pos, f_neg), dim=0)
        l = torch.cosine_similarity(f_now, f_proto, dim=1)
        l = l / self.infoNCET

        exp_l = torch.exp(l)
        exp_l = exp_l.view(1, -1)
        pos_mask = [1 for _ in range(f_pos.shape[0])] + [0 for _ in range(f_neg.shape[0])]
        pos_mask = torch.tensor(pos_mask, dtype=torch.float).to(self.device)
        pos_mask = pos_mask.view(1, -1)
        pos_l = exp_l * pos_mask
        sum_pos_l = pos_l.sum(1)
        sum_exp_l = exp_l.sum(1)
        infonce_loss = -torch.log(sum_pos_l / sum_exp_l)
        return infonce_loss

    def loc_update(self, priloader_list):
        total_clients = list(range(self.args.parti_num))
        online_clients = self.random_state.choice(total_clients, self.online_num, replace=False).tolist()
        self.online_clients = online_clients

        for i in online_clients:
            self._train_net(i, self.nets_list[i], priloader_list[i])
        self.global_protos = self.proto_aggregation(self.local_protos)

        self.global_protos_all = copy.deepcopy(self.global_protos)

        self.mask = Bernoulli(torch.ones(self.feature_dim) * self.reserv_ratio).sample().to(self.device).bool()

        for k in self.global_protos:
            label_global_protos = self.global_protos[k]
            for i in range(len(label_global_protos)):
                self.global_protos[k][i] = self.global_protos[k][i][:,self.mask]

        self.aggregate_nets(None)
        return None

    def _train_net(self, index, net, train_loader):
        net = net.to(self.device)
        optimizer = optim.SGD(net.parameters(), lr=self.local_lr, momentum=0.9, weight_decay=1e-5)
        criterion = nn.CrossEntropyLoss()
        criterion.to(self.device)

        # 预先找好
        if len(self.global_protos) != 0:
            all_global_protos_keys = np.array(list(self.global_protos.keys()))
            all_f = []
            mean_f = []
            for protos_key in all_global_protos_keys:
                temp_f = self.global_protos[protos_key]
                temp_f = torch.cat(temp_f, dim=0).to(self.device)
                all_f.append(temp_f.cpu())
                mean_f.append(torch.mean(temp_f,dim=0).cpu())
            all_f = [item.detach() for item in all_f]
            mean_f = [item.detach() for item in mean_f]

        iterator = tqdm(range(self.local_epoch))
        for iter in iterator:
            agg_protos_label = {}
            for batch_idx, (images, labels) in enumerate(train_loader):
                optimizer.zero_grad()

                images = images.to(self.device)
                labels = labels.to(self.device)
                f = net.features(images)
                outputs = net.classifier(f)

                lossCE = criterion(outputs, labels)

                if len(self.global_protos) == 0:
                    loss_InfoNCE = 0 * lossCE
                else:
                    i = 0
                    loss_InfoNCE = None

                    for label in labels:
                        # 判断当前label 是否存在对应的global protos
                        if label.item() in self.global_protos.keys():
                            f_now = f[i].unsqueeze(0)[:,self.mask]
                            loss_instance= self.calculate_dual_loss(f_now, label, all_f, mean_f, all_global_protos_keys)

                            if loss_InfoNCE is None:
                                loss_InfoNCE = loss_instance
                            else:
                                loss_InfoNCE +=loss_instance
                        i += 1
                    loss_InfoNCE = loss_InfoNCE / i
                loss_InfoNCE = loss_InfoNCE

                loss = lossCE + loss_InfoNCE
                loss.backward()
                iterator.desc = "Local Pariticipant %d CE = %0.3f,InfoNCE = %0.3f" % (index, lossCE, loss_InfoNCE)
                optimizer.step()

                if iter == self.local_epoch-1:
                    for i in range(len(labels)):
                        if labels[i].item() in agg_protos_label:
                            agg_protos_label[labels[i].item()].append(f[i,:])
                        else:
                            agg_protos_label[labels[i].item()] = [f[i,:]]

        agg_protos = agg_func(agg_protos_label)
        self.local_protos[index] = agg_protos

    # def proto_distill(self, f, outputs):
    #     proto_presudo_label = None
    #     for class_index in range(self.N_CLASS):
    #         global_class_proto = self.global_protos[class_index]
    #         class_sim = None
    #         for f_index, item in enumerate(global_class_proto):
    #             temp = global_class_proto[f_index].to(self.device)
    #             if f_index == 0:
    #                 class_sim = torch.cosine_similarity(f[:,self.mask], temp, dim=1).unsqueeze(0)
    #             else:
    #                 class_sim = torch.cat((class_sim, torch.cosine_similarity(f[:,self.mask], temp, dim=1).unsqueeze(0)), dim=0)
    #         class_sim = torch.mean(class_sim, dim=0)
    #         class_sim = class_sim.unsqueeze(1)
    #         if proto_presudo_label == None:
    #             proto_presudo_label = class_sim
    #         else:
    #             proto_presudo_label = torch.cat((proto_presudo_label, class_sim), dim=1)
    #     proto_presudo_label = proto_presudo_label.to(self.device)
    #     proto_presudo_label = F.softmax(proto_presudo_label / self.T, dim=1)
    #     soft_outputs = F.log_softmax(outputs / self.T, dim=1)
    #     loss_dis = torch.nn.KLDivLoss()(soft_outputs, proto_presudo_label) * (self.T ** 2)
    #     loss_dis = loss_dis
    #     return loss_dis


    # def _train_net(self, index, net, train_loader):
    #     net = net.to(self.device)
    #     optimizer = optim.SGD(net.parameters(), lr=self.local_lr, momentum=0.9, weight_decay=1e-5)
    #     criterion = nn.CrossEntropyLoss()
    #     criterion.to(self.device)
    #     iterator = tqdm(range(self.local_epoch))
    #     for iter in iterator:
    #         agg_protos_label = {}
    #         for batch_idx, (images, labels) in enumerate(train_loader):
    #             optimizer.zero_grad()
    #
    #             images = images.to(self.device)
    #             labels = labels.to(self.device)
    #             outputs = net(images)
    #             lossCE = criterion(outputs, labels)
    #
    #             f = net.features(images)
    #             loss_mse = nn.MSELoss()
    #             if len(self.global_protos) == 0:
    #                 lossProto = 0 * lossCE
    #             else:
    #                 f_new = copy.deepcopy(f.data[:,self.mask])
    #                 i = 0
    #                 for label in labels:
    #                     if label.item() in self.global_protos.keys():
    #                         f_new[i, :] = self.global_protos[label.item()][0].data
    #                     i += 1
    #                 lossProto = loss_mse(f_new, f[:,self.mask])
    #
    #             lossProto = lossProto * self.mu
    #
    #             loss = lossCE + lossProto
    #             loss.backward()
    #             iterator.desc = "Local Pariticipant %d CE = %0.3f,Proto = %0.3f" % (index, lossCE, lossProto)
    #             optimizer.step()
    #
    #             if iter == self.local_epoch - 1:
    #                 for i in range(len(labels)):
    #                     if labels[i].item() in agg_protos_label:
    #                         agg_protos_label[labels[i].item()].append(f[i, :])
    #                     else:
    #                         agg_protos_label[labels[i].item()] = [f[i, :]]
    #
    #     agg_protos = agg_func(agg_protos_label)
    #     self.local_protos[index] = agg_protos
