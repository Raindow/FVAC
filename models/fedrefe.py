import numpy as np
import torch
import torch.optim as optim
import torch.nn.functional as F
import torch.nn as nn
from tqdm import tqdm
import copy
from utils.args import *
from models.utils.federated_model import FederatedModel
from diffusers.models import AutoencoderKL
from transformers import AutoModel

class Wrapper(nn.Module):
    def __init__(self, net):
        super(Wrapper, self).__init__()
        self.net = net
        self.vae = AutoencoderKL.from_pretrained("stabilityai/sdxl-vae")
        self.mlp = nn.Sequential(
            nn.Conv2d(512, 256, 1),
            nn.ReLU(),
            nn.Conv2d(256, 64, 1),
            nn.ReLU(),
            nn.Conv2d(64, 4, 1),
        )
    
    def forward(self, x, y):
        latent1 = self.net.encoder(x)
        proj1 = self.mlp(latent1[1])
        o1 = self.net.decoder(latent1)
        y = (y*2-1).float()
        y = y.unsqueeze(1).expand(-1, 3, -1, -1)
        latent_dist = self.vae.encode(y).latent_dist
        latent2 = latent_dist.sample()
        o2 = self.vae.decode(latent2)
        return o1, latent1, proj1, o2.sample, latent2, latent_dist

class Projector(nn.Module):
    def __init__(self, in_channels, out_channels, hidden_channels):
        super(Projector, self).__init__()

        # self.mlp = nn.Sequential(
        #     nn.Upsample(scale_factor=2, mode='bicubic', align_corners=True),
        #     nn.Conv2d(in_channels, hidden_channels, kernel_size=3, stride=1, padding=1),
        #     nn.SiLU(),
        #     nn.BatchNorm2d(hidden_channels),
        #     nn.Conv2d(hidden_channels, hidden_channels // 8, kernel_size=3, stride=1, padding=1),
        #     nn.SiLU(),
        #     nn.BatchNorm2d(hidden_channels // 8),
        #     nn.Conv2d(hidden_channels // 8, out_channels, kernel_size=3, stride=1, padding=1),
        # )

        self.mlp = nn.Sequential(
            # nn.Upsample(size=(37, 37), mode='bicubic', align_corners=True),
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, stride=1, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, stride=1, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden_channels, out_channels, kernel_size=3, stride=1, padding=1),
        )

        self._initialize_mlp_weights()

    def forward(self, x):
        proj = self.mlp(x)
        return proj
    
    def _initialize_mlp_weights(self):
        for m in self.mlp.modules():
            if isinstance(m, nn.Conv2d):
                # Kaiming 正态初始化
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

class FedRefe(FederatedModel):
    NAME = 'fedrefe'
    COMPATIBILITY = ['homogeneity']

    def __init__(self, nets_list, args):
        super(FedRefe, self).__init__(nets_list, args)

    def ini(self):
        self.global_net = copy.deepcopy(self.nets_list[0])
        global_w = self.nets_list[0].state_dict()
        for _, net in enumerate(self.nets_list):
            net.load_state_dict(global_w)
        
        self.projs_list = [Projector(256, 768, 1024) for _ in range(len(self.nets_list))]
        self.global_projector = copy.deepcopy(self.projs_list[0])
        self.global_projector = self.global_projector.to(self.device)
        global_proj_w = self.global_projector.state_dict()
        for _, projector in enumerate(self.projs_list):
            projector.load_state_dict(global_proj_w)
        self.proj_deltas_list = [copy.deepcopy(global_proj_w) for _ in range(len(self.projs_list))]

        # self.ref = AutoencoderKL.from_pretrained('stabilityai/sdxl-vae')

        self.ref = AutoModel.from_pretrained('facebook/dinov2-base')

    def loc_update(self, priloader_list, test_loaders, evaluator):
        total_clients = list(range(self.args.parti_num))
        online_clients = self.rng.choice(
            total_clients, self.online_num, replace=False).tolist()
        self.online_clients = online_clients
        for i in online_clients:
            self._train_net(i, self.nets_list[i], self.ref, self.projs_list[i], priloader_list[i])


        self.aggregate_nets(None)
        self.aggregate_nets(global_net=self.global_projector, nets_list=self.projs_list)

        return None

    def _train_net(self, index, net: nn.Module, ref:nn.Module, projector:nn.Module, train_loader:torch.utils.data.DataLoader):
        net = net.to(self.device)
        net.train()

        global_net = self.global_net.to(self.device)
        global_net.eval()
        
        projector = projector.to(self.device)
        projector.train()

        ref = ref.to(self.device)
        ref.eval()

        feat_list = []
        hooks = [
            net.Up_conv4.register_forward_hook(self.make_hook_fn(feat_list)),
            # ref.decoder.up_blocks[0].register_forward_hook(self.make_hook_fn(feat_list)),
            # ref.decoder.mid_block.register_forward_hook(self.make_hook_fn(feat_list)),
            # ref.encoder.down_blocks[1].register_forward_hook(self.make_hook_fn(feat_list)),
        ]
        
        optimizer = optim.AdamW([
                {'params': net.parameters()},
                {'params': projector.parameters(), 'lr': self.local_lr}
                ], lr=self.local_lr, eps=1e-8, weight_decay=1e-5)
        
        criterion = {'task': nn.CrossEntropyLoss(), 'auxiliary': nn.MSELoss()}
        iterator = tqdm(range(self.local_epoch))

        for it in iterator:
            for batch_idx, (images, masks) in enumerate(train_loader):
                images = images.to(self.device)
                masks = masks.to(self.device)
                outputs = net(images)
                latents = feat_list.pop()
                proj_latents = projector(latents)
                with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16):
                    # ref_images = masks.unsqueeze(1).expand(-1, 3, -1, -1).float()
                    # ref_latent_rep = ref.encode(ref_images*2-1).latent_dist.sample()
                    # _ = ref.decode(ref_latent_rep)
                    # # ref_latents = ref_latent_rep.float()
                    # ref_latents = feat_list.pop()
                    # ref_latents = ref_latents.float()
                    
                    ref_masks = masks.unsqueeze(1).expand(-1, 3, -1, -1)  # 扩展维度以匹配输出形状
                    ref_masks = F.interpolate(ref_masks.float(), size=ref.config.image_size, mode='bicubic', align_corners=True).float()  # 缩放mask到对应的大小
                    ref_masks = ref_masks - torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
                    ref_masks = ref_masks / torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)
                    ref_outputs = ref(ref_masks)
                    ref_masks_latents = ref_outputs.last_hidden_state[:, 1:].clone()  # 获取最后一个隐藏状态
                    ref_masks_latents = ref_masks_latents.unflatten(1, (ref.config.image_size // 14, ref.config.image_size // 14)).permute(0, 3, 1, 2)  # 调整形状为 (batch_size, height, width, hidden_size)
                    ref_latents = ref_masks_latents.float()
                    ref_latents = F.interpolate(ref_latents, size=proj_latents.shape[2:], mode='bicubic', align_corners=True)  # 缩放mask到对应的大小

                loss_task = criterion['task'](outputs, masks)
                loss_auxiliary = 0.5 * criterion['auxiliary'](proj_latents, ref_latents)
                loss = loss_task + loss_auxiliary

                optimizer.zero_grad()
                loss.backward()
                iterator.desc = f'Local Participant {index} loss = {loss:.3f}'
                optimizer.step()

        for hook in hooks:
            hook.remove()

    def make_hook_fn(self, feat_list, mode='out'):
        def hook_fn(module, input, output):
            if mode == 'in':
                feat_list.append(input)
            elif mode == 'out':
                feat_list.append(output)
        return hook_fn

    def _test_net(self, index, net, test_loader, evaluator):
        net = net.to(self.device)
        net.eval()
        criterion = nn.CrossEntropyLoss()
        criterion.to(self.device)
        preds = []
        with torch.no_grad():
            for batch_idx, (images, masks) in enumerate(test_loader):
                images = images.to(self.device)
                masks = masks.to(self.device)
                outputs = net(images)
                loss = criterion(outputs, masks)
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
        metric = {k: round(float(v), 3) for k, v in metric.items()}
        print(f'Local Participant {index} on {test_loader.dataset.data_name} evaluation result is\n{metric}')


    def global_evaluate(self, test_dls, evaluator, rtn_pred=False):
        net = self.global_net.to(self.device)
        status = net.training
        net.eval()
        metrics = []
        collect_preds = {}
        for j, dl in enumerate(test_dls):
            preds = []
            for batch_idx, (images, masks) in enumerate(dl):
                with torch.no_grad():
                    images, masks = images.to(self.device), masks.to(self.device)
                    outputs = net(images)
                    outputs = torch.softmax(outputs, dim=1)
                    outputs = outputs[:, 1].data.cpu().numpy()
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