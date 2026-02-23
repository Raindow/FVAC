import albumentations as A
import cv2
import json
import numpy as np
import torch
import torch.utils.data as data

from PIL import Image
from typing import Tuple

from backbone.Unet import U_Net
from datasets.utils.federated_dataset import FederatedDataset
from utils.conf import data_path_file


class VesselTrain(data.Dataset):
    def __init__(self, data_path_file, transform=None, lower_limit_length=800, data_name=None) -> None:
        super().__init__()
        self.data_path_file = data_path_file
        with open(data_path_file, 'r') as file_to_read:
            data_paths = json.load(file_to_read)
        self.data_paths = data_paths
        self.transform = transform
        self._real_length = len(self.data_paths['img'])
        self.repeat = np.maximum(np.ceil(lower_limit_length / self._real_length), 1)
        self._length = int(np.maximum(self._real_length, self.repeat * self._real_length))
        self.data_name = data_name

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, index):
        i = index % self._real_length
        img = Image.open(self.data_paths['img'][i]).convert('RGB')
        mask = Image.open(self.data_paths['mask'][i]).convert('RGB')
        img = np.array(img)
        mask = np.array(mask)
        if self.transform is not None:
            transformed = self.transform(image=img, mask=mask)
            img = transformed['image']
            mask = transformed['mask']
        img = img / 255.0
        mask = mask if mask.max() == 1 else mask / 255
        img = torch.from_numpy(img.transpose(2, 0, 1)).float()
        mask = torch.from_numpy(mask[..., 0]).long()
        return img, mask

class VesselTest(data.Dataset):
    def __init__(self, data_path_file, patch_h, patch_w, stride_h, stride_w, transform=None, data_name=None) -> None:
        super().__init__()
        self.data_path_file = data_path_file
        with open(data_path_file, 'r') as file_to_read:
            data_paths = json.load(file_to_read)
        self.data_paths = data_paths
        self.data = self.load_data(data_paths)
        self.height = self.data['img'].shape[1]
        self.width = self.data['img'].shape[2]
        self.data['img'] = transform(images=[img for img in self.data['img']])['images']
        self.data['img'] = np.stack(self.data['img'], axis=0)
        self.patch_h = patch_h
        self.patch_w = patch_w
        self.stride_h = stride_h
        self.stride_w = stride_w
        self.patches_imgs, self.padded_height, self.padded_width, self.patches_gts, self.N_patches_each = self.get_overlap_data()
        self.transform = transform
        self._length = len(self.patches_imgs)
        self.data_name = data_name

    def __len__(self):
        return self._length

    def __getitem__(self, i):
        img = self.patches_imgs[i]
        mask = self.patches_gts[i]
        transformed = self.transform(image=img, mask=mask)
        img, mask = transformed['image'], transformed['mask']
        img = img / 255.
        mask = mask
        img = torch.from_numpy(img.transpose(2, 0, 1)).float()
        mask = torch.from_numpy(mask[..., 0]).long()
        return img, mask

    def load_data(self, data_paths):
        total_data = {}
        for k, v in data_paths.items():
            item = []
            for p in v:
                data = np.asarray(Image.open(p).convert('RGB'))
                item.append(data)
            item = np.stack(item, axis=0)
            total_data[k] = item

        if 'fov' in total_data.keys():
            assert (np.min(total_data['fov']) == 0
                    and
                    (np.max(total_data['fov']) == 255
                    or
                    np.max(total_data['fov']) == 1))
            if np.max(total_data['fov']) == 255:
                print(
                    "\033[0;31m Binary fov is scaled to between 0 and 1 \033[0m")
                total_data['fov'] = (total_data['fov'] / 255).astype(np.uint8)

        if 'mask' in total_data.keys():
            assert ((np.min(total_data['mask']) == 0
                    and
                    (np.max(total_data['mask']) == 255
                    or
                    np.max(total_data['mask']) == 1)))
            if np.max(total_data['mask']) == 255:
                print(
                    "\033[0;31m Binary groundtruth is scaled to between 0 and 1 \033[0m")
                total_data['mask'] = (total_data['mask'] / 255).astype(np.uint8)

        for k, v in total_data.items():
            print(f'{k}s pixel range %s-%s;' % (str(np.min(v)), str(np.max(v))))
        print("==================data have loaded======================")
        return total_data

    # =============================for test data==========================================
    # return the extracted patches for testing
    # return the ground truth in its original shape
    def get_overlap_data(self):
        data, patch_height, patch_width, stride_height, stride_width = self.data, self.patch_h, self.patch_w, self.stride_h, self.stride_w
        test_imgs = data['img']
        # extend both images and masks so they can be divided exactly by the patches dimensions
        test_imgs = self.paint_border_overlap(
            test_imgs, patch_height, patch_width, stride_height, stride_width)

        # extract the test patches from the all test images
        patches_imgs_test, N_patches_each = self.extract_ordered_overlap(
            test_imgs, patch_height, patch_width, stride_height, stride_width)

        test_gts = data['mask']
        test_gts = self.paint_border_overlap(
            test_gts, patch_height, patch_width, stride_height, stride_width)
        patches_gts_test, _ = self.extract_ordered_overlap(
            test_gts, patch_height, patch_width, stride_height, stride_width)


        print("test patches shape: {}, value range ({} - {})"
            .format(patches_imgs_test.shape, str(np.min(patches_imgs_test)), str(np.max(patches_imgs_test))))

        return patches_imgs_test, test_imgs.shape[1], test_imgs.shape[2], patches_gts_test, N_patches_each

    # extend both images and masks so they can be divided exactly by the patches dimensions
    def paint_border_overlap(self, full_imgs, patch_h, patch_w, stride_h, stride_w):
        assert (len(full_imgs.shape) == 4)  # 4D arrays
        # check the channel is 1 or 3
        assert (full_imgs.shape[-1] == 1 or full_imgs.shape[-1] == 3)
        img_h = full_imgs.shape[1]  # height of the image
        img_w = full_imgs.shape[2]  # width of the image
        leftover_h = (img_h-patch_h) % stride_h  # leftover on the h dim
        leftover_w = (img_w-patch_w) % stride_w  # leftover on the w dim
        if (leftover_h != 0):  # change dimension of img_h
            print("\nthe side H is not compatible with the selected stride of " + str(stride_h))
            # print("img_h " +str(img_h) + ", patch_h " +str(patch_h) + ", stride_h " +str(stride_h))
            print("(img_h - patch_h) MOD stride_h: " + str(leftover_h))
            print("So the H dim will be padded with additional " +
                str(stride_h - leftover_h) + " pixels")
            tmp_full_imgs = np.zeros(
                (full_imgs.shape[0], img_h+(stride_h-leftover_h), img_w, full_imgs.shape[-1]), dtype=full_imgs.dtype)
            tmp_full_imgs[0:full_imgs.shape[0],
                        0:img_h, 0:img_w,
                        0:full_imgs.shape[-1]] = full_imgs
            full_imgs = tmp_full_imgs
        if (leftover_w != 0):  # change dimension of img_w
            print("the side W is not compatible with the selected stride of " + str(stride_w))
            # print("img_w " +str(img_w) + ", patch_w " +str(patch_w) + ", stride_w " +str(stride_w))
            print("(img_w - patch_w) MOD stride_w: " + str(leftover_w))
            print("So the W dim will be padded with additional " +
                str(stride_w - leftover_w) + " pixels")
            tmp_full_imgs = np.zeros(
                (full_imgs.shape[0], full_imgs.shape[1], img_w+(stride_w - leftover_w), full_imgs.shape[-1]), dtype=full_imgs.dtype)
            tmp_full_imgs[0:full_imgs.shape[0],
                        0:full_imgs.shape[1], 0:img_w,
                        0:full_imgs.shape[-1]] = full_imgs
            full_imgs = tmp_full_imgs
        print("new padded images shape: " + str(full_imgs.shape))
        return full_imgs

    # Extract test image patches in order and overlap
    def extract_ordered_overlap(self, full_imgs, patch_h, patch_w, stride_h, stride_w):
        assert (len(full_imgs.shape) == 4)  # 4D arrays
        # check the channel is 1 or 3
        assert (full_imgs.shape[-1] == 1 or full_imgs.shape[-1] == 3)
        img_h = full_imgs.shape[1]  # height of the full image
        img_w = full_imgs.shape[2]  # width of the full image
        assert ((img_h-patch_h) % stride_h == 0
                and
                (img_w-patch_w) % stride_w == 0)
        # // --> division between integers
        N_patches_img = ((img_h-patch_h)//stride_h+1)*((img_w-patch_w)//stride_w+1)
        N_patches_tot = N_patches_img*full_imgs.shape[0]
        print("Number of patches on h : " + str(((img_h-patch_h)//stride_h+1)))
        print("Number of patches on w : " + str(((img_w-patch_w)//stride_w+1)))
        print("number of patches per image: " + str(N_patches_img) +
            ", totally for testset: " + str(N_patches_tot))

        out_patches_shape = (full_imgs.shape[0],
                            (img_h-patch_h)//stride_h+1,
                            (img_w-patch_w)//stride_w+1,
                            patch_h, patch_w, full_imgs.shape[-1])

        out_patches_strides = (
            full_imgs.strides[0],
            full_imgs.strides[1]*stride_h,
            full_imgs.strides[2]*stride_w,
            full_imgs.strides[1],
            full_imgs.strides[2],
            full_imgs.strides[3]
        )
        patches = np.lib.stride_tricks.as_strided(full_imgs, out_patches_shape, out_patches_strides)
        patches = patches.reshape(N_patches_tot, patch_h, patch_w, full_imgs.shape[-1])

        assert (patches.shape[0] == N_patches_tot)
        return patches, N_patches_img  # array with all the full_imgs divided in patches


    # recompone the prediction result patches to images
    def recompone_overlap(self, preds):
        img_h, img_w, stride_h, stride_w = self.padded_height, self.padded_width, self.stride_h, self.stride_w
        assert (len(preds.shape) == 3)  # 4D arrays
        # assert (preds.shape[1] == 1 or preds.shape[1] == 3)  # check the channel is 1 or 3
        patch_h = preds.shape[1]
        patch_w = preds.shape[2]
        N_patches_h = (img_h-patch_h)//stride_h+1
        N_patches_w = (img_w-patch_w)//stride_w+1
        N_patches_img = N_patches_h * N_patches_w
        assert (preds.shape[0] % N_patches_img == 0)
        N_full_imgs = preds.shape[0]//N_patches_img
        # TODO 修改的 暂时注释一下
        # print("There are " + str(N_full_imgs) + " images in Testset")
        full_prob = np.zeros((N_full_imgs, img_h, img_w))
        full_sum = np.zeros((N_full_imgs, img_h, img_w))

        k = 0  # iterator over all the patches
        for i in range(N_full_imgs):
            for h in range((img_h-patch_h)//stride_h+1):
                for w in range((img_w-patch_w)//stride_w+1):
                    # Accumulate predicted values
                    full_prob[i, h*stride_h:(h*stride_h)+patch_h,
                            w*stride_w:(w*stride_w)+patch_w] += preds[k]
                    # Accumulate the number of predictions
                    full_sum[i, h*stride_h:(h*stride_h)+patch_h,
                            w*stride_w:(w*stride_w)+patch_w] += 1
                    k += 1
        assert (k == preds.shape[0])
        assert (np.min(full_sum) >= 1.0)
        final_avg = full_prob/full_sum  # Take the average
        # print(final_avg.shape)
        assert (np.max(final_avg) <= 1.0)  # max value for a pixel is 1.0
        assert (np.min(final_avg) >= 0.0)  # min value for a pixel is 0.0

        final_avg = final_avg[:, :self.height, :self.width]
        final_avg = self.pred_only_in_FOV(final_avg)

        return final_avg

    def pred_only_in_FOV(self, data_imgs):

        if 'fov' not in self.data.keys():
            return data_imgs
        FOVs = self.data['fov'][..., 0]

        assert len(data_imgs.shape) == 3

        data_imgs = data_imgs * FOVs.astype(np.bool_)

        return data_imgs


class FedLeaVessel(FederatedDataset):
    NAME = 'fl_vessel'
    SETTING = 'domain_skew'

    DOMAINS_LIST = ['drive', 'chasedb1', 'stare']
    percent_dict = {'drive': 0.1, 'chasedb1': 0.1, 'stare': 0.1}

    # DOMAINS_LIST = ['rose-1_svc', 'rose-1_svc-dvc', 'octa_500_3mm', 'octa_500_6mm']
    # percent_dict = {'rose-1_svc': 0.1, 'rose-1_svc-dvc': 0.1, 'octa_500_3mm': 0.1, 'octa_500_6mm': 0.1}


    N_SAMPLES_PER_Class = None
    N_CLASS = 2

    def get_data_loaders(self, selected_domain_list=None):

        # using_list = self.DOMAINS_LIST if selected_domain_list == [] else selected_domain_list
        using_list = self.DOMAINS_LIST if selected_domain_list is None else selected_domain_list

        default_train_transform = A.Compose([
            A.CLAHE(p=1),
            A.ColorJitter(hue=(-0.05, 0.05)),
            A.RandomGamma(),
            A.RandomSizedCrop(min_max_height=(224, 288), size=(self.args.train_patch_h, self.args.train_patch_w), interpolation=cv2.INTER_LANCZOS4),
            A.D4(),
        ])

        default_test_transform = A.Compose([
            A.CLAHE(p=1),
        ])

        self.DEFAULT_TRAIN_TRANSFORM = default_train_transform
        self.DEFAULT_TEST_TRANSFORM = default_test_transform


        train_datasets = [VesselTrain(data_path_file(domain, 'train'), transform=default_train_transform, data_name=domain) for domain in using_list]
        patch_h, patch_w, stride_h, stride_w = self.args.test_patch_h, self.args.test_patch_w, self.args.test_stride_h, self.args.test_stride_w
        test_datasets = [VesselTest(data_path_file(domain, 'test'), patch_h, patch_w, stride_h, stride_w, transform=default_test_transform, data_name=domain) for domain in self.DOMAINS_LIST]

        # 临时使用
        # test_datasets = [VesselTest(data_path_file(domain, 'test'), patch_h, patch_w, stride_h, stride_w, transform=default_test_transform, data_name=domain) for domain in using_list]


        traindls, testdls = self.partition_domain_skew_loaders(train_datasets, test_datasets)

        return traindls, testdls


    def partition_domain_skew_loaders(self, train_datasets, test_datasets):
        ini_len_dict = {}
        not_used_index_dict = {}
        for train_dataset in train_datasets:
            name = train_dataset.data_name
            not_used_index_dict.setdefault(name, np.arange(train_dataset._real_length))
            ini_len_dict.setdefault(name, train_dataset._real_length)

        for train_dataset in train_datasets:
            name = train_dataset.data_name
            idxs = np.random.permutation(not_used_index_dict[name])
            percent = self.percent_dict[name]

            selected_base_idx = idxs[0:int(percent * ini_len_dict[name])]
            not_used_index_dict[name] = idxs[int(percent * ini_len_dict[name]):]

            resampled_idx = np.arange(len(train_dataset))
            select_mask = ((resampled_idx % train_dataset._real_length)[:, None] == selected_base_idx[None, :]).any(axis=-1)
            selected_idx = resampled_idx[select_mask]
            train_sampler = data.SubsetRandomSampler(selected_idx)
            train_loader = data.DataLoader(
                train_dataset,
                batch_size=self.args.local_train_bs,
                sampler=train_sampler,
                num_workers=2,
            )
            self.train_loaders.append(train_loader)

        for test_dataset in test_datasets:
            name = test_dataset.data_name
            test_loader = data.DataLoader(
                test_dataset,
                batch_size=self.args.local_test_bs,
                shuffle=False,
                num_workers=16,
            )
            self.test_loaders.append(test_loader)

        return self.train_loaders, self.test_loaders


    @staticmethod
    def get_backbone(parti_num, names_list=None):
        nets_dict = {'unet': U_Net}
        nets_list = []
        if names_list == None:
            for j in range(parti_num):
                nets_list.append(U_Net(out_channel=FedLeaVessel.N_CLASS))
        else:
            for j in range(parti_num):
                net_name = names_list[j]
                nets_list.append(nets_dict[net_name](FedLeaVessel.N_CLASS))
        return nets_list
