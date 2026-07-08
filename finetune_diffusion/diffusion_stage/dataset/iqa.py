from typing import Sequence, Dict, Union
import math
import time

import numpy as np
import cv2
from PIL import Image
from scipy.ndimage import rotate
import torch.utils.data as data

from utils.file import load_file_list
from utils.image import center_crop_arr, augment, random_crop_arr
from utils.degradation import (
    random_mixed_kernels, random_add_gaussian_noise, random_add_jpg_compression
)

import json
import random
import os

class IQADataset(data.Dataset):
    
    def __init__(
        self,
        file_list: str,
        out_size: int,
        crop_type: str,
        use_hflip: bool,
        blur_kernel_size: int,
        kernel_list: Sequence[str],
        kernel_prob: Sequence[float],
        blur_sigma: Sequence[float],
        downsample_range: Sequence[float],
        noise_range: Sequence[float],
        jpeg_range: Sequence[int]
    ) -> "IQADataset":
        super(IQADataset, self).__init__()
        self.file_list = file_list      
        
        if 'gfiqa' in file_list:
            with open(self.file_list, 'r') as json_file:
                json_data = json.load(json_file)
                
            self.paths = json_data['File_name']
            self.scores = json_data['Score_list']
            self.captions = json_data['Caption_list']
            print('Training with GFIQA! Load image information from {}'.format(file_list))
            self.gfiqa = True
            self.general = False
       
        elif 'vqa' in file_list:
            with open(self.file_list, 'r') as json_file:
                json_data = json.load(json_file)
                
            self.paths = json_data['File_name']
            self.scores = json_data['Score_list']

            print('Training with VQA dataset! Load image information from {}'.format(file_list))
            self.gfiqa = True
            self.general = False
            
        else:            
            try: 
                with open(self.file_list, 'r') as json_file:
                    json_data = json.load(json_file)
                    
                # try:
                self.paths = json_data['Img_path']
                self.captions = json_data['Caption_list']
                # except:
                #     self.paths = json_data['File_name']
                    
                print('Training with general images! Load image information from {}'.format(file_list))
                self.gfiqa = False   
                self.general = True             
            
            except:
                self.file_list = file_list
                self.paths = load_file_list(file_list)
                print('Training with FFHQ! Load image information from {}'.format(file_list))
                self.gfiqa = False
                self.general = False
        
        
        # self.paths = load_file_list(file_list)
        self.out_size = out_size
        self.crop_type = crop_type
        assert self.crop_type in ["none", "center", "random"]
        self.use_hflip = use_hflip
        # degradation configurations
        self.blur_kernel_size = blur_kernel_size
        self.kernel_list = kernel_list
        self.kernel_prob = kernel_prob
        self.blur_sigma = blur_sigma
        self.downsample_range = downsample_range
        self.noise_range = noise_range
        self.jpeg_range = jpeg_range
        
        if 'train' in self.file_list:
            print('Number of training images: {}'.format(len(self.paths)))

        else: 
            print('Number of validation images: {}'.format(len(self.paths)))
  
        # '''
        ### For debugging purpose ###
        # index = 0
        # if self.gfiqa and not 'vqa' in self.file_list:
        #     gt_score = self.scores[index]
        #     gt_path = os.path.join('/'.join(self.file_list.split('/')[:-1]), 'images', self.paths[index])
        
        # elif 'vqa' in self.file_list: 
        #     gt_score = self.scores[index]
        #     gt_path = os.path.join('/'.join(self.file_list.split('/')[:-2]), self.paths[index])           
            
        # else: 
        #     if self.general:
        #         root_dir = '/'.join(self.file_list.split('/')[:-1])
        #         # root_dir = '/home/ubuntu/jimmyiqa4/general_dataset/LIVE/iqa_dataset/images'
        #         gt_path = os.path.join(root_dir, self.paths[index])            
        #     else:
        #         gt_path = self.paths[index]
        #     gt_score = 0
     
        # success = False
        # for _ in range(3):
        #     try:
        #         pil_img = Image.open(gt_path).convert("RGB")
        #         success = True
        #         break
        #     except:
        #         time.sleep(1)
        # assert success, f"failed to load image {gt_path}"

        # pil_img_gt = np.array(pil_img)
        # img_gt = (pil_img_gt[..., ::-1] / 255.0).astype(np.float32)
        
        # # random horizontal flip
        # img_gt = augment(img_gt, hflip=self.use_hflip, rotation=False, return_status=False)
        # # TODO 0316: add cropping
        
        # if not 'vqa' in self.file_list:
        #     try:
        #         img_gt = self.random_crop(img_gt)
            
        #     except:
        #         img_gt = cv2.resize(img_gt, (512, 512))
        #         img_gt = self.random_crop(img_gt)
        
        # else: 
        #     if self.crop_type == 'center':
        #         try:
        #             img_gt = center_crop_arr(pil_img, 512)
                
        #         except: 
        #             img_gt = cv2.resize(img_gt, (512, 512))
            
        #     else: 
        #         img_gt = cv2.resize(img_gt, (512, 512))
                    
        
        # threshold = 0.5
        # if(random.random() < threshold) and not self.gfiqa:
        #     h, w, _ = img_gt.shape
        #     # ------------------------ generate lq image ------------------------ #
        #     # blur
        #     kernel = random_mixed_kernels(
        #         self.kernel_list,
        #         self.kernel_prob,
        #         self.blur_kernel_size,
        #         self.blur_sigma,
        #         self.blur_sigma,
        #         [-math.pi, math.pi],
        #         noise_range=None
        #     )
        #     img_lq = cv2.filter2D(img_gt, -1, kernel)
        #     # downsample
        #     scale = np.random.uniform(self.downsample_range[0], self.downsample_range[1])
        #     img_lq = cv2.resize(img_lq, (int(w // scale), int(h // scale)), interpolation=cv2.INTER_LINEAR)
        #     # noise
        #     if self.noise_range is not None:
        #         img_lq = random_add_gaussian_noise(img_lq, self.noise_range)
        #     # jpeg compression
        #     if self.jpeg_range is not None:
        #         img_lq = random_add_jpg_compression(img_lq, self.jpeg_range)
            
        #     # resize to original size
        #     img_lq = cv2.resize(img_lq, (w, h), interpolation=cv2.INTER_LINEAR)
        #     img_gt = img_lq # target becomes low-quality image
        
        # else:
        #     img_lq = img_gt # learn to identity-mapping clear images
        
        # # TODO 0316: add augmentation
        # img_lq, img_gt = self.random_flip(img_lq, img_gt)
        # # img_lq, img_gt = self.random_rotation(img_lq, img_gt)
        
        # # lq = (img_lq*255.).astype(np.uint8)
        # # cv2.imwrite('test_lq.jpg', lq)
        
        # # gt = (img_gt*255.).astype(np.uint8)
        # # cv2.imwrite('test_gt.jpg', gt)
        
            
        # # BGR to RGB, [-1, 1]
        # target = (img_gt[..., ::-1] * 2 - 1).astype(np.float32)
        # # target = (img_gt[..., ::-1]).astype(np.float32)
        # # # BGR to RGB, [0, 1]
        # source = img_lq[..., ::-1].astype(np.float32)
        # try:
        #     caption = self.captions[index]
        
        # except:
        #     caption = ""

    def random_crop(self, d_img, crop_size=512):
        h, w, c = d_img.shape
        top = np.random.randint(0, h - crop_size)
        left = np.random.randint(0, w - crop_size)
        d_img_org = self.crop_image(top, left, crop_size, img=d_img)
        return d_img_org

    def crop_image(self, top, left, patch_size, img=None):
        tmp_img = img[top:top + patch_size, left:left + patch_size, :]
        return tmp_img

    def random_flip(self, img_lq, img_gt, threshold=0.5):
        if random.random() > threshold:
            img_lq = np.fliplr(img_lq).copy()
            img_gt = np.fliplr(img_gt).copy()
        
        return img_lq, img_gt

    def random_rotation(self, img_lq, img_gt, threshold=0.5):
        if random.random() > threshold:
            rotation_angle = np.random.uniform(1, 91)            
            img_lq_rotated = rotate(img_lq, rotation_angle, reshape=False)            
            img_gt_rotated = rotate(img_gt, rotation_angle, reshape=False)
            
        else:
            img_lq_rotated = img_lq           
            img_gt_rotated = img_gt


        # if random.random() > threshold:
        #     p = np.array([0.33, 0.33, 0.34])
        #     idx = np.random.choice([1, 2, 3], p=p.ravel())
        #     img_lq = np.rot90(img_lq, idx, axes=(0, 1)).copy()
        #     img_gt = np.rot90(img_gt, idx, axes=(0, 1)).copy()
        
        return img_lq_rotated, img_gt_rotated

    def __getitem__(self, index: int) -> Dict[str, Union[np.ndarray, str]]:
        if self.gfiqa and not 'vqa' in self.file_list:
            gt_score = self.scores[index]
            gt_path = os.path.join('/'.join(self.file_list.split('/')[:-1]), 'images', self.paths[index])
        
        elif 'vqa' in self.file_list: 
            gt_score = self.scores[index]
            gt_path = os.path.join('/'.join(self.file_list.split('/')[:-2]), self.paths[index])           
            
        else: 
            if self.general:
                root_dir = '/'.join(self.file_list.split('/')[:-1])
                # root_dir = '/home/ubuntu/jimmyiqa4/general_dataset/LIVE/iqa_dataset/images'
                gt_path = os.path.join(root_dir, self.paths[index])            
            else:
                gt_path = self.paths[index]
            gt_score = 0
     
        success = False
        for _ in range(3):
            try:
                pil_img = Image.open(gt_path).convert("RGB")
                success = True
                break
            except:
                time.sleep(1)
        assert success, f"failed to load image {gt_path}"

        pil_img_gt = np.array(pil_img)
        img_gt = (pil_img_gt[..., ::-1] / 255.0).astype(np.float32)
        
        # random horizontal flip
        img_gt = augment(img_gt, hflip=self.use_hflip, rotation=False, return_status=False)
        # TODO 0316: add cropping
        
        if not 'vqa' in self.file_list:
            h, w = img_gt.shape[:2]
            # Only random-crop when the image is strictly larger than out_size;
            # otherwise just resize to out_size (avoids random_crop on >=out_size
            # images, which would otherwise crash on randint(0, 0)).
            if h > self.out_size and w > self.out_size:
                img_gt = self.random_crop(img_gt, crop_size=self.out_size)
            else:
                img_gt = cv2.resize(img_gt, (self.out_size, self.out_size))
        
        else: 
            if self.crop_type == 'center':
                # print('Center crop !!!')
                try:
                    img_gt = center_crop_arr(pil_img, 512)
                    img_gt = (img_gt[..., ::-1] / 255.0).astype(np.float32)
                    # print('Success !')
                
                except: 
                    img_gt = cv2.resize(img_gt, (512, 512))
                    # print('Fail !')
            
            else: 
                img_gt = cv2.resize(img_gt, (512, 512))
                    
        
        threshold = 0.5
        if(random.random() < threshold) and not self.gfiqa:
            h, w, _ = img_gt.shape
            # ------------------------ generate lq image ------------------------ #
            # blur
            kernel = random_mixed_kernels(
                self.kernel_list,
                self.kernel_prob,
                self.blur_kernel_size,
                self.blur_sigma,
                self.blur_sigma,
                [-math.pi, math.pi],
                noise_range=None
            )
            img_lq = cv2.filter2D(img_gt, -1, kernel)
            # downsample
            scale = np.random.uniform(self.downsample_range[0], self.downsample_range[1])
            img_lq = cv2.resize(img_lq, (int(w // scale), int(h // scale)), interpolation=cv2.INTER_LINEAR)
            # noise
            if self.noise_range is not None:
                img_lq = random_add_gaussian_noise(img_lq, self.noise_range)
            # jpeg compression
            if self.jpeg_range is not None:
                img_lq = random_add_jpg_compression(img_lq, self.jpeg_range)
            
            # resize to original size
            img_lq = cv2.resize(img_lq, (w, h), interpolation=cv2.INTER_LINEAR)
            img_gt = img_lq # target becomes low-quality image
        
        else:
            img_lq = img_gt # learn to identity-mapping clear images
        
        # TODO 0316: add augmentation
        img_lq, img_gt = self.random_flip(img_lq, img_gt)
        # img_lq, img_gt = self.random_rotation(img_lq, img_gt)
        
        # lq = (img_lq*255.).astype(np.uint8)
        # cv2.imwrite('test_lq.jpg', lq)
        
        # gt = (img_gt*255.).astype(np.uint8)
        # cv2.imwrite('test_gt.jpg', gt)
        
            
        # BGR to RGB, [-1, 1]
        target = (img_gt[..., ::-1] * 2 - 1).astype(np.float32)
        # target = (img_gt[..., ::-1]).astype(np.float32)
        # # BGR to RGB, [0, 1]
        source = img_lq[..., ::-1].astype(np.float32)
        try:
            caption = self.captions[index]
        
        except:
            caption = ""

        # return dict(target=gt_score, txt="", input=target)
        # return dict(jpg=target, txt="", hint=source)
        return dict(jpg=target, txt=caption, hint=source, score=gt_score)
        
    def __len__(self) -> int:
        # return 30
        return len(self.paths)