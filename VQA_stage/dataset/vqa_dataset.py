from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms
import torch 

import os
import json
import numpy as np
import random
import cv2

# (Pdb) merged_data.keys()
# dict_keys(['pred_latent_000', 'pred_latent_001', 'pred_latent_002', 'pred_latent_003', 'pred_latent_004', 'pred_latent_005', 
# 'pred_latent_006', 'pred_latent_007', 'pred_latent_008', 'pred_latent_009', 'input_latent_000', 
# 'input_latent_001', 'input_latent_002', 'input_latent_003', 'input_latent_004', 'input_latent_005', 
# 'input_latent_006', 'input_latent_007', 'input_latent_008', 'input_latent_009', 'input_unet_000_000', 
# 'input_unet_000_001', 'input_unet_001_000', 'input_unet_001_001', 'input_unet_002_000', 'input_unet_002_001', 
# 'input_unet_003_000', 'input_unet_003_001', 'input_unet_004_000', 'input_unet_004_001', 'input_unet_005_000', 
# 'input_unet_005_001', 'input_unet_006_000', 'input_unet_006_001', 'input_unet_007_000', 'input_unet_007_001', 
# 'input_unet_008_000', 'input_unet_008_001', 'input_unet_009_000', 'input_unet_009_001', 'output_unet_000_000', 'output_unet_000_001', 
# 'output_unet_001_000', 'output_unet_001_001', 'output_unet_002_000', 'output_unet_002_001', 'output_unet_003_000', 'output_unet_003_001', 
# 'output_unet_004_000', 'output_unet_004_001', 'output_unet_005_000', 'output_unet_005_001', 'output_unet_006_000', 'output_unet_006_001', 
# 'output_unet_007_000', 'output_unet_007_001', 'output_unet_008_000', 'output_unet_008_001', 'output_unet_009_000', 'output_unet_009_001', 'cropped_000', 
# 'cropped_001', 'cropped_002', 'cropped_003', 'cropped_004', 'cropped_005', 'cropped_006', 'cropped_007', 'cropped_008', 'cropped_009'])
# (Pdb) merged_data['cropped_009'].shape
# (15, 384, 384, 3)

class VQADataset(Dataset):
    def __init__(self, config, feat_root, label_root, mode='train', transform=None, test_only=False):
        self.test_only = test_only
        self.transform = transform
        self.mode = mode
        self.config = config

        self.feat_content_root = os.path.join(feat_root, 'feat_content')
        self.feat_degradation_root = os.path.join(feat_root, 'feat_degradation')

        self.label_root = os.path.join(label_root, mode+'.json')
        # frames live alongside the merged/ feature dir (one level up from feat_root).
        # os.path.dirname handles a trailing slash on feat_root correctly.
        self.image_root = os.path.join(os.path.dirname(os.path.normpath(feat_root)), 'frames')
                
        with open(self.label_root, 'r') as file:
            label_file = json.load(file)
 
        self.file_list = label_file['Video_list']
        self.score_list = label_file['Score_list']

        print('Number of samples in {} set: {}'.format(mode, len(self.file_list)))
 
        assert len(self.file_list) == len(self.score_list)
         
    def __len__(self):
        return len(self.file_list)

    def get_im(self, im_path):
        image = cv2.imread(im_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  
        image = cv2.resize(image, (self.config.img_size, self.config.img_size))
        image = torch.tensor(image, dtype=torch.float32)
        image /= 255.0
        image = torch.permute(image, (2, 0, 1))
        
        return image
    
    def __getitem__(self, idx):  
        success = False

        try:
            video_name = self.file_list[idx].split('.')[0]
            target = self.score_list[idx] 
            all_content_feat = np.load(os.path.join(self.feat_content_root, video_name+'.npz'))
            all_degradation_feat = np.load(os.path.join(self.feat_degradation_root, video_name+'.npz'))
  
        except: # exception handling
            
            while(not success):
                print('error in {}'.format(video_name))
                idx = random.randint(0, len(self.file_list))
                    
                try:
                    video_name = self.file_list[idx].split('.')[0]
                    target = self.score_list[idx] 
                    all_content_feat = np.load(os.path.join(self.feat_content_root, video_name+'.npz'))
                    all_degradation_feat = np.load(os.path.join(self.feat_degradation_root, video_name+'.npz'))
                    success = True
                    break
                
                except:                     
                    success = False  
                    
        target = 0.01*target if target > 1 else target # some labels are between 0~100, while the others are between 0~1
        final_im = video_name # placeholder

        # Feature npz files are named with ".0" stripped (split('.')[0]), but the frame
        # image files keep the full stem (e.g. "..._t_20.0_000.jpg"), so look frames up
        # by the label name with only the file extension removed.
        frame_name = self.file_list[idx].rsplit('.', 1)[0]

        ext_list = ['jpg', 'png', 'PNG', 'bmp', 'BMP']
        num_frames = 15
        all_im_path = []

        for ext in ext_list:
            for frame_id in range(num_frames):
                test_path = os.path.join(self.image_root, frame_name + '_{}.'.format(str(frame_id).zfill(3)) + ext)
                if os.path.isfile(test_path):
                    all_im_path.append(test_path)
            
            if len(all_im_path) == num_frames:
                break 

            elif 0 < len(all_im_path) < num_frames: # handle exception
                num_duplicates = num_frames - len(all_im_path)
                all_im_path.extend([all_im_path[-1]] * num_duplicates)
            
            else: # test other ext
                pass
                    
        all_im = []        
        for image_path in all_im_path:
            img = self.get_im(image_path)
            all_im.append(img)
        
        if len(all_im) == 0:
            print('ERROR!', video_name)
            breakpoint()
        
        else: 
            final_im = torch.stack(all_im)            
        
        num_aug = self.config.num_patch # number of cropped patches
        num_scale = 2

        if self.config.test_only is None: # randomly choose feature of cropped patch as degradation feature
            aug_idx =  random.randint(0, num_aug-1)            
            aug_idx =  str(aug_idx).zfill(3)
            
            final_degradation_feat = {key: [] for key in all_content_feat.files}
            for key in final_degradation_feat:
                if len((key.split('_'))) > 2:
                    roi = '_'.join(key.split('_')[:-1]) + '_' + aug_idx + '_' + key.split('_')[-1]
                
                else:
                    roi = key + '_' + aug_idx
                
                feat = all_degradation_feat[roi]
                final_degradation_feat[key] = feat

            cropped_im = all_degradation_feat['cropped_'+aug_idx]

            output_dict = {'File_name': video_name,
                        'Score': target,
                        'Content_feat': all_content_feat,
                        'Degradation_feat': final_degradation_feat,
                        'Image': final_im,     
                        'Cropped_im': cropped_im                         
                        }
        
            return output_dict
        
        else: 
            all_output_dict = [] 
            for idx in range(num_aug):                      
                aug_idx =  str(idx).zfill(3)
                final_degradation_feat = {key: [] for key in all_content_feat.files}
                
                for key in final_degradation_feat:
                    if len((key.split('_'))) > 2:
                        roi = '_'.join(key.split('_')[:-1]) + '_' + aug_idx + '_' + key.split('_')[-1]
                    
                    else:
                        roi = key + '_' + aug_idx
                    
                    feat = all_degradation_feat[roi]
                    final_degradation_feat[key] = feat                 

                cropped_im = all_degradation_feat['cropped_'+aug_idx]

                               
                output_dict = {'File_name': video_name,
                    'Score': target,
                    'Content_feat': all_content_feat,
                    'Degradation_feat': final_degradation_feat,
                    'Image': final_im,
                    'Cropped_im': cropped_im                                    
                    }
                
                all_output_dict.append(output_dict)
            
            return all_output_dict
 
