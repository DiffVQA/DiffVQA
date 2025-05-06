import torch
import torch.nn as nn
import torchvision 
import torch.optim as optim

from .components import *
from .mambaComponents import VisionMamba
from transformers import CLIPProcessor, CLIPModel, ViTConfig, ViTModel, ViTFeatureExtractor
import torch.nn.functional as F

from torchvision import models, transforms

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class QualityNet(nn.Module):
    def __init__(self, input_dim, config=None):
        super().__init__()               
        
        if config != None:
            self.config = config

        self.unet_in_first_layer = UnetFirstScaleNet(input_dim=input_dim*2, output_dim=input_dim//80)
        self.unet_out_first_layer = UnetFirstScaleNet(input_dim=input_dim*2, output_dim=input_dim//80)

        self.unet_in_second_layer = UnetSecondScaleNet(input_dim=input_dim*4, output_dim=input_dim//80)
        self.unet_out_second_layer = UnetSecondScaleNet(input_dim=input_dim*4, output_dim=input_dim//80) 
        
        self.unet_in_fusion_layer = UnetFusion(in_channels=input_dim//40)
        self.unet_out_fusion_layer = UnetFusion(in_channels=input_dim//40)
                
        self.diffusion_fusion_layer = DiffFusion(in_channels=input_dim//20)

        self.frame_mambaC_layer = VisionMamba(
                                    img_size=self.config.img_size,
                                    patch_size=16,
                                    channels=3,
                                    num_classes=self.config.mamba_feat_dim,
                                    embed_dim=192, # tiny: 192, small: 384, middle: 576
                                    depth=24, # tiny:24 small:24 middle: 32
                                    num_frames=config.num_frames,
                                    rms_norm=True, 
                                    residual_in_fp32=True, 
                                    fused_add_norm=True
                                )

        self.frame_mambaD_layer = VisionMamba(
                                    img_size=self.config.img_size,
                                    patch_size=16,
                                    channels=3,
                                    num_classes=self.config.mamba_feat_dim,
                                    embed_dim=192, # tiny: 192, small: 384, middle: 576
                                    depth=24, # tiny:24 small:24 middle: 32
                                    num_frames=config.num_frames,
                                    rms_norm=True, 
                                    residual_in_fp32=True, 
                                    fused_add_norm=True
                                )

        self.preprocess_d = nn.Sequential(
            nn.Linear(self.config.num_frames*self.config.mamba_feat_dim, self.config.mamba_feat_dim),
            nn.ReLU(),
            nn.Dropout(config.dropout),
        )      

        self.preprocess_c = nn.Sequential(
            nn.Linear(self.config.num_frames*self.config.mamba_feat_dim, self.config.mamba_feat_dim),
            nn.ReLU()
        )   

        self.score_head = nn.Sequential(
                nn.Linear(self.config.mamba_feat_dim*2, input_dim*1),
                nn.GELU(),
                nn.Dropout(config.dropout),
                nn.Linear(input_dim*1, input_dim//4),
                nn.GELU(),
                nn.Dropout(config.dropout),
                nn.Linear(input_dim//4, input_dim // 8),
                nn.GELU(),
                nn.Dropout(config.dropout),
                nn.Linear(input_dim // 8, config.num_frames),
                nn.Sigmoid()
            )

        self.weight_head = nn.Sequential(
                nn.Linear(self.config.mamba_feat_dim*2, input_dim*1),
                nn.GELU(),
                nn.Dropout(config.dropout),
                nn.Linear(input_dim*1, input_dim//4),
                nn.GELU(),
                nn.Dropout(config.dropout),
                nn.Linear(input_dim//4, input_dim // 8),
                nn.GELU(),
                nn.Dropout(config.dropout),
                nn.Linear(input_dim // 8, config.num_frames),
                nn.Softmax()
            )

    def forward(self, all_degradation_feat, all_content_feat, clip_feat=None, frame_list=None, crop_list=None):

        ''' Degradation Head '''
        pred_latent_d = all_degradation_feat['pred_latent'].cuda()
        input_latent_d = all_degradation_feat['input_latent'].cuda()
        input_unet0_d = all_degradation_feat['input_unet_000'].cuda()
        input_unet1_d = all_degradation_feat['input_unet_001'].cuda()
        output_unet0_d = all_degradation_feat['output_unet_000'].cuda()
        output_unet1_d = all_degradation_feat['output_unet_001'].cuda()
        all_degradation, all_frame_d = [], []
        
        # process frame by frame
        # input_latent_d.shape: [1, 15, 4, 48, 48]
        for i in range(self.config.num_frames): # range=15 num of frames in each video
            cond_feat = input_latent_d[:,i,...] # [1, 4, 48, 48]
            pred_feat = pred_latent_d[:,i,...] # [1, 4, 48, 48]    

            unet_input_first = self.unet_in_first_layer(input_unet0_d[:,i,...]) # [1, 640, 24, 24]->[1, 4, 48, 48]
            unet_input_second = self.unet_in_second_layer(input_unet1_d[:,i,...]) # [1, 1280, 12, 12]->[1, 4, 48, 48]
            
            unet_output_first = self.unet_out_first_layer(output_unet0_d[:,i,...]) # [1, 640, 24, 24]->[1, 4, 48, 48]
            unet_output_second = self.unet_out_second_layer(output_unet1_d[:,i,...]) # [1, 1280, 12, 12]->[1, 4, 48, 48]

            unet_input = torch.cat((unet_input_first, unet_input_second), dim=1) # [1, 4, 48, 48]->[1, 8, 48, 48]
            unet_output = torch.cat((unet_output_first, unet_output_second), dim=1) # [1, 4, 48, 48]->[1, 8, 48, 48]
            
            unet_input = self.unet_in_fusion_layer(unet_input) # [1, 8, 48, 48]->[1, 4, 48, 48]
            unet_output = self.unet_out_fusion_layer(unet_output) # [1, 8, 48, 48]->[1, 4, 48, 48]
            
            diff_feat = torch.cat((cond_feat, pred_feat, unet_input, unet_output), dim=1) # [1, 4, 48, 48]->[1, 16, 48, 48]
            diff_feat = self.diffusion_fusion_layer(diff_feat) # [1, 16, 48, 48]->[1, 8, 24, 24]

            all_degradation.append(diff_feat)           
            cropped_frame = crop_list[:, i].cuda().to(torch.float32)

            cropped_frame = torch.permute(cropped_frame, (0, 3, 1, 2)) if (cropped_frame.shape[1] == cropped_frame.shape[2]) else cropped_frame
            cropped_frame = F.interpolate(cropped_frame, size=(self.config.img_size, self.config.img_size), mode='bilinear', align_corners=False)
            all_frame_d.append(cropped_frame)

        final_feat_d = []
        for i, feat_d in enumerate(all_degradation):
            temporal_feat = feat_d-feat_d if i==len(all_degradation)-1 else all_degradation[i+1]-feat_d
            final_feat_d.append(torch.cat((feat_d, temporal_feat), dim=1))

        hidden_degradation = torch.stack(final_feat_d, dim=2)
        hidden_degradation = hidden_degradation.view(hidden_degradation.shape[0], -1)
        hidden_degradation = self.preprocess_d(hidden_degradation)
        
        all_cropped_frame = torch.stack(all_frame_d, dim=2) #torch.Size([2, 6, 15, 192, 192])
        frame_degradation = self.frame_mambaD_layer(all_cropped_frame) # [1, 2048]

        final_degradation = torch.cat((hidden_degradation, frame_degradation), dim=1)
        score = self.score_head(final_degradation) # [1, 4096]->[1, 15]
  
        ''' Content Head '''
        pred_latent_c = all_content_feat['pred_latent'].cuda()
        input_latent_c = all_content_feat['input_latent'].cuda()
        input_unet0_c = all_content_feat['input_unet_000'].cuda()
        input_unet1_c = all_content_feat['input_unet_001'].cuda()
        output_unet0_c = all_content_feat['output_unet_000'].cuda()
        output_unet1_c = all_content_feat['output_unet_001'].cuda()

        all_content, all_frame_c = [], []
        
        # process frame by frame
        for i in range(self.config.num_frames):
            cond_feat = input_latent_c[:,i,...]
            pred_feat = pred_latent_c[:,i,...]
            
            unet_input_first = self.unet_in_first_layer(input_unet0_c[:,i,...])
            unet_input_second = self.unet_in_second_layer(input_unet1_c[:,i,...])
            
            unet_output_first = self.unet_out_first_layer(output_unet0_c[:,i,...])
            unet_output_second = self.unet_out_second_layer(output_unet1_c[:,i,...])

            unet_input = torch.cat((unet_input_first, unet_input_second), dim=1) 
            unet_output = torch.cat((unet_output_first, unet_output_second), dim=1) 
            
            unet_input = self.unet_in_fusion_layer(unet_input)
            unet_output = self.unet_out_fusion_layer(unet_output) 
            
            diff_feat = torch.cat((cond_feat, pred_feat, unet_input, unet_output), dim=1) 
            content_feat = self.diffusion_fusion_layer(diff_feat)

            # content_feat = self.content_transpose(content_feat) # [1, 8, 24, 24] -> [1, 8, 24, 24]
            all_content.append(content_feat)
            
            resized_frame = frame_list[:, i].cuda().to(torch.float32)

            resized_frame = F.interpolate(resized_frame, size=(self.config.img_size, self.config.img_size), mode='bilinear', align_corners=False)
            all_frame_c.append(resized_frame)

        final_feat_c = []
        for i, feat_c in enumerate(all_content):
            temporal_feat = feat_c-feat_c if i==len(all_content)-1 else all_content[i+1]-feat_c
            final_feat_c.append(torch.cat((feat_c, temporal_feat), dim=1))

        hidden_content = torch.stack(final_feat_c, dim=2)
        hidden_content = hidden_content.view(hidden_content.shape[0], -1)
        hidden_content = self.preprocess_c(hidden_content)
                        
        all_resized_frame = torch.stack(all_frame_c, dim=2)
        frame_content = self.frame_mambaC_layer(all_resized_frame) # [1, 2048]
        
        final_content = torch.cat((hidden_content, frame_content), dim=1)
        weight = self.weight_head(final_content)
        
        quality_score = (score * weight).sum(dim=1) # [1]
        return quality_score, final_degradation, final_content
                      
class MambaVQAModel(nn.Module):
    def __init__(self, input_dim, config=None):
        super().__init__()
  
        if config != None:
            self.config = config
        
        self.network = QualityNet(input_dim=input_dim, config=config)
                
    def forward(self, all_content_feat, all_degradation_feat, image=None, cropped_image=None):
        score_input = all_degradation_feat
        weight_input = all_content_feat

        output, degradation_feat, content_feat = self.network(all_degradation_feat, all_content_feat, clip_feat=None, frame_list=image, crop_list=cropped_image)

        return output, degradation_feat, content_feat 