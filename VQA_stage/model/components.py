import torch
import torch.nn as nn

class UnetFirstScaleNet(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.model = nn.Sequential(
                    nn.ConvTranspose2d(in_channels=input_dim, out_channels=input_dim//2, kernel_size=4, stride=2, padding=1),
                    nn.BatchNorm2d(input_dim//2),
                    nn.ReLU(inplace=True),
                    
                    nn.Conv2d(in_channels=input_dim//2, out_channels=input_dim//4, kernel_size=3, padding=1),
                    nn.BatchNorm2d(input_dim//4),
                    nn.ReLU(inplace=True),
                    
                    nn.Conv2d(in_channels=input_dim//4, out_channels=input_dim//8, kernel_size=3, padding=1),
                    nn.BatchNorm2d(input_dim//8),
                    nn.ReLU(inplace=True),
                    
                    nn.Conv2d(in_channels=input_dim//8, out_channels=input_dim//16, kernel_size=3, padding=1),
                    nn.BatchNorm2d(input_dim//16),
                    nn.ReLU(inplace=True),
                    
                    nn.Conv2d(in_channels=input_dim//16, out_channels=output_dim, kernel_size=3, padding=1),
                    nn.BatchNorm2d(output_dim)
                )
        
    def forward(self, x):
        output = self.model(x)
        
        return output

class UnetSecondScaleNet(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        
        self.model = nn.Sequential(
            nn.ConvTranspose2d(in_channels=input_dim, out_channels=input_dim//2, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(input_dim//2),
            nn.ReLU(inplace=True),
            
            nn.ConvTranspose2d(in_channels=input_dim//2, out_channels=input_dim//4, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(input_dim//4),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(in_channels=input_dim//4, out_channels=input_dim//8, kernel_size=3, padding=1),
            nn.BatchNorm2d(input_dim//8),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(in_channels=input_dim//8, out_channels=input_dim//16, kernel_size=3, padding=1),
            nn.BatchNorm2d(input_dim//16),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(in_channels=input_dim//16, out_channels=input_dim//32, kernel_size=3, padding=1),
            nn.BatchNorm2d(input_dim//32),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(in_channels=input_dim//32, out_channels=output_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(output_dim)
        )
        
    def forward(self, x):
        return self.model(x)

class UnetFusion(nn.Module): 
    def __init__(self, in_channels, reduction_ratio=2):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction_ratio, kernel_size=1, padding=0),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction_ratio, in_channels, kernel_size=1, padding=0),
            nn.Sigmoid()
        )
        self.final_conv = nn.Conv2d(in_channels=in_channels, out_channels=in_channels//2, kernel_size=1, padding=0)
    
    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x)
        y = self.fc(y)
        output = x * y.expand_as(x)
        output = self.final_conv(output)
        return output

class DiffFusion(nn.Module): 
    def __init__(self, in_channels):
        super().__init__()
        self.CBAM = CBAMBlock(in_channels//2)
        self.conv = nn.Conv2d(in_channels, in_channels//2, kernel_size=3, stride=1, padding=1)
        self.act_layer = nn.Sigmoid()
        self.last_conv = nn.Conv2d(in_channels, in_channels//2, kernel_size=3, stride=2, padding=1)
        # self.last_upsampling_layer = nn.Sequential(
        #                     nn.ConvTranspose2d(in_channels=in_channels//2, out_channels=3, kernel_size=8, stride=8, padding=0),
        #                     nn.BatchNorm2d(3),
        #                     nn.ReLU(inplace=True),

        # )
        self.last_upsampling_layer = nn.Sequential(
                            nn.Flatten(),
                            nn.Linear(4608, 1024),
                            nn.ReLU(inplace=True),
                            nn.Linear(1024, 512),
                            nn.Sigmoid(),
        )
        
    def forward(self, x):
        out = self.conv(x) 
        out_CBAM = self.CBAM(out) 
        out = out_CBAM + x # torch.Size([2, 16, 48, 48])
        out = self.last_upsampling_layer(self.last_conv(out)) 
        return out

class CBAMBlock(nn.Module):
    def __init__(self, in_channels, reduction_ratio=16, kernel_size=7):
        super(CBAMBlock, self).__init__()
        self.relu = nn.ReLU(inplace=True) 
        self.block1 = nn.Sequential(
            nn.Conv2d(in_channels, in_channels*2, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(in_channels*2),
            nn.ReLU(inplace=True)           
        )

        self.block2 = nn.Sequential(
            nn.Conv2d(in_channels*2, in_channels*2, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(in_channels*2)           
        )
  
        self.channel_attention = ChannelAttention(in_channels*2, reduction_ratio)
        self.spatial_attention = SpatialAttention(kernel_size)

    def forward(self, x):   
        out = self.block1(x) 
        out = self.block2(out) 
        out = out * self.channel_attention(out) 
        out = out * self.spatial_attention(out) 
        return out

# Implementation of CBAM block modified from https://github.com/luuuyi/CBAM.PyTorch/blob/master/model/resnet_cbam.py
class ChannelAttention(nn.Module):
    def __init__(self, in_channels, reduction_ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(nn.Conv2d(in_channels, in_channels // 16, 1, bias=False),
                               nn.ReLU(),
                               nn.Conv2d(in_channels // 16, in_channels, 1, bias=False))
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = avg_out + max_out
        return self.sigmoid(out)

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        out = torch.cat([avg_out, max_out], dim=1)
        out = self.conv(out)
        out = self.sigmoid(out)
        return out
       
class CLIPFeatureFusionModule(nn.Module):
    def __init__(self, spatial_dim=8, spatial_size=24, global_dim=768, output_dim=256):
        super().__init__()

        self.spatial_dim = spatial_dim
        self.spatial_size = spatial_size

        self.conv1 = nn.Conv2d(spatial_dim, 16, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.fc_global = nn.Linear(global_dim, (spatial_dim*4) * (spatial_size // 4) * (spatial_size // 4))           
        self.fc_fusion = nn.Linear(32 * (spatial_size // 4) * (spatial_size // 4), output_dim)  
        self.fc_out = nn.Linear(output_dim, spatial_dim * (spatial_size // 4) * (spatial_size // 4))
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(spatial_dim, spatial_dim, kernel_size=4, stride=2, padding=1),
            nn.ConvTranspose2d(spatial_dim, spatial_dim, kernel_size=4, stride=2, padding=1)
        )    
        
    
    def forward(self, spatial_features, global_features):
        batch_size = spatial_features.shape[0]

        x = self.conv1(spatial_features) 
        x = nn.functional.relu(x)
        x = self.pool(x) 
        
        x = self.conv2(x)
        x = nn.functional.relu(x)
        x = self.pool(x)
        x = torch.flatten(x, start_dim=1)   

        y = torch.sigmoid(self.fc_global(global_features)) 
       
        fused_features = x*y
        fused_features = self.fc_fusion(fused_features)
        
        output = self.fc_out(fused_features)        
        output = output.view(batch_size, self.spatial_dim, self.spatial_size // 4, self.spatial_size // 4)
        output = nn.functional.relu(self.deconv(output))
        
        return output
