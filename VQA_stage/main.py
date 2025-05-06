import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms
import torch.optim as optim
from torch.optim import AdamW
from torch.optim.lr_scheduler import StepLR

from model.mambaRegressor import MambaVQAModel
from engine.engine import train, validate, test
from dataset.vqa_dataset import *

import os
import argparse
from collections import OrderedDict

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_only", type=str, default=None, help='Path to weight that used for testing')
    parser.add_argument("--pretrained_weight", type=str, default=None, help='Path to pretrained weight')   
    parser.add_argument('--input_dim', type=int, default=320, help='Input dim of diffusion features')
    parser.add_argument('--num_frames', type=int, default=15, help='Num of frames extracted in each video')
    parser.add_argument('--num_patch', type=int, default=20, help='Num of patches used when extracting distorion features')
        
    parser.add_argument("--feat_root", type=str, required=True, help='Path to merged feature of Stable Diffusion Model')
    parser.add_argument("--label_root", type=str, required=True, help='Path to label file of your dataset')
    parser.add_argument('--output_root', type=str, default='test', help='Output path to save model checkpoint')
    
    parser.add_argument('--lr', type=float, default=1e-5, help='Learning Rate. Default=0.00001')
    parser.add_argument('--dropout', type=float, default=0.1, help='Dropout rate in VQA model. Default=0.1')
    parser.add_argument('--save_freq', type=int, default=10, help='Frequency to save model checkpoint. Default=10')
    parser.add_argument('--epoch', type=int, default=50, help='Epoch number. Default=50')
    parser.add_argument('--batch_size', type=int, default=2, help='Batch size. Default=2')
    parser.add_argument("--img_size", type=int, default=384, help='Spatial dimension of input image')
    parser.add_argument('--mamba_feat_dim', type=int, default=1024, help='Output feature dimension of mamba module') 
    
    args = parser.parse_args()
    print(args)
    return args 

def save_checkpoint(model, optimizer, epoch, file_path):
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict()
    }
    torch.save(checkpoint, file_path)
    
def main():    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    config = parse_args()

    train_dataset = VQADataset(config, config.feat_root, config.label_root, mode='train', transform=transforms.ToTensor())
    val_dataset = VQADataset(config, config.feat_root, config.label_root, mode='test', transform=transforms.ToTensor())

    config.input_dim = 320 

    network = MambaVQAModel(input_dim=config.input_dim, config=config)  

    network = network.to(device)
    criterion = nn.L1Loss()
    optimizer = AdamW(network.parameters(), lr=config.lr, weight_decay=1e-4, eps=1e-6, betas=(0.9, 0.98))  
    scheduler = StepLR(optimizer, step_size=5, gamma=0.5)

    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=1)
 
    start_epoch = 0
    
    if config.pretrained_weight is not None:
        checkpoint = torch.load(config.pretrained_weight, map_location=torch.device('cpu'))
        model_checkpoint = checkpoint['model_state_dict']
        info = network.load_state_dict(model_checkpoint, strict=False)
        print(info)
        
        try:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        except: 
            pass
        print('Successfully load pretrained weight from {}!'.format(config.pretrained_weight))
    
    if config.test_only is not None:
        print('Start testing!')

        test_dataset = VQADataset(config, config.feat_root, config.label_root, mode='test', transform=transforms.ToTensor())
        test_loader = DataLoader(test_dataset, batch_size=1)

        with open(os.path.join(config.test_only), "rb") as f:
            # checkpoint = 
            state_dict = torch.load(f, map_location='cpu')['model_state_dict']
    
            new_state_dict = OrderedDict()
            for k, v in state_dict.items():
                if k.startswith('module'):
                    name = k[7:]  # remove 'module.' prefix
                    new_state_dict[name] = v
                
                else: 
                    new_state_dict[k] = v
        
        info = network.load_state_dict(new_state_dict, strict=False)
        print(info)

        print('Successfully load pretrained weight from {}!'.format(config.test_only))

        val_loss, rho_s, rho_p = test(network, test_loader, criterion, config)
        print(f"Finish testing! SROCC: {rho_s}, PLCC: {rho_p}")

        return 0

    best_srocc = -999.9
    output_folder = os.path.join('experiments', config.output_root)
    os.makedirs(output_folder, exist_ok=True)
    print('Start training! Model checkpoint will be saved to {}!'.format(output_folder))
    
    for epoch in range(start_epoch, config.epoch):
        train_loss = train(network, train_loader, criterion, optimizer, config)
        # print(f"Epoch {epoch+1}/{config.epoch}, Train Loss: {train_loss}")

        if epoch % config.save_freq == 0:
            print('Saving model checkpoint at epoch {}!'.format(epoch))
            output_path = os.path.join(output_folder, 'epoch_' + str(epoch).zfill(4)+'.pth')
            save_checkpoint(network, optimizer, epoch, output_path)
            print('Model checkpoint successfully saved to {}'.format(output_path))
                   
        val_loss, rho_s, rho_p = validate(network, val_loader, criterion, config)
        
        if rho_s > best_srocc:
            best_srocc = rho_s
            print('Best model found at epoch {}!'.format(epoch+1))
            output_path = os.path.join(output_folder,'best.pth')
            save_checkpoint(network, optimizer, epoch, output_path)
            print('Model checkpoint successfully saved to {}'.format(output_path))       
    
    print('Saving last checkpoint!')
    save_checkpoint(network, optimizer, epoch, output_path)

if __name__ == "__main__":
    main()
