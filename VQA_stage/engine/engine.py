import torch
import torch.nn as nn
import torch.optim as optim

from tqdm import tqdm
import sys
from scipy.stats import spearmanr, pearsonr
import numpy as np
import math
       
# Define training loop
def train(model, train_loader, criterion, optimizer, config):
    config = vars(config)
    model.train()
    running_loss, final_loss = 0.0, 0.0
    gt_list, pred_list = [], []
    pbar = tqdm(train_loader)

    for batch_idx, batch in enumerate(pbar):
        optimizer.zero_grad()
        fname = batch['File_name']           
        all_content_feat, all_degradation_feat = batch['Content_feat'], batch['Degradation_feat']     
        # img = batch['Image']
        img, cropped_image = batch['Image'], batch['Cropped_im']
        outputs, _, _ = model(all_content_feat, all_degradation_feat, image=img, cropped_image=cropped_image)
        
        target = batch['Score'].cuda()
        target = target.to(outputs.dtype)

        loss = criterion(outputs.squeeze(), target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  
        optimizer.step()
          
        pred_list = np.append(pred_list, outputs.detach().cpu().squeeze())
        gt_list = np.append(gt_list, target.cpu().squeeze())


        running_loss += loss.item() * target.size(0)        
        avg_loss = running_loss / ((batch_idx+1) * target.size(0))
   
        if len(pred_list) > 10:
            # try:
            rho_s, _ = spearmanr(np.squeeze(pred_list), np.squeeze(gt_list))
            rho_p, _ = pearsonr(np.squeeze(pred_list), np.squeeze(gt_list))
            pbar.set_postfix({'TRAIN LOSS': avg_loss,
                            'SRCC':rho_s,
                            'PLCC': rho_p}) 

        else: pbar.set_postfix({'TRAIN LOSS': avg_loss}) 
    
    print('Training result ==> SROCC: {}, PLCC: {}'.format(rho_s, rho_p))
    
    return avg_loss

def validate(model, val_loader, criterion, config):
    config = vars(config)
    model.eval()
    running_loss = 0.0
    gt_list, pred_list = [], []
    
    name_list = []
    with torch.no_grad():
        pbar = tqdm(val_loader)
        for batch_idx, batch in enumerate(pbar):
            fname = batch['File_name']   
            
            all_content_feat, all_degradation_feat = batch['Content_feat'], batch['Degradation_feat']     
            img, cropped_image = batch['Image'], batch['Cropped_im']
            outputs, _, _ = model(all_content_feat, all_degradation_feat, image=img, cropped_image=cropped_image)
                      
            target = batch['Score'].cuda()
            target = target.to(outputs.dtype)    
            
            loss = criterion(outputs.squeeze(), target)                              
            running_loss += loss.item() * target.size(0)
            avg_loss = running_loss / ((batch_idx+1) * target.size(0))
            
            pred_score = float(outputs.item())
            pred_list.append(pred_score)
            gt_list.append(target.cpu().item())
            name_list.append(fname[0])
            
            if len(pred_list) > 10:
                # try:
                rho_s, _ = spearmanr(np.squeeze(pred_list), np.squeeze(gt_list))
                rho_p, _ = pearsonr(np.squeeze(pred_list), np.squeeze(gt_list))
                pbar.set_postfix({'TRAIN LOSS': avg_loss,
                                'SRCC':rho_s,
                                'PLCC': rho_p}) 
        
            else: pbar.set_postfix({'VAL LOSS': avg_loss}) 
   
    rho_s, _ = spearmanr(np.squeeze(pred_list), np.squeeze(gt_list))
    rho_p, _ = pearsonr(np.squeeze(pred_list), np.squeeze(gt_list))
    
    print('Validation result ==> SROCC: {}, PLCC: {}'.format(rho_s, rho_p))
        
    return avg_loss, rho_s, rho_p

def test(model, test_loader, criterion, config):
    config = vars(config)
    model.eval()
    running_loss = 0.0
    gt_list, pred_list = [], []
    name_list = []
    
    with torch.no_grad():
        pbar = tqdm(test_loader)
        for batch_idx, list_of_batch in enumerate(pbar):
            outputs_batch, loss_batch = 0.0, 0.0
            for i, batch in enumerate(list_of_batch):              
                fname = batch['File_name']   
                
                all_content_feat, all_degradation_feat = batch['Content_feat'], batch['Degradation_feat']     
                img, cropped_image = batch['Image'], batch['Cropped_im']
                outputs, _, _ = model(all_content_feat, all_degradation_feat, image=img, cropped_image=cropped_image)
                
                target = batch['Score'].cuda()
                target = target.to(outputs.dtype)
                        
                loss = criterion(outputs.squeeze(), target)
                
                outputs_batch += outputs
                loss_batch += loss

            loss = loss_batch / len(list_of_batch)
            outputs = outputs_batch / len(list_of_batch)
            
            running_loss += loss.item() * target.size(0)            
            avg_loss = running_loss / ((batch_idx+1) * target.size(0))

            name_list.append(fname[0])
            pred_score = float(outputs.item())
            pred_list.append(pred_score)
            gt_list.append(target.cpu().item())
            
            if len(pred_list) > 10:
                rho_s, _ = spearmanr(np.squeeze(pred_list), np.squeeze(gt_list))
                rho_p, _ = pearsonr(np.squeeze(pred_list), np.squeeze(gt_list))
                pbar.set_postfix({'TRAIN LOSS': avg_loss,
                                'SRCC':rho_s,
                                'PLCC': rho_p}) 
        
            else: pbar.set_postfix({'VAL LOSS': avg_loss}) 
            
    rho_s, _ = spearmanr(np.squeeze(pred_list), np.squeeze(gt_list))
    rho_p, _ = pearsonr(np.squeeze(pred_list), np.squeeze(gt_list))
        
    return avg_loss, rho_s, rho_p