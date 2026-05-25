# import torch
# from torch.utils.data import Dataset
# import random
# import numpy as np
# import os

# class LungDataset3D(Dataset):
#     def __init__(self, data_dir, patch_size=96):
#         self.data_dir = data_dir
#         self.patch_size = patch_size
        
#         self.ids = [f.replace("_img.npy", "") 
#                     for f in os.listdir(data_dir) if f.endswith("_img.npy")]

#     def __len__(self):
#         return len(self.ids)

#     def __getitem__(self, idx):
#         case_id = self.ids[idx]
        
#         img = np.load(os.path.join(self.data_dir, f"{case_id}_img.npy"))
#         mask = np.load(os.path.join(self.data_dir, f"{case_id}_mask.npy"))
        
#         D, H, W = img.shape
#         ps = self.patch_size
        
#         z = random.randint(0, D - ps)
#         y = random.randint(0, H - ps)
#         x = random.randint(0, W - ps)
        
#         img_patch = img[z:z+ps, y:y+ps, x:x+ps]
#         mask_patch = mask[z:z+ps, y:y+ps, x:x+ps]
        
#         img_patch = torch.tensor(img_patch).unsqueeze(0)
#         mask_patch = torch.tensor(mask_patch).unsqueeze(0)
        
#         return img_patch.float(), mask_patch.float()



import os
import numpy as np
import torch
from torch.utils.data import Dataset
import random

class LungDataset3D(Dataset):
    def __init__(self, data_dir, patch_size=96):
        self.data_dir = data_dir
        self.patch_size = patch_size
        
        self.ids = [f.replace("_img.npy", "") 
                    for f in os.listdir(data_dir) if f.endswith("_img.npy")]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        case_id = self.ids[idx]
        
        img = np.load(os.path.join(self.data_dir, f"{case_id}_img.npy"))
        mask = np.load(os.path.join(self.data_dir, f"{case_id}_mask.npy"))
        
        D, H, W = img.shape
        ps = self.patch_size

        # Safety check (important)
        if D < ps or H < ps or W < ps:
            raise ValueError(f"Scan too small: {img.shape}")

        # Random patch
        z = random.randint(0, D - ps)
        y = random.randint(0, H - ps)
        x = random.randint(0, W - ps)

        img_patch = img[z:z+ps, y:y+ps, x:x+ps]
        mask_patch = mask[z:z+ps, y:y+ps, x:x+ps]

        # Convert to tensor
        img_patch = torch.tensor(img_patch).unsqueeze(0)   # [1, D, H, W]
        mask_patch = torch.tensor(mask_patch).unsqueeze(0)

        return img_patch.float(), mask_patch.float()