# import torch
# import torch.nn as nn

# class DoubleConv(nn.Module):
#     def __init__(self, in_c, out_c):
#         super().__init__()
#         self.net = nn.Sequential(
#             nn.Conv3d(in_c, out_c, 3, padding=1),
#             nn.ReLU(),
#             nn.Conv3d(out_c, out_c, 3, padding=1),
#             nn.ReLU()
#         )
#     def forward(self, x):
#         return self.net(x)


# class UNet3D(nn.Module):
#     def __init__(self):
#         super().__init__()
        
#         self.enc1 = DoubleConv(1, 32)
#         self.pool1 = nn.MaxPool3d(2)
        
#         self.enc2 = DoubleConv(32, 64)
#         self.pool2 = nn.MaxPool3d(2)
        
#         self.enc3 = DoubleConv(64, 128)
        
#         self.up1 = nn.ConvTranspose3d(128, 64, 2, stride=2)
#         self.dec1 = DoubleConv(128, 64)
        
#         self.up2 = nn.ConvTranspose3d(64, 32, 2, stride=2)
#         self.dec2 = DoubleConv(64, 32)
        
#         self.out = nn.Conv3d(32, 1, 1)

#     def forward(self, x):
#         e1 = self.enc1(x)
#         e2 = self.enc2(self.pool1(e1))
#         e3 = self.enc3(self.pool2(e2))
        
#         d1 = self.up1(e3)
#         d1 = self.dec1(torch.cat([d1, e2], dim=1))
        
#         d2 = self.up2(d1)
#         d2 = self.dec2(torch.cat([d2, e1], dim=1))
        
#         return torch.sigmoid(self.out(d2))



import torch
import torch.nn as nn

class DoubleConv(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(in_c, out_c, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_c, out_c, 3, padding=1),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.net(x)


class UNet3D(nn.Module):
    def __init__(self):
        super().__init__()

        self.enc1 = DoubleConv(1, 32)
        self.pool1 = nn.MaxPool3d(2)

        self.enc2 = DoubleConv(32, 64)
        self.pool2 = nn.MaxPool3d(2)

        self.enc3 = DoubleConv(64, 128)

        self.up1 = nn.ConvTranspose3d(128, 64, 2, stride=2)
        self.dec1 = DoubleConv(128, 64)

        self.up2 = nn.ConvTranspose3d(64, 32, 2, stride=2)
        self.dec2 = DoubleConv(64, 32)

        self.out = nn.Conv3d(32, 1, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))

        d1 = self.up1(e3)
        d1 = self.dec1(torch.cat([d1, e2], dim=1))

        d2 = self.up2(d1)
        d2 = self.dec2(torch.cat([d2, e1], dim=1))

        return torch.sigmoid(self.out(d2))