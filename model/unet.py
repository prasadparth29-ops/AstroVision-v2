import torch
import torch.nn as nn

#defining the double convolution
def double_conv(input_channel, output_channel):
    conv= nn.Sequential(
        nn.Conv2d(in_channels=input_channel, out_channels=output_channel, kernel_size=3, stride=1, padding=0),
        nn.ReLU(inplace=True),
        nn.Conv2d(in_channels=output_channel, out_channels=output_channel, kernel_size=3, stride=1, padding=0),
        nn.ReLU(inplace=True),
    )
    return conv

def crop_img(tensor, target_tensor):
    target_size=target_tensor.size()[2]
    tensor_size=tensor.size()[2]
    delta=tensor_size-target_size
    delta=delta//2
    return tensor[:,:, delta:tensor_size-delta, delta:tensor_size-delta]

class UNet(nn.Module):
    def __init__(self):
        super(UNet, self).__init__()
        self.maxpool=nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv_d1=double_conv(1,64)
        self.conv_d2=double_conv(64,128)
        self.conv_d3=double_conv(128,256)
        self.conv_d4=double_conv(256,512)
        self.conv_d5=double_conv(512,1024)
        
        self.ut1=nn.ConvTranspose2d(in_channels=1024, out_channels=512, kernel_size=2, stride=2)
        self.conv_up1=double_conv(1024,512)
        self.ut2=nn.ConvTranspose2d(in_channels=512, out_channels=256, kernel_size=2, stride=2)
        self.conv_up2=double_conv(512,256)
        self.ut3=nn.ConvTranspose2d(in_channels=256, out_channels=128, kernel_size=2, stride=2)
        self.conv_up3=double_conv(256,128)
        self.ut4=nn.ConvTranspose2d(in_channels=128, out_channels=64, kernel_size=2, stride=2)
        self.conv_up4=double_conv(128,64)
        
        self.conv_1=nn.Conv2d(in_channels=64, out_channels=2, kernel_size=1, stride=1, padding=0)
    
    def forward(self,image):
        #encoder
        x1=self.conv_d1(image)#
        x2=self.maxpool(x1)
        x3=self.conv_d2(x2)#
        x4=self.maxpool(x3)
        x5=self.conv_d3(x4)#
        x6=self.maxpool(x5)
        x7=self.conv_d4(x6)#
        x8=self.maxpool(x7)
        x9=self.conv_d5(x8)
        print(x9.shape)
        
        #decoder
        x10=self.ut1(x9)
        y1=crop_img(x7,x10)
        x11=self.conv_up1(torch.cat([x10,y1], dim=1))
        x12=self.ut2(x11)
        y2=crop_img(x5,x12)
        x13=self.conv_up2(torch.cat([x12,y2], dim=1))
        x14=self.ut3(x13)
        y3=crop_img(x3,x14)
        x15=self.conv_up3(torch.cat([x14,y3], dim=1))
        x16=self.ut4(x15)
        y4=crop_img(x1,x16)
        x17=self.conv_up4(torch.cat([x16,y4], dim=1))
        print(x17.shape)
        x18=self.conv_1(x17)
        print(x18.shape)
        
        return x18


if __name__ == '__main__':
    image=torch.rand((1,1,572,572))
    model=UNet()
    print(model(image))