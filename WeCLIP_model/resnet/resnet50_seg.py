import torch.nn as nn
import torch.nn.functional as F
from WeCLIP_model.resnet import resnet50
import torch
class ASPP_(nn.Module):
    def __init__(self, in_channel, out_channel, rates):
        super(ASPP_ , self).__init__()
        for i, rate in enumerate(rates):
            self.add_module("c{}".format(i), nn.Conv2d(in_channel, out_channel, 3, 1, padding=rate, dilation=rate, bias=True),)
#none-init
        # for m in self.children():
        #     nn.init.normal_(m.weight, mean=0, std=0.01)
        #     nn.init.constant_(m.bias, 0)
    def forward(self, x):
        return sum([stage(x) for stage in self.children()])

class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.resnet50 = resnet50.resnet50(pretrained=True, strides=(2,2,2,1))

        self.stage1 = nn.Sequential(self.resnet50.conv1, self.resnet50.bn1,self.resnet50.relu, self.resnet50.maxpool, self.resnet50.layer1)
        self.stage2 = nn.Sequential(self.resnet50.layer2)
        self.stage3 = nn.Sequential(self.resnet50.layer3)
        self.stage4 = nn.Sequential(self.resnet50.layer4)

        as_rates = [6,12,18,24]

        self.label_enc = nn.Linear(20,2048)

        self.classifier = nn.Sequential(
            nn.Dropout(0.1),
            ASPP_(in_channel=2048, out_channel=21, rates=as_rates)
        )
        self.backbone = nn.ModuleList([self.stage1, self.stage2, self.stage3, self.stage4])
        self.newly_added = nn.ModuleList([self.classifier, self.label_enc])

    def forward(self,img,label_cls):
        y = self.label_enc(label_cls).unsqueeze(-1).unsqueeze(-1)

        x = self.stage1(img)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)

        x = x * y
        logit = self.classifier(x)
        # print(logit.shape)
        return logit

    def trainable_parameters(self):

        return (list(self.backbone.parameters()), list(self.newly_added.parameters()))

class Net_feature(nn.Module):
    def __init__(self):
        super(Net_feature, self).__init__()
        self.resnet50 = resnet50.resnet50(pretrained=True, strides=(2,2,2,1))

        self.stage1 = nn.Sequential(self.resnet50.conv1, self.resnet50.bn1,self.resnet50.relu, self.resnet50.maxpool, self.resnet50.layer1)
        self.stage2 = nn.Sequential(self.resnet50.layer2)
        self.stage3 = nn.Sequential(self.resnet50.layer3)
        self.stage4 = nn.Sequential(self.resnet50.layer4)

        as_rates = [6,12,18,24]

        self.label_enc = nn.Linear(20,2048)

        self.classifier = nn.Sequential(
            nn.Dropout(0.1),
            ASPP_(in_channel=2048, out_channel=21, rates=as_rates)
        )
        self.backbone = nn.ModuleList([self.stage1, self.stage2, self.stage3, self.stage4])
        self.newly_added = nn.ModuleList([self.classifier, self.label_enc])

    def forward(self,img,label_cls):
        y = self.label_enc(label_cls).unsqueeze(-1).unsqueeze(-1)

        x = self.stage1(img)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = x * y
        feature = x
        # logit = self.classifier(x)
        # print(logit.shape)
        return feature

    def trainable_parameters(self):

        return (list(self.backbone.parameters()), list(self.newly_added.parameters()))

if __name__ == "__main__":
    model = Net()
    model.cuda()
    model.eval()
    input_ = torch.randn(1,3,512, 512).cuda()
    input_label = torch.randn(1,20).cuda()
    output = model(input_,  input_label)
    print(output.shape)