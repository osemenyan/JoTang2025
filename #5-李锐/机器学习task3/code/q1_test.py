import numpy as np
import torch
import os

from PIL import Image
from glob import glob

from model import CNN
from torchvision import transforms as v2

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = CNN()
model.to(device)
model.load_state_dict(torch.load("best_model.pt", weights_only=True))
model.eval()

test_images = sorted(glob("custom_image_dataset/test_unlabeled/*.png"))
def remove(img):
    img_array = np.array(img)
    height, width = img_array.shape[:2]
    img_array[height-16:, width-16:] = 0
    #img_array[height-16:, width-16:] = img_array.mean()
    return Image.fromarray(img_array)

# TODO: 创建测试时的图像 transformations.
test_tf =  v2.Compose([
    v2.Resize((40, 40), antialias=True),  
    v2.Lambda(remove),  
    v2.ToTensor(),
    v2.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2023, 0.1994, 0.2010]),
])
test_images_sorted = sorted(test_images, key=lambda x: int(os.path.basename(x)[4:-4]))
test_write = open("q1_test.txt", "w")
for imgfile in test_images_sorted:
    filename = os.path.basename(imgfile)
    number = int(filename[4:-4])  #
    filename = f"image_{number:04d}.png"  
    img = Image.open(imgfile)
    img = test_tf(img)
    img = img.unsqueeze(0).to(device)

    # TODO: 使模型进行前向传播并获取预测标签，predicted 是一个 PyTorch 张量，包含预测的标签，值为 0 到 9 之间的单个整数（包含 0 和 9）
    with torch.no_grad():  
        output = model(img)  
        predicted = torch.argmax(output, dim=1)  
        predicted_label = predicted.item()  

    test_write.write(f"{filename},{predicted.item()}\n")
test_write.close()