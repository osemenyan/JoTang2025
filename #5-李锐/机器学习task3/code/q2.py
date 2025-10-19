from matplotlib import pyplot as plt
import torch
import imageio.v2 as imio
import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from model import CNN

model = CNN()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 加载模型参数，注意将文件名改为你训练时保存的模型文件名
model.load_state_dict(torch.load("best_model.pt", weights_only=True))

model.eval()

# TODO：获取 conv1 layer 的权重
conv_weights = model.conv1.weight.data.cpu().clone()

os.makedirs("q2_filters", exist_ok=True)

for i in range(conv_weights.shape[0]):
    # TODO: 获取第 i 个卷积核
    f = conv_weights[i] 
    f_img = f.permute(1, 2, 0)
    # TODO: 将卷积核归一化到 [0, 255] 并转换为 uint8 类型
    f_min, f_max = f_img.min(), f_img.max()
    f_norm = (f_img - f_min) / (f_max - f_min + 1e-5)
    f_out = (f_norm * 255).byte().numpy()
    imio.imwrite(f"q2_filters/filter_{i}.png", f_out)


plt.figure()
plt.imshow(f_norm)
plt.title(f"Filter {i}")
plt.show()