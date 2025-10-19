if __name__ == "__main__":
    import os
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

    import torch
    import matplotlib.pyplot as plt
    import os

    from data import create_dataloaders
    from model import CNN

    model = CNN()
    train_loader, test_loader = create_dataloaders()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 加载模型参数，注意将文件名改为你训练时保存的模型文件名
    model.load_state_dict(torch.load("best_model2.pt", weights_only=True))
    model.to(device)

    model.eval()

    os.makedirs("q3_filters11", exist_ok=True)

    # 每层卷积的输出通道数
    num_fs = [16, 32, 48, 64, 80]
    norms = torch.zeros(len(test_loader.dataset), sum(num_fs))
    all_labels = torch.zeros(len(test_loader.dataset))

    step = 0
    for images, labels in test_loader:
        images = images.to(device)
        labels = labels.to(device) 

        # TODO: 前向传播，并设置 intermediate_outputs = True 以获取中间特征
        _, [x1, x2, x3, x4, x5] = model(images,intermediate_outputs = True)
        # TODO: 计算中间输出在空间维度上的范数（norm）
        l2_1 = torch.sqrt(torch.mean(x1 ** 2, dim=[2, 3]))
        l2_2 = torch.sqrt(torch.mean(x2 ** 2, dim=[2, 3]))
        l2_3 = torch.sqrt(torch.mean(x3 ** 2, dim=[2, 3]))
        l2_4 = torch.sqrt(torch.mean(x4 ** 2, dim=[2, 3]))  # b × c
        l2_5 = torch.sqrt(torch.mean(x5  ** 2, dim=[2, 3]))  # b × c

        # 以下代码假设 x1, ..., x5 是中间输出的范数，你可能需要根据自己的代码调整

        f_idx = 0

        # 将范数值写入 norms 张量
        norms[step:step+images.size(0), f_idx:f_idx+num_fs[0]] = l2_1.detach().cpu()
        f_idx += num_fs[0]
        norms[step:step+images.size(0), f_idx:f_idx+num_fs[1]] = l2_2.detach().cpu()
        f_idx += num_fs[1]
        norms[step:step+images.size(0), f_idx:f_idx+num_fs[2]] = l2_3.detach().cpu()
        f_idx += num_fs[2]
        norms[step:step+images.size(0), f_idx:f_idx+num_fs[3]] = l2_4.detach().cpu()
        f_idx += num_fs[3]
        norms[step:step+images.size(0), f_idx:f_idx+num_fs[4]] = l2_5.detach().cpu()

        # 保存 labels
        all_labels[step:step+images.size(0)] = labels
        
        step += images.size(0)

    labelnames = ["airplane", "automobile", "bird", "cat", "deer",
                "dog", "frog", "horse", "ship", "truck"]

    classwise_score_avg = torch.zeros(10, sum(num_fs))
    for l in range(10):
        classwise_score_avg[l] = norms[all_labels == l].mean(dim=0)

    start = 0
    for layer_idx, num_f in enumerate(num_fs):
        os.makedirs(f"q3_filters/classwise_avg_{layer_idx}", exist_ok=True)

        for f_idx in range(num_f):
            fig, ax = plt.subplots()
            data = classwise_score_avg[:, start+f_idx]
            data /= data.max()
            ax.bar(labelnames, data)
            ax.set_title(f"Filter {f_idx}")
            plt.xticks(rotation=45)
            plt.tight_layout()
            plt.savefig(f"q3_filters/classwise_avg_{layer_idx}/filter_{f_idx}.png")
            plt.close()

        start += num_f
