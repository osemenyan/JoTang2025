# CV
## 代码实现
### 数据预处理
- 为了应对模型可能偷懒依赖右下角的数字的问题，我用FiveCrop取了图像左上角的部分，我本想用Crop但pytorch版本不够。开始我不知道该怎么设置裁剪的大小。我用尺子量了量发现左上角图片边长是整个的60%所以我截取了左上角的24*24的区域。
- 之后进行数据增强，我根据torchvision的示例进行了垂直和水平旋转概率50%，并进行颜色抖动提升模型泛化能力。然后进行标准化，用的是ImageNet 的统计值。
- 验证集仅包含基础预处理，不进行数据增强
### CNN 模型设计
- 根据题目要求进行设计，完成对应的5层cnn。
- 其中我遇到了一个问题：我不明白AdaptiveAvgPool2d部分如何使用，ai告诉我要进行pool_average.view(pool_average.size(0), -1)的操作开始我不明白这有什么用并没有在要求的结构上体现。查询后我发现这是一个Flatten的等效，是属于从池化层到线性层的一部分。
## 训练模型
- 第一次我设置lr = 0.003,weight_decay = 0.00001 设置损失函数CrossEntropyLoss() 使用优化器Adam 设置你的 learning rate scheduler为ExponentialLR(optimizer, gamma=0.9, last_epoch=-1)结果![](./images/q1_plots1.png)
收敛的不是很好，但有一点欠拟合。前期，变化较好，后期下降缓慢要改变lr schedule 改为余弦退火在训练后期提供较小的学习率利于精细调优。weight_decay = 0.00001提高到0.0001减少欠拟合。进行第二次训练。
![](./images/q1_plots2.png)
变化不大，经过研究我发现问题的本质是我对数据的预处理有问题，我直接裁剪取左上角的24*24看似能解决过拟合的问题。实际上，这使得信息在经过4层池化后24×24 → 12×12 → 6×6  → 3×3 → 1×1信息很少。于是我改变了数据处理的方法改为使用用黑色块将左下角的数字盖住，这样最开始的图像就是40*40的了，到最后还能有更多信息不会被多层池化层给消除掉。依据此进行训练。
![](./images/q1_plots4.png)
正确率提高了10%，看来的方向是正确的。继续在这个方向上调整超参数。我将优化器调为sgd因为我看有人说这个更适合这个任务并且微调了数据增加到50轮
![](./images/q1_plots5.png)
有所提升但是还不够好。我在网上发现别人的模型都有85%+的正确率，调查后我发现是全连接层的问题。开始我以为全连接层中只能包含一个线性层，我问了之后说可以有多个于是我对全连接层进行了改动。（这里我还大改了batch size以前我只有32算一遍要几个小时，我改到128并增加了数据的预先导入大大提高了速度现在20分钟左右就可以了）
![](./images/q1_plots7.png)
这里我发现验证集的正确率竟然比训练集上的高我发现这是因为在全连接层中我加入了好几个dropout来提高正则化导致的于是我对学习率进行微调，减少标签平滑提高epoch到100
![](./images/q1_plots8.png)
最后结果就是这个了
## 测试
- 导入测试集，打标签通过argmax选出哪一类的概率最高，并将其标为该类。最开始结果是这样   
![](./images/3-2-1.png)
数字没有按顺序
其中为了实现0001  0002的格式加入test_images = sorted(glob("custom_image_dataset/test_unlabeled/*.png"))来调整顺序，并
filename = os.path.basename(imgfile)
    number = int(filename[4:-4])  #
    filename = f"image_{number:04d}.png" 来将数字前补零


## 问题和解决办法
基础框架中中最开始predicted部分没有_,导致出现问题![](./images/_‘s%20fault.png)
torch.max是用来比较预测的10个类型的概率那个大，以此判断是预测的结果是哪一个输出的是概率和对应标签，通过加_,来将概率省去只保留标签，使predicated是一个单个预测索引张量，而不是两个张量的元组。
_, predicted = torch.max(Pred, 1)就可以解决问题


在讲batch size调至128时遇到了很多问题，最开始速度没有很大提升，看了看gpu占用率是呈现一个又一个峰，这是因为数据加载与预处理瓶颈DataLoader(train_dataset,shuffle=True,num_workers=8,pin_memory=True,persistent_workers=True, prefetch_factor=4,drop_last=True,batch_size=128)加入了数据并行，创建8个独立的子进程来并行加载和预处理数据持久化工作进程减少初始化开销，预取因子。但是这在Windows环境出现了问题。
BrokenPipeError: [Errno 32] Broken pipe
RuntimeError: DataLoader worker (pid(s) xxxx) exited unexpectedly if \__name__ == '\__main__': freeze_support() ... The "freeze_support()" line can be omitted if the program is not going to be frozen to produce an executable
然后根据if \__name__ == '\__main__':放在代码前面去除了这个多进程警报之后速度大大提高。早知道用linux就好了，之前那些库冲突也不会发生。
