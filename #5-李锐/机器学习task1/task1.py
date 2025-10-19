from matplotlib import pyplot as plt
import numpy as np
from sklearn.datasets import make_circles
import torch
from torch.utils.data import Dataset
from torch.utils.data import DataLoader 
from torch.utils.data import random_split
from torch import nn
from sklearn.metrics import accuracy_score
import torch.nn.functional
#生成数据
x,y=make_circles(n_samples=1000,factor=0.5,noise=0.3)
plt.scatter(x[y==0, 0], x[y==0, 1], c='red',label='Class 0')#可视化数据
plt.scatter(x[y==1, 0], x[y==1, 1], c='blue',label='Class 1')
plt.xlabel('X')
plt.ylabel('Y')
plt.legend()
plt.grid(True)
plt.show()


dot=torch.from_numpy(x).float()#转变形式
label=torch.from_numpy(y).long()
dot=dot.to('cuda:0')
label=label.to('cuda:0')
#建立dataset
class mydata(Dataset):
    def __init__(self,dots, labels):#初始化
        super().__init__()
        self.dot_dataset=dots
        self.label_dataset=labels
    def __len__(self):
        return len(self.dot_dataset)
    def __getitem__(self, index):
        dot=self.dot_dataset[index]
        label=self.label_dataset[index]
        return dot ,label
full_dataset = mydata(dot, label) #拼接成整个 


train_size = int(len(full_dataset) * 0.7) #分成测试集和训练集
test_size = len(full_dataset) - train_size 

train_dataset, test_dataset = random_split(full_dataset, [train_size, test_size])
train_dataloader= DataLoader(train_dataset,shuffle=True,batch_size=64)
test_dataloader= DataLoader(test_dataset,shuffle=True,batch_size=64)
class split(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2,32),nn.ReLU(),
           
            nn.Linear(32,64),nn.ReLU(),
          
            nn.Linear(64,16),nn.ReLU(),
            nn.Linear(16,2),
        )
    def forward(self,x):
        y=self.net(x)
        return y
loss_fn=nn.CrossEntropyLoss()
learning_rate=0.001
weight_decay = 0.001
model = split().to('cuda:0')
optimizer=torch.optim.Adam(model.parameters(),lr=learning_rate,weight_decay=weight_decay)
epochs=80
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, 
    T_max=epochs,     
    eta_min=0.0001
)
#画图
losses_train=[]
losses_test=[]
accuracy_train=[]
accuracy_test=[]
for epoch in range(epochs):
    batch_count = 0
    epoch_loss = 0
    
    act_label1 = []
    pre_label1 = []
    for dot,label in train_dataloader:
         Pred = model(dot)
         loss = loss_fn(Pred,label)
         
         optimizer.zero_grad()

         loss.backward()

         optimizer.step()

         epoch_loss += loss.item()    
         batch_count += 1
         # 准确率叠加
         _, predicted = torch.max(Pred, 1)
         act_label1.extend(label.cpu().numpy())   
         pre_label1.extend(predicted.cpu().numpy())
        
         
    
    
    avg_loss= epoch_loss / batch_count
    avg_acc= accuracy_score(act_label1,pre_label1) 
    print(f"Epoch [{epoch+1}/{epochs}], Train Loss: {avg_loss:.4f}, Train Acc: {avg_acc:.4f}")
    losses_train.append(avg_loss)
    accuracy_train.append(avg_acc)  


    scheduler.step()
    act_label=[]
    pre_label=[]
    test_loss=0
    test_batch_count=0
    with torch.no_grad():
        for dot,label in test_dataloader:
            Pred1 = model(dot)
            _, predicted = torch.max(Pred1, 1)
            act_label.extend(label.cpu().numpy())  
            losses1 = loss_fn(Pred1,label) 
            pre_label.extend(predicted.cpu().numpy())
            test_loss += losses1.item()
            test_batch_count += 1
        accuracy = accuracy_score(act_label,pre_label)
        avg_test_loss = test_loss / test_batch_count
        accuracy_test.append(accuracy)
        losses_test.append(avg_test_loss)
    print(f"Epoch [{epoch + 1}/{epochs}], Val Loss: {avg_test_loss:.4f}, Val Acc: {accuracy:.4f}")
Fig = plt.figure(figsize=(8, 10))
plt.subplot(2, 1, 1)
plt.plot(range(epochs),losses_train,label="Train")
plt.plot(range(epochs),losses_test,label="test")
plt.ylabel('loss')
plt.xlabel('epoch')
plt.legend()

plt.subplot(2, 1, 2)
plt.plot(range(epochs),accuracy_test,label="test")
plt.plot(range(epochs),accuracy_train,label="Train")
plt.ylabel('accuracy')
plt.xlabel('epoch')
plt.legend()
plt.tight_layout()
plt.show()



#热力图绘制

x_min, x_max = x[:, 0].min() - 0.5,x[:, 0].max() + 0.5
y_min, y_max = x[:, 1].min() - 0.5, x[:, 1].max() + 0.5
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200),
                         np.linspace(y_min, y_max, 200))

grid_tensor = torch.FloatTensor(np.c_[xx.ravel(), yy.ravel()])
grid_tensor=grid_tensor.to('cuda:0')
model.eval()
replacement=[]
with torch.no_grad():
    Pred2 = model(grid_tensor)
    probabilities = torch.softmax(Pred2, dim=1)  
    replacement=probabilities[:,1]
    Pred2= replacement.cpu().numpy().reshape(xx.shape)  
    
    plt.figure(figsize=(10, 8))
    contour = plt.contourf(xx, yy, Pred2, alpha=0.8, cmap=plt.cm.RdYlBu, levels=50)
    plt.colorbar(contour, label='the rate of the sample')
    plt.contour(xx, yy, Pred2, levels=[0.5], colors='black', linewidths=2)
    plt.scatter(x[y==0, 0], x[y==0, 1], c='red')
    plt.scatter(x[y==1, 0], x[y==1, 1], c='blue')
    plt.xlabel('feature 1')
    plt.ylabel('festure 2')

    plt.grid(True, alpha=0.3)
    plt.show()
   