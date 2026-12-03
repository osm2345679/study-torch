# study 8-4 카피
# 7 카피

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')
print(f"torch : {torch.__version__}, 사용 DEVICE : {DEVICE}")   # torch : 2.15.0+cu132, 사용 DEVICE : cuda

#1. 데이터
x = np.array(range(10))
y = np.array([[1,2,3,4,5,6,7,8,9,10],
              [10,9,8,7,6,5,4,3,2,1],
              [9,8,7,6,5,4,3,2,1,0]]).transpose()
# print(x.shape, y.shape) # (10,) (10, 3)

#################### Standard Scaling ####################
mean = np.mean(x, axis=0)
std = np.std(x, axis=0)
new_x = (x - mean) / std
##########################################################

x = torch.FloatTensor(new_x).unsqueeze(1).to(DEVICE)
# print(x.shape)  # torch.Size([10, 3])
# print(x.size()) # torch.Size([10, 3])

y = torch.FloatTensor(y).to(DEVICE)
# print(y.size()) # torch.Size([10, 2])

#2. 모델 구성
# model = Sequential()
# model.add(Dense(1, input_dim=1))  # 아웃풋, 인풋
# model = nn.Linear(1, 1).to(DEVICE) # 인풋, 아웃풋
model = nn.Sequential(
    nn.Linear(1, 5),
    nn.Linear(5, 4),
    nn.Linear(4, 3),
    nn.Linear(3, 3),
).to(DEVICE)

#3. 컴파일, 훈련
# model.compile(loss='mse', optimizer='adam')
criterion = nn.MSELoss()
# optimizer = optim.Adam(model.parameters(), lr=0.01)
optimizer = optim.SGD(model.parameters(), lr=0.01)

def train(model, criterion, optimizer, x, y):
    # model.train() # 디폴트라 뭐 안했으면 입력 안해도 됨.
    optimizer.zero_grad()

    hypothesis = model(x)

    loss = criterion(hypothesis, y) # loss = mse().

    loss.backward() # 기울기(gradient) 값 까지만 계산

    optimizer.step()    # 가중치 갱신

    return loss.item()

epochs = 100
for epoch in range(1, epochs+1):
    loss = train(model, criterion, optimizer, x, y)
    # print(f"epoch: {epoch}, loss: {loss}")

#4. 평가, 예측
# loss = model.evalutate(x, y)
def evaluate(model, criterion, x, y):
    model.eval()    # 평가 모드

    with torch.no_grad():
        y_predict = model(x)
        loss2 = criterion(y_predict, y)

    return loss2.item()

last_loss = evaluate(model, criterion, x, y)
print("최종 loss :", last_loss)

train_x = np.array([[10]])
train_x = (train_x - mean) / std    # standard scaling

train_x = torch.Tensor(train_x).to(DEVICE)
# print(train_x.size())

with torch.no_grad():
    result = model(train_x).cpu().numpy()
print("[9, 30, 210]의 예측값 :", result)
# print("4의 예측값 :", result.item())    # item 붙여줘야 텐서에서 스칼라값만 가져옴.

# Results
# torch : 2.15.0+cu132, 사용 DEVICE : cuda
# 최종 loss : 0.000532061152625829
# [9, 30, 210]의 예측값 : [[10.994392    0.05930704 -1.0591156 ]]

################ 힌트 ###############
# 1. with torch.no_grad()
    # .cpu().numpy()

# 2. .detach().cpu().numpy()
####################################