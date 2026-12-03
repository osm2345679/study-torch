# study 9-1 데이터 카피
# 8-3 카피

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')
print(f"torch : {torch.__version__}, 사용 DEVICE : {DEVICE}")   # torch : 2.15.0+cu132, 사용 DEVICE : cuda

#1. 데이터
x = np.array([1,2,3,4,5,6,7,8,9,10])
y = np.array([1,2,3,4,5,6,7,8,9,10])

x_train = np.array([1,2,3,4,5,6,7])
y_train = np.array([1,2,3,4,5,6,7])

x_test = np.array([8,9,10])
y_test = np.array([8,9,10])

#################### Standard Scaling ####################
mean = np.mean(x_train, axis=0)
std = np.std(x_train, axis=0)
x_train = (x_train - mean) / std
x_test = (x_test - mean) / std
##########################################################

x_train = torch.FloatTensor(x_train).unsqueeze(1).to(DEVICE)
y_train = torch.FloatTensor(y_train).unsqueeze(1).to(DEVICE)

x_test = torch.FloatTensor(x_test).unsqueeze(1).to(DEVICE)
y_test = torch.FloatTensor(y_test).unsqueeze(1).to(DEVICE)

#2. 모델 구성
model = nn.Sequential(
    nn.Linear(1, 5),
    nn.Linear(5, 4),
    nn.Linear(4, 3),
    nn.Linear(3, 2),
    nn.Linear(2, 1),
).to(DEVICE)

#3. 컴파일, 훈련
criterion = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr=0.01)

def train(model, criterion, optimizer, x, y):
    optimizer.zero_grad()

    hypothesis = model(x)

    loss = criterion(hypothesis, y) # loss = mse().

    loss.backward() # 기울기(gradient) 값 까지만 계산

    optimizer.step()    # 가중치 갱신

    return loss.item()

epochs = 100
for epoch in range(1, epochs+1):
    loss = train(model, criterion, optimizer, x_train, y_train)
    # print(f"epoch: {epoch}, loss: {loss}")

#4. 평가, 예측
# loss = model.evalutate(x, y)
def evaluate(model, criterion, x, y):
    model.eval()    # 평가 모드

    with torch.no_grad():
        y_predict = model(x)
        loss2 = criterion(y_predict, y)

    return loss2.item()

last_loss = evaluate(model, criterion, x_test, y_test)
print("최종 loss :", last_loss)

with torch.no_grad():
    result = model(x_test).cpu().numpy()
print("x_test의 예측값 :", result)

# Results
# torch : 2.15.0+cu132, 사용 DEVICE : cuda
# 최종 loss : 2.1221543619609484e-11
# x_test의 예측값 : [[7.999997]
#  [8.999995]
#  [9.999994]]

################ 힌트 ###############
# 1. with torch.no_grad()
    # .cpu().numpy()

# 2. .detach().cpu().numpy()
####################################