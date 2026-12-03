# 7 카피

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')
print(f"torch : {torch.__version__}, 사용 DEVICE : {DEVICE}")   # torch : 2.15.0+cu132, 사용 DEVICE : cuda

#1. 데이터
x = np.array([[1,2,3,4,5,6,7,8,9,10],
              [1, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.5, 1.4, 1.3],
              [9,8,7,6,5,4,3,2,1,0]
              ]).T
y = np.array([1,2,3,4,5,6,7,8,9,10])

x = torch.FloatTensor(x).to(DEVICE)
# print(x)    # tensor([1., 2., 3.])
# print(x.shape)  # torch.Size([3])
# print(x.size()) # torch.Size([3])


# x = torch.FloatTensor(x).unsqueeze(1).to(DEVICE)   # 1번째에 차원 추가
# print(x)
# # tensor([[1.],
# #         [2.],
# #         [3.]])
# print(x.shape)  # torch.Size([3, 1])
# print(x.size()) # torch.Size([3, 1])

y = torch.FloatTensor(y).unsqueeze(1).to(DEVICE)
# print(y.size()) # torch.Size([3, 1])
# exit()
# 최근 방식
# x = torch.tensor(x, dtype=torch.float32)
# y = torch.tensor(y, dtype=torch.float32)
# print(x)
# print(x.size())
# tensor([[1.],
#         [2.],
#         [3.]])
# torch.Size([3, 1])


#################### Standard Scaling ####################
x_mean = torch.mean(x)
x_std = torch.std(x)
x = (x - x_mean) / x_std
##########################################################


#2. 모델 구성
# model = Sequential()
# model.add(Dense(1, input_dim=1))  # 아웃풋, 인풋
# model = nn.Linear(1, 1).to(DEVICE) # 인풋, 아웃풋
model = nn.Sequential(
    nn.Linear(3, 5),
    nn.Linear(5, 4),
    nn.Linear(4, 3),
    nn.Linear(3, 2),
    nn.Linear(2, 1)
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

train_x = torch.Tensor([[10, 1.3, 0]]).to(DEVICE)
train_x = (train_x - x_mean) / x_std
# print(train_x.shape)    # torch.Size([1, 3])

result = model(train_x)
# print("[10, 1.3, 0]의 예측값 :", result)
print("[10, 1.3, 0]의 예측값 :", result.item())    # item 붙여줘야 텐서에서 스칼라값만 가져옴.

# Results
# torch : 2.15.0+cu132, 사용 DEVICE : cuda
# 최종 loss : 0.00046529844985343516
# [10, 1.3, 0]의 예측값 : 10.039104461669922