import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

#1. 데이터
x = np.array([1, 2, 3])
y = np.array([1, 2, 3])

# x = torch.FloatTensor(x)
# print(x)    # tensor([1., 2., 3.])
# print(x.shape)  # torch.Size([3])
# print(x.size()) # torch.Size([3])

x = torch.FloatTensor(x).unsqueeze(1)   # 1번째에 차원 추가
# print(x)
# # tensor([[1.],
# #         [2.],
# #         [3.]])
# print(x.shape)  # torch.Size([3, 1])
# print(x.size()) # torch.Size([3, 1])

y = torch.FloatTensor(y).unsqueeze(1)
# print(y.size()) # torch.Size([3, 1])

# 최근 방식
# x = torch.tensor(x, dtype=torch.float32)
# y = torch.tensor(y, dtype=torch.float32)
# print(x)
# print(x.size())
# tensor([[1.],
#         [2.],
#         [3.]])
# torch.Size([3, 1])

#2. 모델 구성
# model = Sequential()
# model.add(Dense(1, input_dim=1))  # 아웃풋, 인풋
model = nn.Linear(1, 1) # 인풋, 아웃풋

#3. 컴파일, 훈련
# model.compile(loss='mse', optimizer='adam')
criterion = nn.MSELoss()
# optimizer = optim.Adam(model.parameters(), lr=0.01)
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
    loss = train(model, criterion, optimizer, x, y)
    print(f"epoch: {epoch}, loss: {loss}")

# Results
# epoch: 1, loss: 0.27015331387519836
# epoch: 2, loss: 0.22072796523571014
# epoch: 3, loss: 0.1816253513097763
# ...
# epoch: 99, loss: 0.021897688508033752
# epoch: 100, loss: 0.021792545914649963