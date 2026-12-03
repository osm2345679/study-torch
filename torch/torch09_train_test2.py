# study 9-3 데이터 카피
# 9-1 카피

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from sklearn.model_selection import train_test_split

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')

#1. 데이터
x = np.array([1,2,3,4,5,6,7,8,9,10])
y = np.array([1,2,3,4,5,6,7,8,9,10])

x_train, x_test, y_train, y_test = train_test_split(
    x, y,
    # train_size=0.7,
    test_size=0.3,  # 디폴트는 0.25. train_size와 합쳐서 1 이하인 건 문제 없지만 1 초과는 에러남.
    shuffle=True,   # 디폴트는 True
    random_state=42 # 지정 안하면 코드 실행될 때마다 train, test 리스트가 바뀜.
)

# standard scaler
mean = np.mean(x_train, axis=0)
std = np.std(x_train, axis=0)
x_train = (x_train - mean) / std
x_test = (x_test - mean) / std

x_train = torch.FloatTensor(x_train).unsqueeze(1).to(DEVICE)
x_test = torch.FloatTensor(x_test).unsqueeze(1).to(DEVICE)
y_train = torch.FloatTensor(y_train).unsqueeze(1).to(DEVICE)
y_test = torch.FloatTensor(y_test).unsqueeze(1).to(DEVICE)

#2. 모델 구성
model = nn.Sequential(
    nn.Linear(1, 1)
).to(DEVICE)

#3. 컴파일, 훈련
criterion = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr=0.01)

def train(model, criterion, optimizer, x, y):
    optimizer.zero_grad()

    hypothesis = model(x)

    loss = criterion(hypothesis, y)

    loss.backward()

    optimizer.step()

    return loss.item()

epochs = 100
for epoch in range(1, epochs+1):
    loss = train(model, criterion, optimizer, x_train, y_train)

#4. 평가, 예측
def predict(model, criterion, x, y):
    model.eval()

    with torch.no_grad():
        y_predict = model(x)
        loss2 = criterion(y, y_predict)

    return loss2.item()

last_loss = predict(model, criterion, x_test, y_test)
print("최종 loss :", last_loss)

with torch.no_grad():
    result = model(x_test).cpu().numpy()
print("x_test의 예측값 :", result)

# Result
# 최종 loss : 0.608173131942749
# x_test의 예측값 : [[7.9096293]
#  [1.7157904]
#  [5.255127 ]]