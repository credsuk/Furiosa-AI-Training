import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


USE_CUDA = torch.cuda.is_available() # 상수 고정값
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')
print('torch :', torch.__version__, '사용 DEVICE : ', DEVICE)

#1. 데이터
x = np.array(range(10))

y = np.array([
    [1,2,3,4,5,6,7,8,9,10], 
    [10,9,8,7,6,5,4,3,2,1],
    [9,8,7,6,5,4,3,2,1,0]
]).T


x = torch.FloatTensor(x).unsqueeze(1).to(DEVICE) # GPU에서 사용할 수 있는 데이터로 변경
y = torch.FloatTensor(y).to(DEVICE) # GPU에서 사용할 수 있는 데이터로 변경

########################## Standard Scaling ##########################
# 땡겨와서 써도 되지만 만들어 보자
x_mean = torch.mean(x) # 평균
x_std = torch.std(x) # 표준 편차
x = (x - x_mean) / x_std
######################################################################


#2. 모델 구성
# model = nn.Linear(1, 1).to(DEVICE) # 인풋, 아웃풋 / 토치는 반대다
model = nn.Sequential(
    nn.Linear(1, 5),
    nn.Linear(5, 10),
    nn.Linear(10, 5),
    nn.Linear(5, 3),
).to(DEVICE)


#3. 컴파일, 훈련
criterion = nn.MSELoss() # loss를 criterion 으로 많이 부른다
optimizer = optim.Adam(model.parameters(), lr=0.06)

# 컴파일 함수, 순전파를 만든다
def train(model, criterion, optimizer, x, y):
    optimizer.zero_grad()
    
    hypothesis = model(x) # Linear(1, 1) / 순전파 > 예측값이 갱신(y^) / y_predict
    loss = criterion(hypothesis, y) # 예측값, 원값 / loss=mse() / 시그마(y-hypothesis)^2/n
    loss.backward() # 이건 가중치 갱신이 아니라 가중치 계산 까지다 / 기울기(gradient)값까지만 계산.
    optimizer.step() # 가중치 갱신이 들어간다

    return loss.item() # 뒤에 있는 자료형을 제외하기 위해 사용한다

epochs = 700
for epoch in range(1, epochs + 1):
    loss = train(model, criterion, optimizer, x, y)
    print("epoch : {}, loss: {}".format(epoch, loss))


#4. 평가, 예측
def evaluate(model, criterion, x, y):
    model.eval() # 평가 모드

    with torch.no_grad():
        y_predict = model(x) # 순전파
        loss2 = criterion(y_predict, y).cpu().numpy()  # 예측값, 원값 
    
    return loss2.item()


last_loss = evaluate(model, criterion, x, y)
print("최종 Loss : ", last_loss)


x_test = (torch.Tensor([[10]]).to(DEVICE) - x_mean) / x_std
result = model(x_test)
print("예측값 : ", result.detach().cpu().numpy())

# 최종 Loss :  2.7519321457031287e-12
# 예측값 :  [[10.000000953674316, 0.9999986886978149]]