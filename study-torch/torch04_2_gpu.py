import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

USE_CUDA = torch.cuda.is_available() # 상수 고정값
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')
print('torch :', torch.__version__, '사용 DEVICE : ', DEVICE)

#1. 데이터
x = np.array([1,2,3,])
y = np.array([1,2,3,])

# x = torch.FloatTensor(x)
# print(x)        # tensor([1., 2., 3.])
# print(x.shape)  # torch.Size([3]) / 벡터 
# print(x.size()) # torch.Size([3]) / 토치에서는 사이즈 많이 사용함

# reshape 대신에 토치에서는 FloatTensor 이걸 많이 쓴다 
# 근데 FloatTensor도 조금 옛날 방식이다 지금 방식은 tensor
x = torch.FloatTensor(x).unsqueeze(1).to(DEVICE) # GPU에서 사용할 수 있는 데이터로 변경
y = torch.FloatTensor(y).unsqueeze(1).to(DEVICE) # GPU에서 사용할 수 있는 데이터로 변경
# print(x)
# print(x.shape)  # torch.Size([3, 1])
# print(x.size()) # torch.Size([3, 1])

# 요즘은 이거 쓴다
# tensor을 넣고 데이터 타입을 정의한다
# x = torch.tensor(x, dtype=torch.float32).unsqueeze(1)
# y = torch.tensor(y, dtype=torch.float32).unsqueeze(1)


#2. 모델 구성
# model = Sequential()
# model.add(Dense(1, input_dim=1)) # 아웃풋, 인풋
# 예전에 이거를 파이토치에서는 이렇게 한다
model = nn.Linear(1, 1).to(DEVICE) # 인풋, 아웃풋 / 토치는 반대다


#3. 컴파일, 훈련
# model.compile(loss='mse', optimizer='adam')
criterion = nn.MSELoss() # loss를 criterion 으로 많이 부른다
optimizer = optim.Adam(model.parameters(), lr=0.04)
# optimizer = optim.SGD(model.parameters(), lr=0.01) # 모델이 작으니깐 SGD로 바꾼다

# 컴파일 함수, 순전파를 만든다
def train(model, criterion, optimizer, x, y):
    # model.train() 디폴트가 model.train() / 이건 훈련 모드
    optimizer.zero_grad()
    
    hypothesis = model(x) # Linear(1, 1) / 순전파 > 예측값이 갱신(y^) / y_predict

    loss = criterion(hypothesis, y) # 예측값, 원값 / loss=mse() / 시그마(y-hypothesis)^2/n

    ## 여기서부터 역전파 ##
    loss.backward() # 이건 가중치 갱신이 아니라 가중치 계산 까지다 / 기울기(gradient)값까지만 계산.
    # 웨이트와 기울기는 다르다
    # 웨이티는 w / 기울기는 로스를 웨이트로 미분한놈
    
    optimizer.step() # 가중치 갱신이 들어간다

    return loss.item() # 뒤에 있는 자료형을 제외하기 위해 사용한다
    # 여기까지는 1번돌면 그냥 1에포

epochs = 700
for epoch in range(1, epochs + 1):
    loss = train(model, criterion, optimizer, x, y)
    print("epoch : {}, loss: {}".format(epoch, loss))



#4. 평가, 예측
# loss = model.evaluate(x, y)

# evaluate 함수 생성 훈련처럼
# 평가는 순전파라 optimizer가 없다
def evaluate(model, criterion, x, y):
    # model안에 eval() 메소드가 있다
    # 드롭아웃과 배치노멀제이션을 제외 한다
    model.eval() # 평가 모드

    # 지금 이코드에서는 문제가 없지만 그라디언트 갱신이 있을 수 있으니 통상적으로 이렇게 사용한다
    with torch.no_grad():
        y_predict = model(x) # 순전파
        loss2 = criterion(y_predict, y)  # 예측값, 원값 

    return loss2.item()


last_loss = evaluate(model, criterion, x, y)
print("최종 Loss : ", last_loss)

# 이미 학습이 되어 있는 모델 그래서 predict값
result = model(torch.Tensor([[4]]).to(DEVICE))
print("4의 예측값 : ", result)
print("4의 예측값 : ", result.item())

# 최종 Loss :  2.368475898804727e-14
# 4의 예측값 :  tensor([[4.0000]], device='cuda:0', grad_fn=<AddmmBackward0>)
# 4의 예측값 :  4.000000476837158