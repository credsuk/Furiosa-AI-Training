import torch

x = torch.tensor(2.0)
w = torch.tensor(3.0, requires_grad=True) # requires_grad = 기울기 값을 넣어둘꺼야?
b = torch.tensor(1.0, requires_grad=True)

y1 = x * w + b # 순전파

print(y1) # tensor(7., grad_fn=<AddBackward0>) 그라디언트 대기타고 있다 / 불필요한 메모리가 따라다닌다

with torch.no_grad():
    y2 = x * w + b

print(y2) # tensor(7.)




