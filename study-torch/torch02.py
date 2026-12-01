import torch

# .cuda()를 붙이지 않으면 CPU연산이고 붙이면 GPU연산을 한다
# 그래서 무조건 붙여야 한다
a = torch.tensor([1., 2., 3.]).cuda()
b = torch.tensor([4., 5., 6.]).cuda()

c = a + b

# cuda() 없을때 / cuda() 있을때
print(a) # tensor([1., 2., 3.]) / tensor([1., 2., 3.], device='cuda:0')
print(b) # tensor([4., 5., 6.]) / tensor([4., 5., 6.], device='cuda:0')
print(c) # tensor([5., 7., 9.]) / tensor([5., 7., 9.], device='cuda:0')
print(c.device) # cpu / cuda:0

