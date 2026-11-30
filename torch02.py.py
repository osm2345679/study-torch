import torch

a = torch.tensor([1., 2., 3.]).cuda()
b = torch.tensor([4., 5., 6.]).cuda()

c = a + b

print(a)    # tensor([1., 2., 3.])
print(b)    # tensor([4., 5., 6.])
print(c)    # tensor([5., 7., 9.])
print(c.device) # cpu

# Result

# tensor([1., 2., 3.])
# tensor([4., 5., 6.])
# tensor([5., 7., 9.])
# cpu

# tensor([1., 2., 3.], device='cuda:0')
# tensor([4., 5., 6.], device='cuda:0')
# tensor([5., 7., 9.], device='cuda:0')
# cuda:0
