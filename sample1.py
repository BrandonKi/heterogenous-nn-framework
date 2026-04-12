import numpy as np
import nn
import time

np.random.seed(1234567)

def np2dim_idx_val(x):
  return x.shape, np.argwhere(x != 0), x[x.nonzero()]

N = 3
M = 5
P = 7

# N = 32
# M = 32
# P = 32

# N = 64
# M = 64
# P = 32

# N = 128
# M = 128
# P = 128

# N = 256
# M = 128
# P = 128

threshold = 0.5

x = np.random.normal(size=[N,M])
x[np.abs(x) < threshold] = 0
y = np.random.normal(size=[M,P])
y[np.abs(y) < threshold] = 0
z = np.random.normal(size=[P,1])
z[np.abs(z) < threshold] = 0

xdims,xidx,xval = np2dim_idx_val(x)
ydims,yidx,yval = np2dim_idx_val(y)
zdims,zidx,zval = np2dim_idx_val(z)

start = time.time()

tensor_x = nn.Tensor(xdims,xidx,xval)
tensor_y = nn.Tensor(ydims,yidx,yval)
tensor_z = nn.Tensor(zdims,zidx,zval)
res = tensor_x.matmul(tensor_y).relu().matmul(tensor_z)
res.print()

end = time.time()
print(str(end - start) + ' seconds')

