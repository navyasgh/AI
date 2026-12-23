# Micrograd
Micrograd is a tiny autograd (automatic gradient) engine. It implements backpropagation. 
Backpropagation is an algorithm that allows to efficiently evaluate a gradient of a loss function
wrt to the weights of a neural network. We can iteratively tune the weights of that neural network
to minimize the loss function and improve the accuracy of a network.
from micrograd.engine import Value

```
a = Value(-4.0)
b = Value(2.0)
c = a + b
d = a * b + b**3
c += c + 1
c += 1 + c + (-a)
d += d * 2 + (b + a).relu()
d += 3 * d + (b - a).relu()
e = c - d
f = e**2
g = f / 2.0
g += 10.0 / f
print(f'{g.data:.4f}') # prints 24.7041, the outcome of this forward pass
g.backward()
print(f'{a.grad:.4f}') # prints 138.8338, i.e. the numerical value of dg/da
print(f'{b.grad:.4f}') # prints 645.5773, i.e. the numerical value of dg/db
```

Here we are building a mathematical expression that has 2 inputs a and b which are -4.0 and 2.0 respectively wrapped in value object that we are going to build as a part of micrograd.
