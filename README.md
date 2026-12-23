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

Here we are building a mathematical expression that has 2 inputs a and b which 
are -4.0 and 2.0 respectively wrapped in value object that we are going to build 
as a part of micrograd. So this value object is going to wrap the values 
themselves and then we are going to build a mathematical expression here where
a and b are transformed into c and eventually d, e, f, g.
Some of the functionality of micrograd and the operation it supports so you can 
add value objects, multiply them, raise them to a constant power, offset by one 
negate squash at zero, square, divide by constant etc.
So we are building out an expression graph with 2 inputs a and b and we are 
creating an output value of g and micrograd in the background will build this
entire mathematical expression so it will for example know that c is also a value,
c was a result of an addition operation and the child nodes of c are a and b and 
will maintain pointers to a and b value objects so we know exactly how all this 
is laid out and then not only can we do forward pass where we look at the value 
of g and access that using the dot data attribute and so the output of the 
forward pass, the value of g is 24.7 but we can also initialize back propagation 
at the node g. 
Backpropagation is going to start at g and it's going to go backwards through 
that expression graph and its going to recursively apply the chain rule. This 
allows us to evaluate the derivative of g wrt to all the internal nodes like e, 
d, c and the inputs a and b.
The derivative of g wrt to a happens to be 138 and wrt to b is 645. This tells us 
how a and b are affecting g. So, if nudge a and make it slightly larger 138 is telling us that g will grow in the slope of that growth.
