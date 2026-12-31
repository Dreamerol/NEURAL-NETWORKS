#zad 2
#Here the struct is a bit different 
#[x] -> f -> ax + b -> sigmoid -> g -> c*delta(ax+b) + d -> sigmoid -> finally we get delta(c*delta(ax+b) + d)
#we have four parameters

import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

x2 = np.linspace(-25, 25, 101)
#the output is between 0 and 1, so the target values come from the same network with a = 3, b = -2, c = 2, d = -1
y2 = sigmoid(2*sigmoid(3*x2-2) - 1)

#small starting values, because with big ones the derivative of the sigmoid is close to zero
a = 1
b = 0
c = 1
d = 0
def f(x):
  return a*x + b

def g(x):
  return c*x + d

def sigmoid_derivative(x):
  return sigmoid(x)*(1-sigmoid(x))

#so analogically we calculate the derivatives by all parameters


#(1/(n+1))*2(yi-delta(c*delta(f(xi)) + d))*(-delta'(g(delta(f(xi)))))*g' by d g' by a will give us *delta(f(xi))*f' by a which is c*delta'(f(xi))*f'(xi) and f' by a is xi
def derivative_MSE_a(x_values, y_values):
  n = len(y_values)
  suma = 0
  for i in range(n):
    suma += ((y_values[i] - sigmoid(c*sigmoid(a*x_values[i] + b) + d))*sigmoid_derivative(c*sigmoid(a*x_values[i] + b) + d)*c*sigmoid_derivative(a*x_values[i] + b)*x_values[i])
  return -2/(n+1) * suma

#(1/(n+1))*2(yi-delta(c*delta(f(xi)) + d))*(-delta'(g(delta(f(xi)))))*g' by d g' by b will give us *delta(f(xi))*f' by b which is c*delta'(f(xi))*f'(xi) and f' by b is one
def derivative_MSE_b(x_values, y_values):
  n = len(y_values)
  suma = 0
  for i in range(n):
    suma += ((y_values[i] - sigmoid(c*sigmoid(a*x_values[i] + b) + d))*sigmoid_derivative(c*sigmoid(a*x_values[i] + b) + d)*c*sigmoid_derivative(a*x_values[i] + b))
  return -2/(n+1) * suma

#(1/(n+1))*2(yi-delta(c*delta(f(xi)) + d))*(-delta'(g(delta(f(xi)))))*g' by d g' by c will give us *delta(f(xi))
def derivative_MSE_c(x_values, y_values):
  n = len(y_values)
  suma = 0
  for i in range(n):
    suma += ((y_values[i] - sigmoid(c*sigmoid(a*x_values[i] + b) + d))*sigmoid_derivative(c*sigmoid(a*x_values[i] + b) + d)*sigmoid(a*x_values[i] + b))

  return -2/(n+1) * suma 

#(1/(n+1))*2(yi-delta(c*delta(f(xi)) + d))*(-delta'(g(delta(f(xi)))))*g' by d g' by d is one
def derivative_MSE_d(x_values, y_values):
  n = len(y_values)
  suma = 0
  for i in range(n):
    suma += ((y_values[i] - sigmoid(c * sigmoid(a * x_values[i] + b) + d))* sigmoid_derivative(c * sigmoid(a * x_values[i] + b) + d))

  return -2 / (n + 1) * suma

def MSE(x_values, y_values):
  n = len(y_values)
  return (1/(n+1))*sum([(y_values[i] - sigmoid(c*sigmoid(a*x_values[i] + b) + d))**2 for i in range(len(y_values))])

learning_rate = 0.5
if __name__ == '__main__':
  for i in range(3001):
    if i % 300 == 0:
      print(i, MSE(x2, y2))
    #we calculate all the derivatives before we change the weights
    da, db = derivative_MSE_a(x2, y2), derivative_MSE_b(x2, y2)
    dc, dd = derivative_MSE_c(x2, y2), derivative_MSE_d(x2, y2)
    a -= learning_rate*da
    b -= learning_rate*db
    c -= learning_rate*dc
    d -= learning_rate*dd
  #the loss is close to zero, although a and b are still on the way to 3 and -2
  print(a, b, c, d)
