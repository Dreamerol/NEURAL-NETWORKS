import numpy as np

#Activation function
def sigmoid(x):
    return 1/(1 + np.exp(-x))

def sigmoid_derivative(x):
    return sigmoid(x)*(1-sigmoid(x))

def Relu(x):
    if x >= 0:
        return x
    else:
        return 0
    
def Relu_deriv(x):
    if x >= 0:
        return 1
    else:
        return 0

def tanh(x):
    return np.tanh(x)

def tanh_deriv(x):
    return 1 - np.tanh(x)**2

def identity(x):
    return x

def identity_deriv(x):
    return 1

activation_functions = {
    sigmoid : sigmoid_derivative,
    Relu: Relu_deriv,
    tanh: tanh_deriv,
    identity: identity_deriv
}
   
class Neuron:
    def __init__(self, n_inputs, activation):
        self.activation = activation
        self.activation_derivative = activation_functions[activation]
        self.weights = np.random.randn(n_inputs)
        self.bias = np.random.randn()
        self.output = 0
        self.delta = 0

    def forward(self, inputs):
        self.inputs = np.array(inputs)
        self.z = np.dot(self.weights, self.inputs) + self.bias # the value before the activation function
        self.output = self.activation(self.z)
        return self.output
    
    def compute_delta(self, target=None, next_weights=None, next_deltas=None):
        if target is not None:
            # Output layer
            self.delta = (self.output - target) * self.activation_derivative(self.z)
        else:
            # when we are in the hidden layer we get the deltas from the nth layer
            # and multiply it by the matrix with weights - so to see the contribution
            # of each neuron to the loss
            self.delta = self.activation_derivative(self.z)*np.dot(next_weights, next_deltas)
    
    def update_weights(self, learning_rate):
        self.weights -= learning_rate * self.delta * self.inputs
        self.bias -= learning_rate * self.delta


class DenseLayer:
    def __init__(self, n_neurons, n_inputs, activation):
        self.neurons = [Neuron(n_inputs, activation) for _ in range(n_neurons)]
    
    def forward(self, inputs):
        outputs = [neuron.forward(inputs) for neuron in self.neurons]
        self.outputs = outputs
        return outputs
    
    def compute_deltas(self, targets=None, next_layer=None):
        if targets is not None:
            for i, neuron in enumerate(self.neurons):
                neuron.compute_delta(target=targets[i])
        else:
            for i, neuron in enumerate(self.neurons):
                next_weights = np.array([n.weights[i] for n in next_layer.neurons])
                next_deltas = np.array([n.delta for n in next_layer.neurons])
                neuron.compute_delta(next_weights=next_weights, next_deltas=next_deltas)

    def update_weights(self, learning_rate):
        for neuron in self.neurons:
            neuron.update_weights(learning_rate)

class NeuralNetwork:
    def __init__(self, layers_info, n_input):
        self.layers = []
        input_size = n_input
        for n_neurons, activation in layers_info:
            layer = DenseLayer(n_neurons, input_size, activation)
            self.layers.append(layer)
            input_size = n_neurons

    def forwardNN(self, inputs):
        result = inputs
        for layer in self.layers:
            result = layer.forward(result)
        return result
    
    def backpropagation(self, targets, learning_rate):
        self.layers[-1].compute_deltas(targets=targets)
        for i in (range(len(self.layers) - 2,-1, -1)):
            self.layers[i].compute_deltas(next_layer=self.layers[i+1])
        for layer in self.layers:
            layer.update_weights(learning_rate)


#advanced implementation - more than two classes
#the last layer gives probabilities /softmax/, the loss is cross-entropy and the weights are changed with Adam
def softmax_func(output):
    exp_values = np.exp(np.array(output) - np.max(output)) # we subtract the max, so the exp does not become too big
    return exp_values/np.sum(exp_values)

class NeuralNetwork2(NeuralNetwork):
    def __init__(self, layers_info, n_input):
        super().__init__(layers_info, n_input)
        self.step = 0
        # Adam keeps two averages for each weight and for the bias, which is the last element
        for neuron in self.all_neurons():
            neuron.m = np.zeros(len(neuron.weights) + 1) # average of the gradients - the direction
            neuron.v = np.zeros(len(neuron.weights) + 1) # average of the squared gradients - how big they are

    def all_neurons(self):
        return [neuron for layer in self.layers for neuron in layer.neurons]

    def forwardNN(self, inputs):
        return softmax_func(super().forwardNN(inputs))

    def loss(self, inputs, target):
        return -np.sum(np.array(target)*np.log(self.forwardNN(inputs)))

    def compute_deltas(self, inputs, target):
        probabilities = self.forwardNN(inputs)
        # for softmax with cross-entropy the derivative by the last layer is simply probabilities - target
        for neuron, p, y in zip(self.layers[-1].neurons, probabilities, target):
            neuron.delta = p - y
        for i in range(len(self.layers) - 2, -1, -1):
            self.layers[i].compute_deltas(next_layer=self.layers[i+1])

    def ADAM_optimization(self, inputs, target, learning_rate, beta1=0.9, beta2=0.999, eps=1e-8):
        self.compute_deltas(inputs, target)
        self.step += 1
        for neuron in self.all_neurons():
            gradient = np.append(neuron.delta*neuron.inputs, neuron.delta)
            neuron.m = beta1*neuron.m + (1 - beta1)*gradient
            neuron.v = beta2*neuron.v + (1 - beta2)*gradient**2
            # in the beginning the averages are close to zero, so we correct them
            m = neuron.m/(1 - beta1**self.step)
            v = neuron.v/(1 - beta2**self.step)
            change = learning_rate*m/(np.sqrt(v) + eps)
            neuron.weights -= change[:-1]
            neuron.bias -= change[-1]


if __name__ == '__main__':
    samples_inputs = [[0,0,1], [1,1,1]]
    samples_outputs = [[0], [1]]
    NN = NeuralNetwork([
        (2, tanh),
        (1, sigmoid)
    ], n_input=3)

    for epoch in range(201):
        loss = 0
        for x, y in zip(samples_inputs, samples_outputs):
            output = NN.forwardNN(x)
            loss += 0.5 * sum((np.array(output) - np.array(y))**2)
            NN.backpropagation(y, learning_rate=0.5)
        if epoch % 20 == 0:
            print(f"Epoch {epoch}, Loss: {loss}")

    samples_inputs2 = [[-9,6,6], [3,5,8], [0,0,1]]
    samples_outputs2 = [[0,1,0], [1,0,0], [0,0,1]]
    NN2 = NeuralNetwork2([(4, tanh), (3, identity)], n_input=3)
    for epoch in range(201):
        loss = sum(NN2.loss(x, y) for x, y in zip(samples_inputs2, samples_outputs2))
        for x, y in zip(samples_inputs2, samples_outputs2):
            NN2.ADAM_optimization(x, y, learning_rate=0.05)
        if epoch % 20 == 0:
            print(f"Second network, epoch {epoch}, Loss: {loss}")
    for x, y in zip(samples_inputs2, samples_outputs2):
        print(np.round(NN2.forwardNN(x), 2), y)
