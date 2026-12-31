'''
Checks of the networks written only with NumPy: python tests/test_networks.py

The idea of the gradient checks: we change one weight a little, look how much the loss changes
and compare this with the derivative from our formula. If the formula is right, both are equal.
'''
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import backpropagation_task1 as task1
import backpropagation_task2 as task2
import backpropagation_task3 as task3
import Convolutional_neural_network as cnn
import Neural_Network_from_scratch as nn
import RNN_from_scratch as rnn

STEP = 1e-5


def numeric_gradient(loss, weights):
    # weights is a NumPy array which the network uses, so the change is seen by the loss function
    result = np.zeros_like(weights)
    for i in np.ndindex(weights.shape):
        value = weights[i]
        weights[i] = value + STEP
        bigger = loss()
        weights[i] = value - STEP
        smaller = loss()
        weights[i] = value
        result[i] = (bigger - smaller) / (2 * STEP)
    return result


def check_task(task, names, loss, x, y):
    for name in names:
        value = getattr(task, name)
        setattr(task, name, value + STEP)
        bigger = loss()
        setattr(task, name, value - STEP)
        smaller = loss()
        setattr(task, name, value)
        formula = getattr(task, 'derivative_' + ('' if task is task3 else 'MSE_') + name)(x, y)
        assert np.isclose(formula, (bigger - smaller) / (2 * STEP), atol=1e-7), name


def test_backpropagation_tasks():
    '''The derivatives in the three tasks are equal to the numeric ones.'''
    check_task(task1, ['a', 'b'], lambda: task1.MSE(task1.y1, task1.x1), task1.x1, task1.y1)
    check_task(task2, ['a', 'b', 'c', 'd'], lambda: task2.MSE(task2.x2, task2.y2), task2.x2, task2.y2)
    check_task(task3, ['w11', 'w12', 'w21', 'w22'], lambda: task3.MSE_LOSS(task3.x3, task3.y3), task3.x3, task3.y3)


def test_own_network():
    '''One step of backpropagation changes the weights exactly by the numeric gradient.'''
    x, y = [0.5, -1.0, 0.8], [1.0]
    for activation in (nn.sigmoid, nn.tanh, nn.Relu):
        net = nn.NeuralNetwork([(3, activation), (1, nn.sigmoid)], n_input=3)
        neurons = [n for layer in net.layers for n in layer.neurons]
        expected = [numeric_gradient(lambda: 0.5 * (net.forwardNN(x)[0] - y[0])**2, n.weights) for n in neurons]
        before = [n.weights.copy() for n in neurons]
        net.forwardNN(x)
        net.backpropagation(y, learning_rate=1)
        for n, old, gradient in zip(neurons, before, expected):
            assert np.allclose(old - n.weights, gradient, atol=1e-7)


def test_network_with_adam():
    '''The gradient for softmax with cross-entropy is right and the network learns three classes.'''
    x = [[-0.9, 0.6, 0.6], [0.3, 0.5, 0.8], [0, 0, 1]]
    y = [[0, 1, 0], [1, 0, 0], [0, 0, 1]]
    net = nn.NeuralNetwork2([(4, nn.tanh), (3, nn.identity)], n_input=3)
    expected = [numeric_gradient(lambda: net.loss(x[0], y[0]), n.weights) for n in net.all_neurons()]
    net.compute_deltas(x[0], y[0])
    for n, gradient in zip(net.all_neurons(), expected):
        assert np.allclose(n.delta * n.inputs, gradient, atol=1e-7)
    for _ in range(300):
        for inputs, target in zip(x, y):
            net.ADAM_optimization(inputs, target, learning_rate=0.05)
    assert all(np.argmax(net.forwardNN(inputs)) == np.argmax(target) for inputs, target in zip(x, y))


def test_rnn():
    '''The decimal value of a binary number needs the weights 1 and 2, so the network must find them.'''
    X, Y = rnn.dataset(30)
    network = rnn.RNN()
    network.train(X, Y, 1500)
    assert np.allclose(network.W, [1, 2], atol=0.05), network.W


def test_cnn():
    '''The gradients of the layers are right and the network tells horizontal from vertical lines.'''
    image = np.random.rand(7, 9)
    layer = cnn.Convolutional(2)
    part = np.random.rand(2, 5, 7) # how important each output is for the loss
    expected = numeric_gradient(lambda: np.sum(layer.forward(image) * part), layer.filters)
    before = layer.filters.copy()
    layer.forward(image)
    layer.backpropagation(part, 1)
    assert np.allclose(before - layer.filters, expected, atol=1e-7)

    image = np.random.rand(2, 6, 6)
    part = np.random.rand(2, 3, 3)
    for function in (cnn.max_func, cnn.min_func, cnn.av_func):
        layer = cnn.Pooling(function)
        expected = numeric_gradient(lambda: np.sum(layer.forward(image) * part), image)
        layer.forward(image)
        assert np.allclose(layer.backpropagation(part), expected, atol=1e-7)

    image = np.random.rand(2, 3, 3)
    layer = cnn.Softmax(image.shape, 3)
    loss = lambda: -np.log(layer.forward(image)[1])
    expected_weights, expected_input = numeric_gradient(loss, layer.weights), numeric_gradient(loss, image)
    before = layer.weights.copy()
    layer.forward(image)
    assert np.allclose(layer.backprop(1, 1), expected_input, atol=1e-7)
    assert np.allclose(before - layer.weights, expected_weights, atol=1e-7)

    network = cnn.CNN(image_size=8, number_of_filters=4, num_classes=2)
    images, labels = cnn.line_images(100)
    for _ in range(5):
        for x, y in zip(images, labels):
            network.train(x, y, 0.05)
    images, labels = cnn.line_images(50)
    accuracy = np.mean([np.argmax(network.forward(x)) == y for x, y in zip(images, labels)])
    assert accuracy >= 0.9, accuracy


if __name__ == '__main__':
    tests = [test_backpropagation_tasks, test_own_network, test_network_with_adam, test_rnn, test_cnn]
    for test in tests:
        # the same random numbers every time, so the result does not depend on luck
        np.random.seed(0)
        random.seed(0)
        test()
        print('passed:', test.__name__, '-', test.__doc__)
