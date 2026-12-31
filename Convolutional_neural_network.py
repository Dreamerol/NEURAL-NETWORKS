import numpy as np

#slicing matrix to compute the new 'sharpened' image using filters
class Convolutional:
    def __init__(self, number_of_filters):
        self.number_of_filters = number_of_filters
        self.biases = np.zeros(self.number_of_filters)
        self.filters = np.random.randn(self.number_of_filters, 3, 3)
    
    def generate_regions(self, image):
        h, w = image.shape
        segments = []
        for i in range(h-2):
            for j in range(w-2):
                segments.append(image[i:i+3, j:j+3])
                
        return np.array(segments)
    
    def forward(self, input):
        self.last_input = input
        self.output = []
        h, w = input.shape
        
        i = 0
        for filter in self.filters:
            result = []
            for segm in self.generate_regions(input):
                result.append(np.sum(segm * filter) + self.biases[i]) # one number for each region
            result = np.array(result).reshape(h-2, w-2)
            self.output.append(result)
            i += 1
        self.output = np.array(self.output)
        return self.output
     #for each filter there is a different output
    def backpropagation(self, d_L_d_out, learn_rate):
        d_L_d_filters = np.zeros(self.filters.shape)
        
        for idx, im_region in enumerate(self.generate_regions(self.last_input)):
            i = idx // (self.last_input.shape[1]-2)
            j = idx % (self.last_input.shape[1]-2)
            for f in range(self.number_of_filters):
                 #for each filter we calculate the derivative so we get the value of the deriv in [i,j] spot
                d_L_d_filters[f] += im_region * d_L_d_out[f, i, j]
        self.filters -= d_L_d_filters * learn_rate
        self.biases -= np.sum(d_L_d_out, axis=(1, 2)) * learn_rate


def max_func(ar):
    maxi = ar[0]
    for l in ar:
        if l > maxi:
            maxi = l
    return maxi
    
def min_func(ar):
    mini = ar[0]
    for l in ar:
        if l < mini:
            mini = l
    return mini
    
def av_func(ar):
    return sum(ar)/len(ar)


# converting the matrix, getting the max/min or avg value of each 2 by 2 submatrix 
class Pooling:
    def __init__(self, pooling_func):
        self.pooling_func = pooling_func
        
    def generate_regions(self, input):
        # an odd last row or column does not form a 2 by 2 region, so we skip it
        h, w = input.shape
        for i in range(h // 2):
            for j in range(w // 2):
                yield input[2*i:2*i+2, 2*j:2*j+2], i, j

    def forward(self, input):
        self.last_input = input # [filters, h, w]
        f, h, w = input.shape
        self.output = np.zeros((f, h // 2, w // 2))
        for k in range(f):
            for region, i, j in self.generate_regions(input[k]):
                self.output[k, i, j] = self.pooling_func(region.flatten())
        return self.output

    def backpropagation(self, d_L_d_out):
        d_L_d_input = np.zeros(self.last_input.shape)
        for k in range(len(self.last_input)):
            for region, i, j in self.generate_regions(self.last_input[k]):
                if self.pooling_func is av_func:
                    mask = np.full((2, 2), 1/4) # each pixel has the same part in the average
                else:
                    # only the pixel with the max/min value has changed the output
                    mask = np.zeros(4)
                    mask[np.argmax(region.flatten() == self.output[k, i, j])] = 1
                    mask = mask.reshape(2, 2)
                d_L_d_input[k, 2*i:2*i+2, 2*j:2*j+2] = mask * d_L_d_out[k, i, j]
        return d_L_d_input


class Softmax:
    def __init__(self, input_shape, num_classes):
        self.last_input_shape = input_shape
        dim = np.prod(input_shape)
        self.weights = np.random.randn(dim, num_classes) / num_classes
        self.biases = np.zeros(num_classes)

    def forward(self, input):
        self.last_input = input.flatten()
        self.output = np.dot(self.last_input, self.weights) + self.biases
        # we subtract the max, so the exp does not become too big
        exp_values = np.exp(self.output - np.max(self.output))
        self.probabilities = exp_values / np.sum(exp_values)
        return self.probabilities

    def backprop(self, label, learn_rate):
        '''
        The loss is cross-entropy -> -log(probability of the right class)
        d_L_d_out - the derivative by the values before the softmax:
        for the right class it is probability - 1, for the other classes it is the probability
        then we get the inner derivatives - by weight we get the input which we have stored
        and by input we get the weights
        '''
        d_L_d_out = self.probabilities.copy()
        d_L_d_out[label] -= 1

        d_L_d_w = self.last_input[:, None] @ d_L_d_out[None, :]
        d_L_d_input = self.weights @ d_L_d_out

        self.weights -= learn_rate * d_L_d_w
        self.biases -= learn_rate * d_L_d_out

        return d_L_d_input.reshape(self.last_input_shape)


# the three layers together - convolution -> pooling -> softmax
class CNN:
    def __init__(self, image_size, number_of_filters, num_classes, pooling_func=max_func):
        size = (image_size - 2) // 2 # the convolution takes two pixels, the pooling makes the image two times smaller
        self.conv = Convolutional(number_of_filters)
        self.pool = Pooling(pooling_func)
        self.softmax = Softmax((number_of_filters, size, size), num_classes)

    def forward(self, image):
        return self.softmax.forward(self.pool.forward(self.conv.forward(image)))

    def train(self, image, label, learn_rate):
        loss = -np.log(self.forward(image)[label])
        gradient = self.softmax.backprop(label, learn_rate)
        gradient = self.pool.backpropagation(gradient)
        self.conv.backpropagation(gradient, learn_rate)
        return loss


# small images with one line - class 0 is a horizontal line, class 1 is a vertical line
def line_images(number, size=8):
    images = np.random.rand(number, size, size) * 0.3
    labels = np.random.randint(0, 2, number)
    for image, label in zip(images, labels):
        position = np.random.randint(1, size - 1)
        if label == 0:
            image[position, :] += 0.7
        else:
            image[:, position] += 0.7
    return images, labels


if __name__ == '__main__':
    train_images, train_labels = line_images(100)
    test_images, test_labels = line_images(50)
    cnn = CNN(image_size=8, number_of_filters=4, num_classes=2)
    for epoch in range(5):
        loss = np.mean([cnn.train(x, y, 0.05) for x, y in zip(train_images, train_labels)])
        accuracy = np.mean([np.argmax(cnn.forward(x)) == y for x, y in zip(test_images, test_labels)])
        print(f"Epoch {epoch}, Loss: {loss}, Accuracy: {accuracy}")
