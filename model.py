import numpy as np
import time

class Dense:
    def __init__(self, input, output):
        self.input_weights = input
        self.output_weights = output
        #Create a matrix of input rows and output columns with randomized floats between 1 and 0
        self.weight = (np.random.randn(input, output) * np.sqrt(2.0 / input)).astype(np.float32)
        #Create a vector of output row filled with zeros for initialization
        self.bias = np.zeros(output, dtype=np.float32)
        #Initialize the gradients with zeros of their respective tensors
        self.weight_gradient = np.zeros_like(self.weight)
        self.bias_gradient = np.zeros_like(self.bias)

    def forward(self, inputs):
        #Save the inputs as a attribute in the dense(inputs from the last dense)
        self.inputs = inputs
        #matrix multiplication
        return inputs @ self.weight + self.bias

    def backward(self, output_gradient):
        #Check if the tensor(inputs) is 3 dimensional
        if self.inputs.ndim == 3:
            #3D transpose reorders the axes in order of 0, 2, 1(row, depth, column) and multiply by the output_gradient summing on the row axis
            self.weight_gradient = np.sum(self.inputs.transpose(0, 2, 1) @ output_gradient, axis=0)
            #Assign the bias_gradient with the sum of the row and column of output_gradient
            self.bias_gradient = output_gradient.sum(axis=(0, 1))
        else:
            #Standard matrix transpose, reverses the axes for the inputs and then multiply that by the output_gradient
            self.weight_gradient = self.inputs.T @ output_gradient
            #Assign the bias_gradient with the sum of the row
            self.bias_gradient = output_gradient.sum(axis=(0))
        return output_gradient @ self.weight.T

class Pooling:
    def __init__(self):
        self.mask = None

    def forward(self, tensor):
        #Tensor: in this case is the predictions given from the last dense layer (batch, 419, features)

        #Add an extra axis to the mask so that it could multiply well with the other tensors
        self.mask_expanded = np.expand_dims(self.mask, axis=2)

        #Number of actual blocks in each tree
        self.counts = self.mask_expanded.sum(axis=1)

        #Multiply it by the mask so that real blocks stay and fake blocks(Doesn't mean air blocks rather left overs of the padding) become 0
        self.masked = tensor * self.mask_expanded
        #Get the average of the real blocks in the tree by summing the column(block) and dividing it by the real blocks(counts)
        average = self.masked.sum(axis=1) / self.counts
        #Get the maximum of masked along the column
        self.maximum = np.max(self.masked, axis=1)

        #Fit the average and the maximum side by side in a 3D tensor
        return np.concatenate([average, self.maximum], axis=1)

    def backward(self, output_gradient):
        #Split the output gradient's column by half flooring to the nearest round number
        half = output_gradient.shape[1] // 2
        average_gradient = output_gradient[:, :half]
        maximum_gradient = output_gradient[:, half:]

        per_block = average_gradient / self.counts
        per_block = np.expand_dims(per_block, axis=1)
        average_part = per_block * self.mask_expanded

        #Add an axis to the maximum so it works with the other tensors
        maximum_expanded = np.expand_dims(self.maximum, axis=1)
        #Winners are real blocks whose value matches it's tree's maximum for that column
        winners = (self.masked == maximum_expanded) * self.mask_expanded

        #Blocks can tie for the maximum so we count them too (at least 1 to avoid dividing by 0)
        ties = np.sum(winners, axis=1, keepdims=True)
        ties = np.maximum(ties, 1)

        #Only the winners get the gradient and it gets shared equally between all the tied blocks
        maximum_gradient = np.expand_dims(maximum_gradient, axis=1)
        maximum_part = maximum_gradient * winners / ties
        maximum_part = maximum_part * self.mask_expanded

        return average_part + maximum_part


#Activation layer
class ReLu:
    def forward(self, inputs):
        self.inputs = inputs
        #Eliminate all negative values within the tensor and turn them to 0
        return np.maximum(0, inputs)

    def backward(self, output_gradient):
        #Multiply the output gradient by either a 1 or a 0 depending on wether the input was positive or negative
        return output_gradient * (self.inputs > 0)

class Network:
    # *Tuple decouples its values
    def __init__(self, *layers):
        self.layers = list(layers)

    def forward(self, inputs):
        #Iterate through all the layers
        for layer in self.layers:
            #forward pass the last layer's calculated inputs to next layer
            inputs = layer.forward(inputs)
        return inputs
            
    def backward(self, output_gradient):
        #Same thing as forward() iterate through all the layers just reversed
        for layer in reversed(self.layers):
            #Give the previous layer its current output gradient
            output_gradient = layer.backward(output_gradient)
        return output_gradient

    def zero_grad(self):
        for layer in self.layers:
            if isinstance(layer, Dense):
                #Fill every value within the tensor with zeros
                layer.weight_gradient.fill(0)
                layer.bias_gradient.fill(0)

    def save(self, filename):
        params = {}
        #Iterate through all the layers
        for i, layer in enumerate(self.layers):
            #Avoid activation layers since they don't learn anything
            if isinstance(layer, Dense):
                #Save the model's parameters
                params[f"W_{i}"] = layer.weight
                params[f"B_{i}"] = layer.bias
        np.savez(filename, **params)

    def load(self, filename):
        #Load the model params
        with np.load(filename) as params:
            #Iterate through the layers
            for i, layer in enumerate(self.layers):
                #Avoid activation layers
                if isinstance(layer, Dense):
                    #Assign the current runtime parameters with the saved parameters
                    layer.weight = params[f"W_{i}"].astype(np.float32)
                    layer.bias = params[f"B_{i}"].astype(np.float32)

class SGD:
    def __init__(self, learning_rate=0.001, clip=10.0):
        self.learning_rate = learning_rate
        #Gradient clipping keeps the Q-learning stable
        self.clip = clip

    def step(self, network):
        #Iterate through all the layers within the network
        for layer in network.layers:
            #Avoid activation layers
            if isinstance(layer, Dense):
                #Gradient descent with gradient clipping, the gradient clipping is done so that a huge gradient can't make a drastic jump
                layer.weight -= self.learning_rate * np.clip(layer.weight_gradient, -self.clip, self.clip)
                layer.bias -= self.learning_rate * np.clip(layer.bias_gradient, -self.clip, self.clip)

def make_mask(inputs):
    #inputs shape of (batch, 419, 4)

    #Matrix that holds the id of each block within a tree on each column and a new tree starts on each row
    block_type = inputs[:, :, 0]

    #Returns true if the block is real, false if the block isn't real(unreal doesn't mean air rather non-existent) 
    return (block_type !=0).astype(np.float32)

def softmax_entropy(scores, labels):
    #Subtract the scores highest score so that the numpy exponent exp(x) method doesn't overflow
    #Keep the tensor as a matrix(keepdims=True) so that we keep the original shape of the tensor
    shifted = scores - np.max(scores, axis=1, keepdims=True)
    #Exponentiate the shifted so that every score is positive and bigger scores scale
    exponents = np.exp(shifted)

    #Divide by each tree's total so that its 12 values add up to 1 probability
    #Keep the tensor as a matrix(keepdims=True) so that we keep the original shape of the tensor
    probabilities = exponents / np.sum(exponents, axis=1, keepdims=True)
    #Order the values of probabilities' row axis evenly with np.arange()
    #Pick the probability the model gave to the actual wood type
    correct_probabilities = probabilities[np.arange(scores.shape[0]), labels]

    #Low probability on the right wood type gives a massive loss evenly dispersed through the batch
    #Add the epsilon 1e-9 so that we never log by 0
    loss = np.average(-np.log(correct_probabilities + 1e-9))

    #Copy the probabilities onto the gradient
    gradient = probabilities.copy()
    #Subtract 1 at each tree's actual wood type so that wrong and right answers affect better
    gradient[np.arange(scores.shape[0]), labels] -= 1
    #Divide by the batch size(the row)
    gradient = gradient / scores.shape[0]

    return loss, gradient

def calculate_params(model):
    #Initialize the params holder outside the loop
    parameters = 0
    #Iterate through the layers
    for layer in model.layers:
        #Avoid activation layers since they don't hold any parameters
        if isinstance(layer, Dense):
            #Each layer has a 1 to 1 ratio with output neurons and biases so we could just add the output weights twice
            parameters += layer.input_weights * layer.output_weights + layer.output_weights #Biases

    return parameters

def accuracy(model, trees, labels):
    #Create the mask
    mask = make_mask(trees)
    #Encode the tree's block ids
    trees = encode(trees)

    #Assign the mask to the pooling layer
    for layer in model.layers:
        if isinstance(layer, Pooling):
            layer.mask = mask

    #Get the model's scores for the trees
    scores = model.forward(trees)
    #Get the highest score per tree out of the column of scores
    predictions = np.argmax(scores, axis=1)

    #True where the predictions equal to the labels false where it doesn't
    matches = predictions == labels
    #Return the average of true/false
    return np.mean(matches)

def encode(trees):
    #Take the id of all blocks in the tree as integers
    ids = trees[:, :, 0].astype(np.int64)
    #Make a 30x30 matrix with 1s on the diagonal
    #Indexing it with ids swaps every id for its row
    one_hot = np.eye(45, dtype=np.float32)[ids]
    #Take everything after the id(x, y, z) for every block
    positions = trees[:, :, 1:]
    #Fit the 30 block types(ids) and the positions side by side in a 3D tensor
    return np.concatenate([one_hot, positions], axis=2)


def load_dataset(filename, test_size):#
    #Load the file's data with X being trees and Y being labels
    with np.load(filename) as subjects:
        trees = subjects["X"]
        labels = subjects["y"]

    #Shuffle the order of trees, labels with the same shuffle order as each other using indexes
    indexes = np.random.permutation(len(trees))
    trees = trees[indexes]
    labels = labels[indexes]

    #For each tree that is a remainder of len(trees) - test_size we keep as training data
    split = len(trees) - test_size
    tree_train, label_train = trees[:split], labels[:split]
    tree_test, label_test = trees[split:], labels[split:]

    return tree_train, label_train, tree_test, label_test

def train(model, trees, labels, batch_size, steps):
    #Initialize the optimizer
    optimizer = SGD(learning_rate=0.01)

    #Iterate steps amount of time through the training sequence
    for step in range(steps):
        #Pick random trees for this batch
        indexes = np.random.randint(0, len(trees), batch_size)
        batch_trees = trees[indexes]
        batch_labels = labels[indexes]

        #Create the mask with the batch_trees
        mask = make_mask(batch_trees)
        #Encode the tree's block ids
        batch_trees = encode(batch_trees)

        #Iterate through all the mask layers and assign their mask attribute with the actual mask
        for layer in model.layers:
            if isinstance(layer, Pooling):
                layer.mask = mask

        #Clear gradients so they don't pile up
        model.zero_grad()


        #Forward pass the batch_trees along the network to give out tensor of scores
        scores = model.forward(batch_trees)

        #Calculate loss and gradient based off of the result of the scores compared to the labels
        loss, grad = softmax_entropy(scores, batch_labels)
        #Backwards pass the gradient along the network to align the gradient appropriately with how much it contributed to the gradient
        model.backward(grad)

        #Change the parameters accordingly with the results of the gradients within the model
        optimizer.step(model)

        #Every 25 steps print the debug info
        if step % 25 == 0:
            print(f"Step: {step}, Loss: {loss:.2f}, average scores: {np.mean(scores):.5f}")
    model.save("TREEMODEL1.npz")

#Note: more parameters do not always mean it will preform better. This phenomenon occurs on easier tasks where the bigger model will be worse at generalization

TREE_MODEL = Network(
    Dense(48, 64), ReLu(),
    Dense(64, 128), ReLu(),
    Dense(128, 128), ReLu(),
    Dense(128, 64), ReLu(),
    Pooling(),
    Dense(128, 12)
)


tree_train, label_train, tree_test, label_test = load_dataset("tree_dataset\\trees_2input.npz", 600)
time_elapsed = time.time()
train(TREE_MODEL, tree_train, label_train, 32, 2000)
print(f"{accuracy(TREE_MODEL, tree_train[:600], label_train[:600]) * 100:.2f}% - Train")
print(f"Time elapsed: {(time.time() - time_elapsed):.1f}s | {(time.time() - time_elapsed) / 60:.0f}m | {(time.time() - time_elapsed) / 3600:.0f}h")
print(f"Model parameters: {calculate_params(TREE_MODEL)}")