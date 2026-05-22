from .op import *
import pickle

class Model_MLP(Layer):
    """
    A model with linear layers. We provied you with this example about a structure of a model.
    """
    def __init__(self, size_list=None, act_func=None, lambda_list=None):
        self.size_list = size_list
        self.act_func = act_func
        self.lambda_list = lambda_list
        self.layers = []

        if size_list is not None and act_func is not None:
            for i in range(len(size_list) - 1):
                layer = Linear(in_dim=size_list[i], out_dim=size_list[i + 1])
                if lambda_list is not None:
                    layer.weight_decay = True
                    layer.weight_decay_lambda = lambda_list[i]
                if act_func == 'Logistic':
                    raise NotImplementedError
                elif act_func == 'ReLU':
                    layer_f = ReLU()
                self.layers.append(layer)
                if i < len(size_list) - 2:
                    self.layers.append(layer_f)

    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        assert self.size_list is not None and self.act_func is not None, 'Model has not initialized yet. Use model.load_model to load a model or create a new model with size_list and act_func offered.'
        outputs = X
        for layer in self.layers:
            outputs = layer(outputs)
        return outputs

    def backward(self, loss_grad):
        grads = loss_grad
        for layer in reversed(self.layers):
            grads = layer.backward(grads)
        return grads

    def load_model(self, param_list):
        with open(param_list, 'rb') as f:
            param_list = pickle.load(f)
        if isinstance(param_list, dict):
            self.size_list = param_list['size_list']
            self.act_func = param_list['act_func']
            self.lambda_list = param_list.get('lambda_list')
            self.layers = []
            for i, state in enumerate(param_list['layers']):
                layer = Linear(in_dim=self.size_list[i], out_dim=self.size_list[i + 1])
                layer.W = state['W']
                layer.b = state['b']
                layer.params['W'] = layer.W
                layer.params['b'] = layer.b
                layer.weight_decay = state['weight_decay']
                layer.weight_decay_lambda = state['weight_decay_lambda']
                if self.act_func == 'Logistic':
                    raise NotImplementedError
                elif self.act_func == 'ReLU':
                    layer_f = ReLU()
                self.layers.append(layer)
                if i < len(self.size_list) - 2:
                    self.layers.append(layer_f)
            return

        self.size_list = param_list[0]
        self.act_func = param_list[1]
        self.layers = []
        for i in range(len(self.size_list) - 1):
            layer = Linear(in_dim=self.size_list[i], out_dim=self.size_list[i + 1])
            layer.W = param_list[i + 2]['W']
            layer.b = param_list[i + 2]['b']
            layer.params['W'] = layer.W
            layer.params['b'] = layer.b
            layer.weight_decay = param_list[i + 2]['weight_decay']
            layer.weight_decay_lambda = param_list[i + 2]['lambda']
            if self.act_func == 'Logistic':
                raise NotImplementedError
            elif self.act_func == 'ReLU':
                layer_f = ReLU()
            self.layers.append(layer)
            if i < len(self.size_list) - 2:
                self.layers.append(layer_f)
        
    def save_model(self, save_path):
        param_list = {
            'model_type': 'mlp',
            'size_list': self.size_list,
            'act_func': self.act_func,
            'lambda_list': self.lambda_list,
            'layers': [],
        }
        for layer in self.layers:
            if layer.optimizable:
                param_list['layers'].append({
                    'W': layer.params['W'],
                    'b': layer.params['b'],
                    'weight_decay': layer.weight_decay,
                    'weight_decay_lambda': layer.weight_decay_lambda,
                })
        
        with open(save_path, 'wb') as f:
            pickle.dump(param_list, f)
        

class Model_CNN(Layer):
    """
    A model with conv2D layers. Implement it using the operators you have written in op.py
    """
    def __init__(self, conv_channels=(8, 16), hidden_dim=128, num_classes=10, input_size=28):
        self.conv_channels = tuple(conv_channels)
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.input_size = input_size

        self.conv1 = conv2D(1, self.conv_channels[0], kernel_size=3, stride=1, padding=1)
        self.relu1 = ReLU()
        self.conv2 = conv2D(self.conv_channels[0], self.conv_channels[1], kernel_size=3, stride=2, padding=1)
        self.relu2 = ReLU()

        feature_size = self.input_size // 2
        self.feature_shape = (self.conv_channels[1], feature_size, feature_size)
        self.fc1 = Linear(self.conv_channels[1] * feature_size * feature_size, self.hidden_dim)
        self.relu3 = ReLU()
        self.fc2 = Linear(self.hidden_dim, self.num_classes)
        self.layers = [self.conv1, self.relu1, self.conv2, self.relu2, self.fc1, self.relu3, self.fc2]
        self._cached_feature_shape = None

    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        outputs = self.conv1(X)
        outputs = self.relu1(outputs)
        outputs = self.conv2(outputs)
        outputs = self.relu2(outputs)
        self._cached_feature_shape = outputs.shape
        outputs = outputs.reshape(outputs.shape[0], -1)
        outputs = self.fc1(outputs)
        outputs = self.relu3(outputs)
        outputs = self.fc2(outputs)
        return outputs

    def backward(self, loss_grad):
        grads = self.fc2.backward(loss_grad)
        grads = self.relu3.backward(grads)
        grads = self.fc1.backward(grads)
        grads = grads.reshape(self._cached_feature_shape)
        grads = self.relu2.backward(grads)
        grads = self.conv2.backward(grads)
        grads = self.relu1.backward(grads)
        grads = self.conv1.backward(grads)
        return grads
    
    def load_model(self, param_list):
        with open(param_list, 'rb') as f:
            param_list = pickle.load(f)
        self.__init__(
            conv_channels=tuple(param_list['conv_channels']),
            hidden_dim=param_list['hidden_dim'],
            num_classes=param_list['num_classes'],
            input_size=param_list.get('input_size', 28),
        )
        for layer, state in zip([self.conv1, self.conv2, self.fc1, self.fc2], param_list['layers']):
            layer.W = state['W']
            layer.b = state['b']
            layer.params['W'] = layer.W
            layer.params['b'] = layer.b
            layer.weight_decay = state['weight_decay']
            layer.weight_decay_lambda = state['weight_decay_lambda']
        
    def save_model(self, save_path):
        param_list = {
            'model_type': 'cnn',
            'conv_channels': self.conv_channels,
            'hidden_dim': self.hidden_dim,
            'num_classes': self.num_classes,
            'input_size': self.input_size,
            'layers': [],
        }
        for layer in [self.conv1, self.conv2, self.fc1, self.fc2]:
            param_list['layers'].append({
                'W': layer.params['W'],
                'b': layer.params['b'],
                'weight_decay': layer.weight_decay,
                'weight_decay_lambda': layer.weight_decay_lambda,
            })
        with open(save_path, 'wb') as f:
            pickle.dump(param_list, f)


def load_model(model_path):
    with open(model_path, 'rb') as f:
        state = pickle.load(f)
    model_type = state.get('model_type', 'mlp') if isinstance(state, dict) else 'mlp'
    if model_type == 'cnn':
        model = Model_CNN()
    else:
        model = Model_MLP()
    model.load_model(model_path)
    return model
