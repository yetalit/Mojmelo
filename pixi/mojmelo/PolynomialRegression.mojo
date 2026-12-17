from mojmelo.linalg.Matrix import Matrix
from mojmelo.linalg.utils import sub, add
from mojmelo.utils.utils import CV, sign, mse, MODEL_IDS
from std import math, random

struct PolyRegression(CV, Copyable):
    """A Gradient Descent based polynomial regression with mse as the loss function."""
    var degree: Int
    """The maximal degree of the polynomial features."""
    var lr: Float32
    """Learning rate."""
    var n_iters: Int
    """The maximum number of iterations."""
    var reg_alpha: Float32
    """Constant that multiplies the regularization term."""
    var l1_ratio: Float32
    """The Elastic Net mixing parameter, with 0 <= l1_ratio <= 1. l1_ratio=0 corresponds to L2 penalty, l1_ratio=1 to L1."""
    var tol: Float32
    """The stopping criterion based on loss."""
    var batch_size: Int
    """Batch size, with batch_size=1 corresponds to SGD, 1 < batch_size < n_samples corresponds to Mini-Batch Gradient Descent."""
    var random_state: Int
    """Used for shuffling the data."""
    var weights: Matrix
    """Weights per feature."""
    var bias: Float32
    """Bias term."""
    comptime MODEL_ID = 2

    def __init__(out self, degree: Int = 2, learning_rate: Float32 = 0.01, n_iters: Int = 1000, reg_alpha: Float32 = 0.0, l1_ratio: Float32 = 0.0,
                tol: Float32 = -1.0, batch_size: Int = 0, random_state: Int = -1):
        self.degree = degree
        self.lr = learning_rate
        self.n_iters = n_iters
        self.reg_alpha = reg_alpha
        self.l1_ratio = l1_ratio
        self.tol = tol
        self.batch_size = batch_size
        self.random_state = random_state
        if self.random_state >= 0:
            random.seed(self.random_state)
        self.weights = Matrix(0, 0)
        self.bias = 0.0

    def _polynomial_features(self, X: Matrix) -> List[Matrix]:
        var X_poly = List[Matrix]()
        for d in range(2, self.degree + 1):
            X_poly.append(X ** d)
        return X_poly^

    def fit(mut self, X: Matrix, y: Matrix) raises:
        """Fit the model.

        Args:
            X: Training features of shape (n_samples, n_features).
            y: Training targets of shape (n_samples, 1).
        """
        if self.degree < 1:
            raise Error('PolyRegression.fit: degree must be at least 1!')
        if self.lr <= 0.0:
            raise Error('PolyRegression.fit: learning_rate must be positive!')
        if self.n_iters <= 0:
            raise Error('PolyRegression.fit: n_iters must be positive!')
        if self.reg_alpha < 0.0:
            raise Error('PolyRegression.fit: reg_alpha must be non-negative!')
        if self.l1_ratio < 0.0 or self.l1_ratio > 1.0:
            raise Error('PolyRegression.fit: l1_ratio must be between 0 and 1!')
        if self.batch_size < 0:
            raise Error('PolyRegression.fit: batch_size must be non-negative!')
        if X.height == 0:
            raise Error('PolyRegression.fit: X must contain at least one sample!')
        if X.height != y.height:
            raise Error('PolyRegression.fit: X and y must have the same number of samples!')

        var X_poly = self._polynomial_features(X)
        # init parameters
        self.weights = Matrix.zeros(X.width, self.degree, order='f')
        self.bias = 0.0

        var X_T = Matrix(0, 0)
        var X_poly_T = List[Matrix]()
        if self.batch_size <= 0:
            X_T = X.T()
            for i in range(1, self.degree):
                X_poly_T.append(X_poly[i - 1].T())

        # Elastic net regularization
        var l1_lambda = self.reg_alpha * self.l1_ratio
        var l2_lambda = self.reg_alpha * (1.0 - self.l1_ratio)

        var prev_cost = math.inf[DType.float32]()
        var num_b_iters = (X.height + self.batch_size - 1) // self.batch_size if self.batch_size > 0 else 0
        # gradient descent
        for _ in range(self.n_iters):
            if self.batch_size > 0:
                var ids: List[Int]
                if self.random_state != -1:
                    ids = Matrix.rand_choice(X.height, X.height, False, seed = False)
                else:
                    ids = Matrix.rand_choice(X.height, X.height, False)
                var dw = Matrix(X.width, self.degree, order='f')
                var cost: Float32 = 0.0
                # Iterate over mini-batches
                for start_idx in range(0, X.height, self.batch_size):
                    var batch_indices = List[Int](ids[start_idx:start_idx + self.batch_size])
                    
                    var X_batch = X[batch_indices]
                    var X_poly_batch = List[Matrix]()
                    for i in range(1, self.degree):
                        X_poly_batch.append(X_poly[i - 1][batch_indices])
                    var y_batch = y[batch_indices]

                    var y_batch_predicted = X_batch * self.weights['', 0] + self.bias
                    for i in range(1, self.degree):
                        y_batch_predicted = y_batch_predicted._elemwise_matrix[add](X_poly[i - 1][batch_indices] * self.weights['', i])
                    if self.tol >= 0.0:
                        cost += mse(y_batch, y_batch_predicted) / Float32(num_b_iters)
                    # compute gradients and update parameters
                    var y_error = y_batch_predicted._elemwise_matrix[sub](y_batch)
                    dw['', 0] = (X_batch.T() * y_error) / Float32(len(y_batch))
                    for i in range(1, self.degree):
                        dw['', i] = (X_poly_batch[i - 1].T() * y_error) / Float32(len(y_batch))
                    if l1_lambda > 0.0:
                        # L1 regularization
                        dw = dw._elemwise_matrix[add](l1_lambda * sign(self.weights))
                    if l2_lambda > 0.0:
                        # L2 regularization
                        dw = dw._elemwise_matrix[add](l2_lambda * self.weights)
                    var db = y_error.mean()
                    self.weights = self.weights._elemwise_matrix[sub](self.lr * dw)
                    self.bias -= self.lr * db
                if self.tol >= 0.0:
                    if abs(prev_cost - cost) <= self.tol:
                        break
                    prev_cost = cost
            else:
                var y_predicted = X * self.weights['', 0] + self.bias
                for i in range(1, self.degree):
                    y_predicted = y_predicted._elemwise_matrix[add](X_poly[i - 1] * self.weights['', i])

                if self.tol >= 0.0:
                    var cost = mse(y, y_predicted)
                    if abs(prev_cost - cost) <= self.tol:
                        break
                    prev_cost = cost
                # compute gradients and update parameters
                var y_error = y_predicted._elemwise_matrix[sub](y)
                var dw = Matrix(X.width, self.degree, order='f')
                dw['', 0] = (X_T * y_error) / Float32(X.height)
                for i in range(1, self.degree):
                    dw['', i] = (X_poly_T[i - 1] * y_error) / Float32(X.height)
                if l1_lambda > 0.0:
                    # L1 regularization
                    dw = dw._elemwise_matrix[add](l1_lambda * sign(self.weights))
                if l2_lambda > 0.0:
                    # L2 regularization
                    dw = dw._elemwise_matrix[add](l2_lambda * self.weights)
                var db = y_error.mean()
                self.weights = self.weights._elemwise_matrix[sub](self.lr * dw)
                self.bias -= self.lr * db

    def predict(self, X: Matrix) raises -> Matrix:
        """Predict regression values for X.
        
        Returns:
            The predicted values.
        """
        if self.weights.size == 0:
            raise Error('PolyRegression.predict: model is not fitted. Call fit() before predict()!')
        var X_poly = self._polynomial_features(X)
        var y_predicted: Matrix = X * self.weights['', 0] + self.bias
        for i in range(1, self.degree):
            y_predicted += X_poly[i - 1] * self.weights['', i]
        return y_predicted^

    def save(self, path: String) raises:
        """Save model data necessary for prediction to the specified path."""
        var _path = path if path.endswith('.mjml') else path + '.mjml'
        with open(_path, "w") as f:
            f.write_bytes(UInt8(Self.MODEL_ID).as_bytes())
            f.write_bytes(UInt64(self.weights.height).as_bytes())
            f.write_bytes(UInt32(self.degree).as_bytes())
            f.write_bytes(Span(unsafe_ptr=self.weights.data.unsafe_bitcast[UInt8](), length=4*self.weights.size))
            f.write_bytes(self.bias.as_bytes())

    @staticmethod
    def load(path: String) raises -> Self:
        """Load a saved model from the specified path for prediction."""
        var _path = path if path.endswith('.mjml') else path + '.mjml'
        var model = Self()
        with open(_path, "r") as f:
            var id = f.read_bytes(1)[0]
            if id < 1 or id > UInt8(MODEL_IDS.length-1):
                raise Error('PolyRegression.load: Input file with invalid metadata!')
            elif id != Self.MODEL_ID:
                raise Error('PolyRegression.load: Based on the metadata, ', _path, ' belongs to ', materialize[MODEL_IDS]()[id], ' algorithm!')
            var w_height = Int(f.read_bytes(8).unsafe_ptr().unsafe_bitcast[UInt64]()[])
            if w_height <= 0:
                raise Error('PolyRegression.load: corrupted model file (invalid feature count)!')
            var degree = Int(f.read_bytes(4).unsafe_ptr().unsafe_bitcast[UInt32]()[])
            if degree <= 0:
                raise Error('PolyRegression.load: corrupted model file (invalid degree)!')
            model.degree = degree
            var weights = f.read_bytes(4 * w_height * degree)
            model.weights = Matrix(w_height, degree, Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(weights.unsafe_ptr())), order='f')
            _ = weights
            model.bias = f.read_bytes(4).unsafe_ptr().unsafe_bitcast[Float32]()[]
        return model^

    def __init__(out self, params: Dict[String, String]) raises:
        """Construct from a hyperparameter dictionary."""
        if 'degree' in params:
            self.degree = atol(String(params['degree']))
        else:
            self.degree = 2
        if 'learning_rate' in params:
            self.lr = atof(String(params['learning_rate'])).cast[DType.float32]()
        else:
            self.lr = 0.01
        if 'n_iters' in params:
            self.n_iters = atol(String(params['n_iters']))
        else:
            self.n_iters = 1000
        if 'reg_alpha' in params:
            self.reg_alpha = atof(String(params['reg_alpha'])).cast[DType.float32]()
        else:
            self.reg_alpha = 0.0
        if 'l1_ratio' in params:
            self.l1_ratio = atof(String(params['l1_ratio'])).cast[DType.float32]()
        else:
            self.l1_ratio = 0.0
        if 'tol' in params:
            self.tol = atof(String(params['tol'])).cast[DType.float32]()
        else:
            self.tol = -1.0
        if 'batch_size' in params:
            self.batch_size = atol(String(params['batch_size']))
        else:
            self.batch_size = 0
        if 'random_state' in params:
            self.random_state = atol(String(params['random_state']))
        else:
            self.random_state = -1
        if self.random_state >= 0:
            random.seed(self.random_state)
        self.weights = Matrix(0, 0)
        self.bias = 0.0
