from std.collections import Dict
from mojmelo.linalg.Matrix import Matrix
from mojmelo.utils.KDTree import KDTreeResultVector, KDTree
from mojmelo.utils.utils import CV, MODEL_IDS
from mojmelo.utils.algorithm import parallelize

struct KNN[EUC: Bool = False](CV, Copyable):
    """Classifier implementing the k-nearest neighbors vote.

    Parameters:
        EUC: Setting EUC=True lets compiler optimize Euclidean distance calculations.
    """
    var k: Int
    """Number of neighbors to use."""
    var metric: String
    """Metric to use for distance computation:
    Euclidean -> 'euc';
    Manhattan -> 'man'.
    """
    var kdtree: KDTree[sort_results=False, EUC=Self.EUC]
    var y_train: Matrix
    comptime MODEL_ID = 4
    comptime metric_ids: List[String] = ['euc', 'man']

    def __init__(out self, k: Int = 3, metric: String = 'euc') raises:
        self.k = k
        self.metric = metric.lower()
        self.kdtree = KDTree[EUC=Self.EUC](Matrix(0, 0), build=False)
        self.y_train = Matrix(0, 0)

    def fit(mut self, X: Matrix, y: Matrix) raises:
        """Fit the k-nearest neighbors classifier from the training dataset."""
        if self.metric != 'euc' and self.metric != 'man':
            raise Error("DBSCAN.fit: unknown metric '" + self.metric + "'; expected 'euc' or 'man'!")
        if Self.EUC and self.metric != 'euc':
            raise Error('KNN.fit: EUC parameter is set to True but the metric is not Euclidean!')
        if self.k < 1:
            raise Error('KNN.fit: k must be at least 1, got ', self.k, '!')
        if X.height == 0 or X.width == 0:
            raise Error('KNN.fit: X must not be empty!')
        if y.height != X.height or y.width != 1:
            raise Error('KNN.fit: y must have shape (', X.height, ', 1) to match X!')
        if self.k > X.height:
            raise Error('KNN.fit: k (', self.k, ') cannot exceed the number of training samples (', X.height, ')!')

        self.kdtree = KDTree[EUC=Self.EUC](X, self.metric)
        self.y_train = y

    def predict(self, X: Matrix) raises -> Matrix:
        """Predict the class indices for the provided data.

        Returns:
            Class indices for each data sample.
        """
        var y_pred = Matrix(X.height, 1)

        var errors = List[String](length=X.height, fill='')
        var failed = List[Bool](length=X.height, fill=False)

        def p(i: Int) {imm}:
            try:
                y_pred.data.unsafe_offset(i)[] = self._predict(X[i])
            except e:
                print('Error:', e)
        parallelize(p, X.height)

        # Propagate the first worker failure.
        for i in range(X.height):
            if failed[i]:
                raise Error("KNN.predict: prediction failed for sample " + String(i) + ": " + errors[i])
        return y_pred^

    @inline(.always)
    def _predict(self, x: Matrix) raises -> Float32:
        var kd_results = KDTreeResultVector()
        self.kdtree.n_nearest(Span(unsafe_ptr=x.data, length=x.size), self.k, kd_results)
        # Majority vote. Ties go to the smallest label.
        var k_neighbor_votes = Dict[Int, Int]()
        var best_label = Int(self.y_train.data.unsafe_offset(kd_results[0].idx)[])
        var best_count = 0
        for i in range(self.k):
            var label = Int(self.y_train.data.unsafe_offset(kd_results[i].idx)[])
            var count = k_neighbor_votes.get(label, 0) + 1
            k_neighbor_votes[label] = count
            if count > best_count or (count == best_count and label < best_label):
                best_count = count
                best_label = label
        return Float32(best_label)

    def save(self, path: String) raises:
        """Save model data necessary for prediction to the specified path."""
        var _path = path if path.endswith('.mjml') else path + '.mjml'
        with open(_path, "w") as f:
            f.write_bytes(UInt8(Self.MODEL_ID).as_bytes())
            f.write_bytes(UInt32(self.k).as_bytes())
            f.write_bytes(UInt8(materialize[self.metric_ids]().index(self.metric)).as_bytes())
            f.write_bytes(UInt64(self.kdtree.N).as_bytes())
            f.write_bytes(UInt64(self.kdtree.dim).as_bytes())
            var X = Matrix(self.kdtree.N, self.kdtree.dim)
            for i in range(self.kdtree.N):
                X[self.kdtree.ind[i], unsafe=True] = self.kdtree._data[i, unsafe=True]
            f.write_bytes(Span(unsafe_ptr=X.data.unsafe_bitcast[UInt8](), length=4*X.size))
            f.write_bytes(Span(unsafe_ptr=self.y_train.data.unsafe_bitcast[UInt8](), length=4*self.y_train.size))

    @staticmethod
    def load(path: String) raises -> Self:
        """Load a saved model from the specified path for prediction."""
        var _path = path if path.endswith('.mjml') else path + '.mjml'
        var model = Self()
        with open(_path, "r") as f:
            var id = f.read_bytes(1)[0]
            if id < 1 or id > UInt8(MODEL_IDS.length-1):
                raise Error('KNN.load: Input file with invalid metadata!')
            elif id != Self.MODEL_ID:
                raise Error('KNN.load: Based on the metadata, ', _path, ' belongs to ', materialize[MODEL_IDS]()[id], ' algorithm!')
            var k = Int(f.read_bytes(4).unsafe_ptr().unsafe_bitcast[UInt32]()[])
            var metric = materialize[Self.metric_ids]()[f.read_bytes(1)[0]]
            if Self.EUC and metric != 'euc':
                raise Error('KNN.load: EUC parameter is set to True but the loaded metric value is not Euclidean!')
            var n_samples = Int(f.read_bytes(8).unsafe_ptr().unsafe_bitcast[UInt64]()[])
            var n_features = Int(f.read_bytes(8).unsafe_ptr().unsafe_bitcast[UInt64]()[])
            var X = f.read_bytes(4 * n_samples * n_features)
            var X_mat = Matrix(n_samples, n_features, Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(X.unsafe_ptr())))
            _ = X
            var y_train = f.read_bytes(4 * n_samples)
            var y_train_mat = Matrix(n_samples, 1, Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(y_train.unsafe_ptr())))
            _ = y_train
            model.k = k
            model.metric = metric
            model.fit(X_mat, y_train_mat)
        return model^

    def __init__(out self, params: Dict[String, String]) raises:
        """Construct from a hyperparameter dictionary."""
        if 'k' in params:
            self.k = atol(String(params['k']))
        else:
            self.k = 3
        if 'metric' in params:
            self.metric = params['metric'].lower()
        else:
            self.metric = 'euc'
        self.kdtree = KDTree[EUC=Self.EUC](Matrix(0, 0), build=False)
        self.y_train = Matrix(0, 0)
