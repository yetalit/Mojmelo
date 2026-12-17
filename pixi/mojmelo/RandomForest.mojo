from mojmelo.DecisionTree import DecisionTree, Node
from mojmelo.linalg.Matrix import Matrix
from mojmelo.utils.utils import CV, MODEL_IDS
from mojmelo.utils.algorithm import parallelize
from std.memory import alloc, Layout
from std import math, random

@inline(.always)
def bootstrap_sample(X: Matrix, y: Matrix) raises -> Tuple[Matrix, Matrix]:
    var idxs = Matrix.rand_choice(X.height, X.height, True, seed = False)
    var unique_idxs = List[Int]()
    var freqs = Matrix.zeros(X.height, 1)
    for idx in idxs:
        freqs.data.unsafe_offset(idx)[] += 1
        if freqs.data.unsafe_offset(idx)[] == 1:
            unique_idxs.append(idx)
    var y_with_weights = Matrix(len(unique_idxs), 2, order='f')
    for i in range(len(unique_idxs)):
        y_with_weights[i, 0] = y.data.unsafe_offset(unique_idxs[i])[]
        y_with_weights[i, 1] = freqs.data.unsafe_offset(unique_idxs[i])[]
    return X[unique_idxs], y_with_weights^

def _predict(y: Matrix, criterion: String) raises -> Float32:
    if criterion == 'mse':
        return y.mean()
    var freq = y.unique()
    var max_val: Int = 0
    var most_common: Int = 0
    for i in range(len(freq)):
        if len(freq[i]) > max_val:
            max_val = len(freq[i])
            most_common = i
    return Float32(most_common)

struct RandomForest(CV, Copyable):
    """A random forest supporting both classification and regression."""
    var n_trees: Int
    """The number of trees in the forest."""
    var min_samples_split: Int
    """The minimum number of samples required to split an internal node."""
    var max_depth: Int
    """The maximum depth of the tree."""
    var n_feats: Int
    """The number of features to consider when looking for the best split."""
    var criterion: String
    """The function to measure the quality of a split:
    For classification -> 'entropy', 'gini';
    For regression -> 'mse'.
    """
    var trees: Pointer[DecisionTree, MutUntrackedOrigin]
    comptime MODEL_ID = 10
    comptime criterion_ids: List[String] = ['entropy', 'gini', 'mse']

    def __init__(out self, n_trees: Int = 10, min_samples_split: Int = 2, max_depth: Int = 100, n_feats: Int = -1, criterion: String = 'gini', random_state: Int = 42):
        self.n_trees = n_trees
        self.min_samples_split = min_samples_split
        self.max_depth = max_depth
        self.n_feats = n_feats
        self.criterion = criterion.lower()
        random.seed(random_state)
        self.trees = Pointer[DecisionTree, MutUntrackedOrigin].unsafe_dangling()

    def __deinit__(deinit self):
        for i in range(self.n_trees):
            self.trees.unsafe_offset(i).unsafe_deinit_pointee()
        self.trees.unsafe_free()

    def fit(mut self, X: Matrix, y: Matrix) raises:
        """Build a forest of trees from the training set."""
        self.trees = alloc(Layout[DecisionTree](length=self.n_trees)).unsafe_leak()
        var _y = y if y.width == 1 else y.reshape(y.size, 1)
        var n_feats = self.n_feats
        if self.n_feats < 1:
            if self.criterion == 'mse':
                n_feats = X.width
            else:
                n_feats = math.sqrt(X.width)

        def p(i: Int) {imm}:
            var tree = DecisionTree(
                min_samples_split = self.min_samples_split,
                max_depth = self.max_depth,
                n_feats = n_feats,
                random_state = -1,
                criterion = self.criterion
            )
            try:
                var X_samp, y_samp_with_weights = bootstrap_sample(X, _y)
                tree.fit_weighted(X_samp, y_samp_with_weights)
            except e:
                print('Error:', e)
            self.trees.unsafe_offset(i).unsafe_write(tree)
            self.trees.unsafe_offset(i)[]._moveinit_(tree)
        parallelize(p, self.n_trees)

    def predict(self, X: Matrix) raises -> Matrix:
        """Predict class or regression value for X.
        
        Returns:
            The predicted values.
        """
        var tree_preds = Matrix(X.height, self.n_trees)

        def predict_per_tree(i: Int) {mut tree_preds, self, X}:
            try:
                tree_preds['', i] = self.trees.unsafe_offset(i)[].predict(X)
            except e:
                print('Error:', e)
        parallelize(predict_per_tree, self.n_trees)

        var y_predicted = Matrix(X.height, 1)

        def predict_per_sample(i: Int) {imm}:
            try:
                y_predicted.data.unsafe_offset(i)[] = _predict(tree_preds[i], self.criterion)
            except e:
                print('Error:', e)
        parallelize(predict_per_sample, tree_preds.height)
        return y_predicted^

    def save(self, path: String) raises:
        """Save model data necessary for prediction to the specified path."""
        var _path = path if path.endswith('.mjml') else path + '.mjml'
        with open(_path, "w") as f:
            f.write_bytes(UInt8(Self.MODEL_ID).as_bytes())
            f.write_bytes(UInt8(materialize[self.criterion_ids]().index(self.criterion)).as_bytes())
            f.write_bytes(UInt64(self.n_trees).as_bytes())
            for t_i in range(self.n_trees):
                var node_list = List[Node]()
                var children_index_list = List[Tuple[Int, Int]]()
                var stack = List([self.trees.unsafe_offset(t_i)[].root.value()[].copy()])
                while len(stack) > 0:
                    var node = stack.pop()
                    var children_index = (-1, -1)
                    if node.left:
                        stack.insert(0, node.left.value()[].copy())
                        children_index[0] = len(stack) + len(node_list)
                    if node.right:
                        stack.insert(0, node.right.value()[].copy())
                        children_index[1] = len(stack) + len(node_list)
                    node_list.append(node^)
                    children_index_list.append(children_index)
                f.write_bytes(UInt64(len(node_list)).as_bytes())
                for i, node in enumerate(node_list):
                    f.write_bytes(UInt64(node.feature).as_bytes())
                    f.write_bytes(node.threshold.as_bytes())
                    f.write_bytes(UInt64(children_index_list[i][0]).as_bytes())
                    f.write_bytes(UInt64(children_index_list[i][1]).as_bytes())
                    f.write_bytes(node.value.as_bytes())

    @staticmethod
    def load(path: String) raises -> Self:
        """Load a saved model from the specified path for prediction."""
        var _path = path if path.endswith('.mjml') else path + '.mjml'
        var model = Self()
        with open(_path, "r") as f:
            var id = f.read_bytes(1)[0]
            if id < 1 or id > UInt8(MODEL_IDS.length-1):
                raise Error('Input file with invalid metadata!')
            elif id != Self.MODEL_ID:
                raise Error('Based on the metadata, ', _path, ' belongs to ', materialize[MODEL_IDS]()[id], ' algorithm!')
            model.criterion = materialize[Self.criterion_ids]()[f.read_bytes(1)[0]]
            model.n_trees = Int(f.read_bytes(8).unsafe_ptr().unsafe_bitcast[UInt64]()[])
            model.trees = alloc(Layout[DecisionTree](length=model.n_trees)).unsafe_leak()
            for t_i in range(model.n_trees):
                var tree = DecisionTree()
                var node_size = Int(f.read_bytes(8).unsafe_ptr().unsafe_bitcast[UInt64]()[])
                var node_list = List[Pointer[Node, MutUntrackedOrigin]]()
                var children_index_list = List[Tuple[Int, Int]]()
                for _ in range(node_size):
                    var feature = Int(f.read_bytes(8).unsafe_ptr().unsafe_bitcast[UInt64]()[])
                    var threshold = f.read_bytes(4).unsafe_ptr().unsafe_bitcast[Float32]()[]
                    var left = Int(f.read_bytes(8).unsafe_ptr().unsafe_bitcast[UInt64]()[])
                    var right = Int(f.read_bytes(8).unsafe_ptr().unsafe_bitcast[UInt64]()[])
                    var value = f.read_bytes(4).unsafe_ptr().unsafe_bitcast[Float32]()[]
                    var node = alloc(Layout[Node](length=1)).unsafe_leak()
                    node.unsafe_write(Node(feature=feature, threshold=threshold, value=value))
                    node_list.append(node)
                    children_index_list.append((left, right))
                tree.root = node_list[0]
                for i in range(node_size):
                    if children_index_list[i][0] != -1:
                        node_list[i][].left = node_list[children_index_list[i][0]]
                    if children_index_list[i][1] != -1:
                        node_list[i][].right = node_list[children_index_list[i][1]]
                model.trees.unsafe_offset(t_i).unsafe_write(tree)
                model.trees.unsafe_offset(t_i)[]._moveinit_(tree)
        return model^

    def __init__(out self, params: Dict[String, String]) raises:
        """Construct from a hyperparameter dictionary."""
        if 'n_trees' in params:
            self.n_trees = atol(String(params['n_trees']))
        else:
            self.n_trees = 10
        if 'min_samples_split' in params:
            self.min_samples_split = atol(String(params['min_samples_split']))
        else:
            self.min_samples_split = 2
        if 'max_depth' in params:
            self.max_depth = atol(String(params['max_depth']))
        else:
            self.max_depth = 100
        if 'n_feats' in params:
            self.n_feats = atol(String(params['n_feats']))
        else:
            self.n_feats = -1
        if 'criterion' in params:
            self.criterion = params['criterion'].lower()
        else:
            self.criterion = 'gini'
        if 'random_state' in params:
            random.seed(atol(String(params['random_state'])))
        else:
            random.seed(42)
        self.trees = Pointer[DecisionTree, MutUntrackedOrigin].unsafe_dangling()
