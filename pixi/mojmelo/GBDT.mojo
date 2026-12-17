from mojmelo.internal.BDecisionTree import BDecisionTree
from mojmelo.DecisionTree import Node
from mojmelo.linalg.Matrix import Matrix
from mojmelo.utils.utils import CV, sigmoid, log_g, log_h, mse_g, mse_h, softmax_g, softmax_h, softmax_link, MODEL_IDS
from mojmelo.utils.algorithm import parallelize
from std.memory import alloc, Layout

struct GBDT(CV, Copyable):
	"""Gradient Boosting with support for both classification and regression."""
	var criterion: String
	"""The method to measure the quality of a split:
    For binary classification -> 'log';
	For multi-class classification -> 'softmax';
    For regression -> 'mse'."""
	var loss_g: def(Matrix, Matrix) thin raises -> Matrix
	var loss_h: def(Matrix) thin raises -> Matrix
	var n_trees: Int
	"""The number of boosting stages to perform."""
	var min_samples_split: Int
	"""The minimum number of samples required to split an internal node."""
	var max_depth: Int
	"""The maximum depth of the tree."""
	var learning_rate: Float32
	"""Learning rate."""
	var reg_lambda: Float32
	"""The L2 regularization parameter."""
	var reg_alpha: Float32
	"""The L1 regularization parameter."""
	var gamma: Float32
	"""Minimum loss reduction required to make a further partition on a leaf node of the tree."""
	var n_bins: Int
	"""Generates histogram boundaries as possible threshold values when n_bins >= 2 instead of all possible values."""
	var trees: Pointer[BDecisionTree, MutUntrackedOrigin]
	var score_start: Float32
	var num_class: Int
	comptime MODEL_ID = 11
	comptime criterion_ids: List[String] = ['log', 'softmax', 'mse']

	def __init__(out self,
		criterion: String = 'log',
		n_trees: Int = 10, min_samples_split: Int = 10, max_depth: Int = 3,
		learning_rate: Float32 = 0.1, reg_lambda: Float32 = 1.0, reg_alpha: Float32 = 0.0, gamma: Float32 = 0.0, n_bins: Int = 0
		):
		self.criterion = criterion.lower()
		if self.criterion == 'log':
			self.loss_g = log_g
			self.loss_h = log_h
		elif self.criterion == 'softmax':
			self.loss_g = softmax_g
			self.loss_h = softmax_h
		else:
			self.loss_g = mse_g
			self.loss_h = mse_h
		self.n_trees = n_trees
		self.min_samples_split = min_samples_split
		self.max_depth = max_depth
		self.learning_rate = learning_rate
		self.reg_lambda = reg_lambda
		self.reg_alpha = reg_alpha
		self.gamma = gamma
		self.n_bins = n_bins
		self.trees = Pointer[BDecisionTree, MutUntrackedOrigin].unsafe_dangling()
		self.score_start = 0.0
		self.num_class = 0

	def __deinit__(deinit self):
		for i in range(self.n_trees):
			self.trees.unsafe_offset(i).unsafe_deinit_pointee()
		self.trees.unsafe_free()

	def fit(mut self, X: Matrix, y: Matrix) raises:
		"""Fit the gradient boosting model."""
		var X_F = X.asorder('f')
		var score: Matrix
		if self.criterion == 'softmax':
			self.num_class = len(y.unique())
			self.score_start = 0.0
			self.trees = alloc(Layout[BDecisionTree](length=self.n_trees * self.num_class)).unsafe_leak()
			score = Matrix.zeros(X.height, self.num_class)
		else:
			self.num_class = 1
			self.trees = alloc(Layout[BDecisionTree](length=self.n_trees)).unsafe_leak()
			self.score_start = y.mean()
			score = Matrix.full(X.height, 1, self.score_start)

		for i in range(self.n_trees):
			var t_i = i

			def p(k: Int) {self, y, mut score, X_F, t_i, X}:
				try:
					var g = self.loss_g(y, score)
					var h = self.loss_h(score)
					var tree = BDecisionTree(min_samples_split = self.min_samples_split, max_depth = self.max_depth, reg_lambda = self.reg_lambda, reg_alpha = self.reg_alpha, gamma = self.gamma, n_bins=self.n_bins)
					tree.fit(X_F, g=g['', k], h=h['', k])
					(self.trees.unsafe_offset(t_i * self.num_class + k)).unsafe_write(tree)
					self.trees.unsafe_offset(t_i * self.num_class + k)[]._moveinit_(tree)
					score['', k] += self.learning_rate * self.trees.unsafe_offset(t_i * self.num_class + k)[].predict(X)
				except e:
					print('Error:', e)
			parallelize(p, self.num_class)

	def predict(self, X: Matrix) raises -> Matrix:
		"""Predict class or regression value for X.

        Returns:
            The predicted values.
        """
		var scores = Matrix(X.height, self.num_class)

		def per_class(k: Int) {mut scores, self, X}:
			var score = Matrix(X.height, self.n_trees)

			def per_tree(i: Int) {mut score, self, k, X}:
				try:
					score['', i] = self.learning_rate * self.trees.unsafe_offset(i * self.num_class + k)[].predict(X)
				except e:
					print('Error:', e)
			parallelize(per_tree, self.n_trees)
			try:
				scores['', k] = score.sum(axis=1) + self.score_start
			except e:
				print('Error:', e)
		parallelize(per_class, self.num_class)
		if self.criterion == 'mse':
			return scores^
		if self.criterion == 'softmax':
			return softmax_link(scores).argmax_f(axis=1) # predicted class
		scores = sigmoid(scores)
		return scores.where(scores >= 0.5, 1.0, 0.0)

	def save(self, path: String) raises:
		"""Save model data necessary for prediction to the specified path."""
		var _path = path if path.endswith('.mjml') else path + '.mjml'
		with open(_path, "w") as f:
			f.write_bytes(UInt8(Self.MODEL_ID).as_bytes())
			f.write_bytes(UInt8(materialize[self.criterion_ids]().index(self.criterion)).as_bytes())
			f.write_bytes(self.learning_rate.as_bytes())
			f.write_bytes(self.score_start.as_bytes())
			f.write_bytes(UInt64(self.n_trees).as_bytes())
			f.write_bytes(UInt64(self.num_class).as_bytes())
			for t_i in range(self.n_trees * self.num_class):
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
			model.learning_rate = f.read_bytes(4).unsafe_ptr().unsafe_bitcast[Float32]()[]
			model.score_start = f.read_bytes(4).unsafe_ptr().unsafe_bitcast[Float32]()[]
			model.n_trees = Int(f.read_bytes(8).unsafe_ptr().unsafe_bitcast[UInt64]()[])
			model.num_class = Int(f.read_bytes(8).unsafe_ptr().unsafe_bitcast[UInt64]()[])
			model.trees = alloc(Layout[BDecisionTree](length=model.n_trees * model.num_class)).unsafe_leak()
			for t_i in range(model.n_trees * model.num_class):
				var tree = BDecisionTree()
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
		if 'criterion' in params:
			self.criterion = params['criterion'].lower()
		else:
			self.criterion = 'log'
		if self.criterion == 'log':
			self.loss_g = log_g
			self.loss_h = log_h
		else:
			self.loss_g = mse_g
			self.loss_h = mse_h
		if 'n_trees' in params:
			self.n_trees = atol(String(params['n_trees']))
		else:
			self.n_trees = 10
		if 'min_samples_split' in params:
			self.min_samples_split = atol(String(params['min_samples_split']))
		else:
			self.min_samples_split = 10
		if 'max_depth' in params:
			self.max_depth = atol(String(params['max_depth']))
		else:
			self.max_depth = 3
		if 'learning_rate' in params:
			self.learning_rate = atof(String(params['learning_rate'])).cast[DType.float32]()
		else:
			self.learning_rate = 0.1
		if 'reg_lambda' in params:
			self.reg_lambda = atof(String(params['reg_lambda'])).cast[DType.float32]()
		else:
			self.reg_lambda = 1.0
		if 'reg_alpha' in params:
			self.reg_alpha = atof(String(params['reg_alpha'])).cast[DType.float32]()
		else:
			self.reg_alpha = 0.0
		if 'gamma' in params:
			self.gamma = atof(String(params['gamma'])).cast[DType.float32]()
		else:
			self.gamma = 0.0
		if 'n_bins' in params:
			self.n_bins = atol(String(params['n_bins']))
		else:
			self.n_bins = 0
		self.trees = Pointer[BDecisionTree, MutUntrackedOrigin].unsafe_dangling()
		self.score_start = 0.0
		self.num_class = 0
