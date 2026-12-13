from mojmelo.linalg.Matrix import Matrix
from mojmelo.linalg.utils import elemwise_matrix, add, dot_unrolled, _check_finite
from mojmelo.utils.utils import euclidean_distance, squared_euclidean_distance, MODEL_IDS
from std import math, random
from std.algorithm import vectorize
from mojmelo.utils.algorithm import parallelize

struct KMeans(Copyable):
    """K-Means clustering."""
    var k: Int
    """The number of clusters to form as well as the number of centroids to generate."""
    var init: String
    """Method for initialization -> 'kmeans++', 'random'."""
    var n_centroid_init: Int
    """The number of candidate centroids to be initialized."""
    var max_iters: Int
    """Maximum number of iterations of the k-means algorithm for a single run."""
    var converge: String
    """The converge method:
    Change in centroids <= tol -> 'centroid';
    Change in inertia <= tol -> 'inertia';
    Exact change in labels -> 'label'.
    """
    var tol: Float32
    """Absolute tolerance value."""
    var random_state: Int
    """Determines random number generation for centroid initialization."""
    var labels: List[Int]
    var _centroids: Matrix
    var inertia: Float32
    """Sum of squared distances of samples to their closest cluster center."""
    var X_mean: Matrix
    comptime MODEL_ID = 5

    def __init__(out self, k: Int = 5, init: String = 'kmeans++', n_centroid_init: Int = 1, max_iters: Int = 100, converge: String = 'centroid', tol: Float32 = 1e-4, random_state: Int = -1):
        self.k = k
        self.init = init.lower()
        self.n_centroid_init = n_centroid_init
        self.max_iters = max_iters
        self.converge = converge.lower()
        self.tol = tol
        self.random_state = random_state

        self.labels = List[Int]()
        self._centroids = Matrix(0, 0)
        self.inertia = 0.0
        self.X_mean = Matrix(0, 0)

    def fit(mut self, X: Matrix) raises:
        """Compute cluster centers and cluster index for each sample."""
        if self.k < 1:
            raise Error("KMeans.fit: k must be >= 1.")
        if self.n_centroid_init < 1:
            raise Error("KMeans.fit: n_centroid_init must be >= 1.")
        if self.init != 'kmeans++' and self.init != 'random':
            raise Error("KMeans.fit: init must be 'kmeans++' or 'random'.")
        if self.converge != 'centroid' and self.converge != 'inertia' and self.converge != 'label':
            raise Error("KMeans.fit: converge must be 'centroid', 'inertia' or 'label'.")
        if self.max_iters < 1:
            raise Error("KMeans.fit: max_iters must be >= 1.")
        if self.tol < 0:
            raise Error("KMeans.fit: tol must be >= 0.")
        if X.height == 0 or X.width == 0:
            raise Error("KMeans.fit: Input matrix is empty.")
        _check_finite(X, 'KMeans.fit')
        if self.k > X.height:
            raise Error("KMeans.fit: k cannot exceed the number of samples.")
        if self.random_state >= 0:
            random.seed(self.random_state)
        else:
            random.seed()
        self.inertia = 0.0

        # Mean centering
        self.X_mean = Matrix.zeros(1, X.width)

        def p(col: Int) {X, mut self}:
            var x_ptr = X.data.unsafe_offset(col)
            def mean[simd_width: Int](i: Int) {mut self, col, mut x_ptr, X}:
                self.X_mean.store[1](
                    0,
                    col,
                    self.X_mean.load[1](0, col) + (x_ptr.unsafe_strided_load[width=simd_width](X.width).reduce_add().cast[DType.float64]() / Float64(X.height)).cast[DType.float32]()
                )
                x_ptr = x_ptr.unsafe_offset(simd_width * X.width)
            vectorize[X.simd_width](X.height, mean)

        parallelize(p, X.width)
        var X_ = X - self.X_mean

        self._centroids = self._initial_centroids(X_)
        var X_norms = X_.ele_mul(X_).sum(axis=1)
        var C_norms = self._centroids.ele_mul(self._centroids).sum(axis=1).T()
        var dist_from_centroids = (X_ * self._centroids.T()) * -2.0
        dist_from_centroids += X_norms
        dist_from_centroids += C_norms
        self.labels = dist_from_centroids.argmin(axis=1)
        var centroids_old = self._centroids
        var labels_old = self.labels.copy()
        var inertia_old = self.inertia

        for i in range(self.max_iters):
            self._centroids = self._get_centroids(dist_from_centroids, X_)
            self.labels = self._create_labels(dist_from_centroids, X_, X_norms)
            if self._is_converged(dist_from_centroids, centroids_old, labels_old, inertia_old):
                break
            centroids_old = self._centroids
            labels_old = self.labels.copy()
            inertia_old = self.inertia
            if i == self.max_iters - 1:
                self.inertia = dist_from_centroids.min(axis=1).sum()

    def _get_centroids(mut self, dist_from_centroids: Matrix, X: Matrix) raises -> Matrix:
        var centroids = Matrix.zeros(self.k, X.width)
        var cluster_sizes = Matrix.zeros(self.k, 1)
        self.inertia = 0.0
        for idx in range(X.height):
            var label = self.labels[idx]
            self.inertia += dist_from_centroids[idx, label]
            cluster_sizes.data.unsafe_offset(label)[] += 1.0
            # write directly into centroid row pointer
            var c_ptr = centroids.data.unsafe_offset(label * X.width)
            var x_ptr = X.data.unsafe_offset(idx * X.width)
            elemwise_matrix[DType.float32, centroids.simd_width, add](c_ptr, c_ptr, x_ptr, X.width)
        return centroids / cluster_sizes.where(cluster_sizes == 0.0, 1.0, cluster_sizes)

    @inline(.always)
    def _is_converged(mut self, dist_from_centroids: Matrix, centroids_old: Matrix, 
                    labels_old: List[Int], inertia_old: Float32) raises -> Bool:
        if self.converge == 'centroid':
            if euclidean_distance(centroids_old, self._centroids) <= self.tol:
                self.inertia = dist_from_centroids.min(axis=1).sum()
                return True
            return False
        if self.converge == 'inertia':
            if abs(inertia_old - self.inertia) <= self.tol:
                self._centroids = centroids_old
                self.labels = labels_old.copy()
                return True
            return False
        return labels_old == self.labels

    def _initial_centroids(self, X: Matrix) raises -> Matrix:
        var candidate_centroids = List[Matrix]()
        var inertia_values = Matrix(1, self.n_centroid_init)
        if self.init == 'random':
            for idc in range(self.n_centroid_init):
                candidate_centroids.append(X[Matrix.rand_choice(X.height, self.k, replace=False, seed = False)])
                var dist_from_centroids = Matrix(X.height, self.k)
                for i in range(self.k):
                    # Compute distances to the nearest centroid
                    var c_ptr = candidate_centroids[idc].data.unsafe_offset(i * X.width)

                    def p(row: Int) {X, c_ptr, mut dist_from_centroids, i}:
                        var x_ptr = X.data.unsafe_offset(row * X.width)
                        var acc: Float32 = 0.0

                        def sq[simd_width: Int](col: Int) {x_ptr, c_ptr, mut acc}:
                            var d = x_ptr.unsafe_load[width=simd_width](col) - c_ptr.unsafe_load[width=simd_width](col)
                            acc += (d * d).reduce_add()
                        vectorize[Matrix.simd_width](X.width, sq)
                        dist_from_centroids.store[1](row, i, acc)
                    parallelize(p, X.height)
                inertia_values.data.unsafe_offset(idc)[] = dist_from_centroids.min(axis=1).sum()
        else:
            # Initialize centroids using KMeans++
            self._kmeans_plus_plus(X, candidate_centroids, inertia_values)
        return candidate_centroids[inertia_values.argmin()]

    def predict(self, X: Matrix) raises -> List[Int]:
        """Predict cluster index for each sample.

        Returns:
            List of cluster indices.
        """
        var X_ = X - self.X_mean
        var dist_from_centroids = Matrix(X_.height, self.k)
        for idc in range(self.k):
            dist_from_centroids['', idc] = squared_euclidean_distance(X_, self._centroids[idc], 1)
        return dist_from_centroids.argmin(axis=1)

    def fit_predict(mut self, X: Matrix) raises -> List[Int]:
        """Compute cluster centers and predict cluster index for each sample.

        Returns:
            List of cluster indices.
        """
        self.fit(X)
        return self.labels.copy()

    def save(self, path: String) raises:
        """Save model data necessary for prediction to the specified path."""
        if self._centroids.height == 0:
            raise Error("KMeans.save: Cannot save a model that has not been fitted.")
        var _path = path if path.endswith('.mjml') else path + '.mjml'
        with open(_path, "w") as f:
            f.write_bytes(UInt8(Self.MODEL_ID).as_bytes())
            f.write_bytes(UInt64(self.k).as_bytes())
            f.write_bytes(UInt64(self._centroids.size).as_bytes())
            f.write_bytes(Span(unsafe_ptr=self._centroids.data.unsafe_bitcast[UInt8](), length=4*self._centroids.size))
            f.write_bytes(Span(unsafe_ptr=self.X_mean.data.unsafe_bitcast[UInt8](), length=4*self.X_mean.size))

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
            var k = Int(f.read_bytes(8).unsafe_ptr().unsafe_bitcast[UInt64]()[])
            var n_features = Int(f.read_bytes(8).unsafe_ptr().unsafe_bitcast[UInt64]()[]) // k
            model.k = k
            var centroids = f.read_bytes(4 * k * n_features)
            model._centroids = Matrix(k, n_features, Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(centroids.unsafe_ptr())))
            _ = centroids
            var X_mean = f.read_bytes(4 * n_features)
            model.X_mean = Matrix(1, n_features, Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(X_mean.unsafe_ptr())))
            _ = X_mean
        return model^

    def centroids(self) raises -> Matrix:
        return self._centroids + self.X_mean

    def _kmeans_plus_plus(self, X: Matrix, mut candidate_centroids: List[Matrix], mut inertia_values: Matrix) raises:
        for idc in range(self.n_centroid_init):
            candidate_centroids.append(Matrix(self.k, X.width))
            candidate_centroids[idc][0] = X[Int(random.random_ui64(0, UInt64(X.height - 1)))]

            var min_distances = Matrix.full(X.height, 1, math.inf[DType.float32]())

            for i in range(1, self.k):
                # squared euclidean
                var dists = Matrix(X.height, 1)
                var c_ptr = candidate_centroids[idc].data.unsafe_offset((i - 1) * X.width)

                def p(row: Int) {imm}:
                    var x_ptr = X.data.unsafe_offset(row * X.width)
                    var acc: Float32 = 0.0

                    def sq[simd_width: Int](col: Int) {x_ptr, c_ptr, mut acc}:
                        var d = x_ptr.unsafe_load[width=simd_width](col) - c_ptr.unsafe_load[width=simd_width](col)
                        acc += (d * d).reduce_add()
                    vectorize[Matrix.simd_width](X.width, sq)
                    dists.data.unsafe_offset(row)[] = acc
                parallelize(p, X.height)

                for row in range(X.height):
                    if dists.data.unsafe_offset(row)[] < min_distances.data.unsafe_offset(row)[]:
                        min_distances.data.unsafe_offset(row)[] = dists.data.unsafe_offset(row)[]
                var total = min_distances.sum()
                var rand_prob = random.random_float64().cast[DType.float32]() * total
                var cumsum: Float32 = 0.0
                for idp in range(X.height):
                    cumsum += min_distances.data.unsafe_offset(idp)[]
                    if cumsum >= rand_prob:
                        candidate_centroids[idc][i] = X[idp]
                        break

            var dists_last = Matrix(X.height, 1)
            var c_ptr_last = candidate_centroids[idc].data.unsafe_offset((self.k - 1) * X.width)

            def p_last(row: Int) {imm}:
                var x_ptr = X.data.unsafe_offset(row * X.width)
                var acc: Float32 = 0.0

                def sq_last[simd_width: Int](col: Int) {x_ptr, c_ptr_last, mut acc}:
                    var d = x_ptr.unsafe_load[width=simd_width](col) - c_ptr_last.unsafe_load[width=simd_width](col)
                    acc += (d * d).reduce_add()
                vectorize[X.simd_width](X.width, sq_last)
                dists_last.data.unsafe_offset(row)[] = acc
            parallelize(p_last, X.height)
            for row in range(X.height):
                if dists_last.data.unsafe_offset(row)[] < min_distances.data.unsafe_offset(row)[]:
                    min_distances.data.unsafe_offset(row)[] = dists_last.data.unsafe_offset(row)[]
            inertia_values.data.unsafe_offset(idc)[] = min_distances.sum()

    @inline(.always)
    def _create_labels(self, mut dist_from_centroids: Matrix, X: Matrix, X_norms: Matrix) raises -> List[Int]:
        var labels = List[Int](capacity=X.height)
        labels.resize(X.height, 0)
        var C_norms = self._centroids.ele_mul(self._centroids).sum(axis=1)

        def p(row: Int) {X, self, X_norms, C_norms, mut dist_from_centroids, mut labels}:
            var best = 0
            var best_dist: Float32 = math.inf[DType.float32]()

            var x_ptr = X.data.unsafe_offset(row * X.width)

            for i in range(self.k):
                var c_ptr = self._centroids.data.unsafe_offset(i * X.width)

                var dot = dot_unrolled[DType.float32, X.simd_width](x_ptr, c_ptr, X.width).cast[DType.float64]()

                var dist = (X_norms.data.unsafe_offset(row)[].cast[DType.float64]() -
                            2.0 * dot + C_norms.data.unsafe_offset(i)[].cast[DType.float64]()).cast[DType.float32]()
                dist_from_centroids.store[1](row, i, dist)

                if dist < best_dist:
                    best_dist = dist
                    best = i

            labels[row] = best
        parallelize(p, X.height)

        return labels^
