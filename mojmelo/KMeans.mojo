from mojmelo.linalg.Matrix import Matrix
from mojmelo.linalg.utils import elemwise_matrix, add, _check_finite
from mojmelo.utils.utils import euclidean_distance, MODEL_IDS
from mojmelo.utils.algorithm import reduction
from std import math, random
from std.algorithm import vectorize
from std.runtime import parallelism_level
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
    """Relative tolerance: converged when change <= tol * scale."""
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
        if not (self.tol >= 0):  # also rejects NaN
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

        # Mean centering. The same pass also yields each column's variance, which gives the
        # scale for the relative tolerance in 'centroid' mode.
        self.X_mean = Matrix.zeros(1, X.width)
        var col_var = List[Float64](length=X.width, fill=0.0)

        def p(col: Int) {X, mut self, mut col_var}:
            var x_ptr = X.data.unsafe_offset(col)
            # Accumulate around a shift (the column's first value) so that E[d^2] - E[d]^2 stays
            # accurate even when the column has a large offset.
            var shift = x_ptr[].cast[DType.float64]()
            var s = 0.0
            var ss = 0.0
            def stats[simd_width: Int](i: Int) {mut x_ptr, X, shift, mut s, mut ss}:
                var d = x_ptr.unsafe_strided_load[width=simd_width](X.width).cast[DType.float64]() - shift
                s += d.reduce_add()
                ss += (d * d).reduce_add()
                x_ptr = x_ptr.unsafe_offset(simd_width * X.width)
            vectorize[X.simd_width](X.height, stats)
            var n = Float64(X.height)
            var mean_d = s / n
            self.X_mean.store[1](0, col, (shift + mean_d).cast[DType.float32]())
            col_var[col] = max(ss / n - mean_d * mean_d, 0.0)

        parallelize(p, X.width)
        var X_ = X - self.X_mean

        # RMS distance of the samples to the data mean = sqrt(sum of the feature variances).
        var shift_scale = math.sqrt(reduction.sum(Span(unsafe_ptr=col_var.unsafe_ptr(), length=len(col_var)))).cast[DType.float32]()

        self._centroids = self._initial_centroids(X_)

        self.labels = List[Int](length=X.height, fill=0)
        # Distance of each sample to its assigned centroid.
        var min_dist = List[Float32](length=X.height, fill=0.0)
        # Per-chunk partial sums/sizes; after each pass rows [0, k) / entries [0, k) hold the totals.
        var part_sums = Matrix(0, 0)
        var part_sizes = List[Int]()

        # One fused pass: assign labels, record min distances + inertia, accumulate cluster sums.
        # After it, (labels, min_dist, inertia, sums) all correspond to `self._centroids`.
        self._assign_accumulate(X_, min_dist, part_sums, part_sizes)
        var centroids_old = self._centroids
        var labels_old = self.labels.copy()
        var inertia_old = self.inertia

        for _ in range(self.max_iters):
            self._centroids = self._update_centroids(part_sums, part_sizes, min_dist, X_)
            self._assign_accumulate(X_, min_dist, part_sums, part_sizes)
            if self._is_converged(centroids_old, labels_old, inertia_old, shift_scale):
                break
            centroids_old = self._centroids
            labels_old = self.labels.copy()
            inertia_old = self.inertia

    def _assign_accumulate(mut self, X: Matrix, mut min_dist: List[Float32], mut part_sums: Matrix, mut part_sizes: List[Int]) raises:
        """Assign every sample to its nearest centroid and, in the same pass over X,
        accumulate per-cluster sums and sizes.

        Rows are split into contiguous chunks; each chunk owns a private (k x width) block of
        `part_sums` / k-sized block of `part_sizes`, so the parallel pass needs no locks.
        The blocks are then reduced into block 0 (rows [0, k)), which is what
        `_update_centroids` reads. Also sets `self.labels`, `min_dist` and `self.inertia`.
        """
        var n = X.height
        var k = self.k
        var width = X.width
        var n_chunks = min(parallelism_level(), max(1, n // 512))
        var rows_per_chunk = (n + n_chunks - 1) // n_chunks

        part_sums = Matrix.zeros(n_chunks * k, width)
        part_sizes = List[Int](length=n_chunks * k, fill=0)
        var part_inertia = List[Float64](length=n_chunks, fill=0.0)

        def p(chunk: Int) {X, mut self, mut min_dist, mut part_sums, mut part_sizes, mut part_inertia, rows_per_chunk, k, width}:
            var start = chunk * rows_per_chunk
            var end = min(start + rows_per_chunk, X.height)
            var acc = 0.0
            for row in range(start, end):
                var best = 0
                var best_dist: Float32 = math.inf[DType.float32]()
                for i in range(k):
                    var dist = _sq_dist(X, row, self._centroids, i)
                    if dist < best_dist:
                        best_dist = dist
                        best = i
                self.labels[row] = best
                min_dist[row] = best_dist
                acc += best_dist.cast[DType.float64]()
                var slot = chunk * k + best
                part_sizes[slot] += 1
                var c_ptr = part_sums.data.unsafe_offset(slot * width)
                var x_ptr = X.data.unsafe_offset(row * width)
                elemwise_matrix[DType.float32, Matrix.simd_width, add](c_ptr, c_ptr, x_ptr, width)
            part_inertia[chunk] = acc

        parallelize(p, n_chunks)

        # Reduce the per-chunk partials into block 0, parallel over clusters.
        def r(c: Int) {mut part_sums, mut part_sizes, n_chunks, k, width}:
            var dst = part_sums.data.unsafe_offset(c * width)
            for ch in range(1, n_chunks):
                var slot = ch * k + c
                var src = part_sums.data.unsafe_offset(slot * width)
                elemwise_matrix[DType.float32, Matrix.simd_width, add](dst, dst, src, width)
                part_sizes[c] += part_sizes[slot]

        if n_chunks > 1:
            parallelize(r, k)

        var total = 0.0
        for ch in range(n_chunks):
            total += part_inertia[ch]
        self.inertia = total.cast[DType.float32]()

    def _update_centroids(self, mut sums: Matrix, mut sizes: List[Int], min_dist: List[Float32], X: Matrix) raises -> Matrix:
        """Turn the accumulated sums (rows [0, k) of `sums`) into centroids.

        Empty clusters are relocated onto the sample farthest from its assigned centroid
        (taken only from clusters that keep >= 1 member); the donor's sum is adjusted so
        its mean stays exact.
        """
        var width = X.width

        var any_empty = False
        for c in range(self.k):
            if sizes[c] == 0:
                any_empty = True
                break

        if any_empty:
            var taken = List[Bool](length=X.height, fill=False)
            for c in range(self.k):
                if sizes[c] > 0:
                    continue
                var far_idx = -1
                var far_dist: Float32 = -1.0
                for idx in range(X.height):
                    if taken[idx] or sizes[self.labels[idx]] <= 1:
                        continue
                    var d = min_dist[idx]
                    if d > far_dist:
                        far_dist = d
                        far_idx = idx
                if far_idx < 0:
                    continue  # cannot happen while n >= k, kept as a safe guard
                var donor = self.labels[far_idx]
                taken[far_idx] = True
                sizes[donor] -= 1
                sizes[c] = 1
                for j in range(width):
                    var v = X.load[1](far_idx, j)
                    sums.store[1](donor, j, sums.load[1](donor, j) - v)
                    sums.store[1](c, j, v)

        # Sums -> means.
        var centroids = Matrix.zeros(self.k, width)
        for c in range(self.k):
            var size = sizes[c]
            if size > 0:
                var s = Float32(size)
                for j in range(width):
                    centroids.store[1](c, j, sums.load[1](c, j) / s)
        return centroids^

    @inline(.always)
    def _is_converged(self, centroids_old: Matrix, labels_old: List[Int], inertia_old: Float32, shift_scale: Float32) raises -> Bool:
        if self.converge == 'centroid':
            return euclidean_distance(centroids_old, self._centroids) <= self.tol * shift_scale
        if self.converge == 'inertia':
            return abs(inertia_old - self.inertia) <= self.tol * inertia_old
        return labels_old == self.labels

    def _initial_centroids(self, X: Matrix) raises -> Matrix:
        var candidate_centroids = List[Matrix]()
        var inertia_values = Matrix(1, self.n_centroid_init)
        if self.init == 'random':
            var dists = Matrix(X.height, 1)
            for idc in range(self.n_centroid_init):
                candidate_centroids.append(X[Matrix.rand_choice(X.height, self.k, replace=False, seed = False)])
                # Running minimum distance to the nearest centroid.
                var min_distances = Matrix.full(X.height, 1, math.inf[DType.float32]())
                var total = 0.0
                for i in range(self.k):
                    _sq_dists(X, candidate_centroids[idc], i, dists, 0)
                    total = _update_min_dists(dists, min_distances)
                inertia_values.data.unsafe_offset(idc)[] = total.cast[DType.float32]()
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
            _sq_dists(X_, self._centroids, idc, dist_from_centroids, idc)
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
                raise Error('KMeans.load: Input file with invalid metadata!')
            elif id != Self.MODEL_ID:
                raise Error('KMeans.load: Based on the metadata, ', _path, ' belongs to ', materialize[MODEL_IDS]()[id], ' algorithm!')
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
            var dists = Matrix(X.height, 1)
            var total = 0.0

            for i in range(1, self.k + 1):
                _sq_dists(X, candidate_centroids[idc], i - 1, dists, 0)
                total = _update_min_dists(dists, min_distances)
                if i == self.k:
                    break

                # D^2 sampling. Only points with strictly positive weight are eligible, and
                # every row i in [1, k) is guaranteed to be written (no uninitialized rows).
                var chosen = -1
                if total > 0.0:
                    var rand_prob = random.random_float64() * total
                    var cumsum = 0.0
                    var last_positive = -1
                    for idp in range(X.height):
                        var w = min_distances.data.unsafe_offset(idp)[].cast[DType.float64]()
                        if w > 0.0:
                            last_positive = idp
                            cumsum += w
                            if cumsum >= rand_prob:
                                chosen = idp
                                break
                    if chosen < 0:
                        # Rounding left cumsum just below rand_prob: take the last eligible point.
                        chosen = last_positive
                if chosen < 0:
                    # Every point coincides with an existing centroid (fewer than k distinct
                    # points): a duplicate centroid is unavoidable, pick any point.
                    chosen = Int(random.random_ui64(0, UInt64(X.height - 1)))
                candidate_centroids[idc][i] = X[chosen]
            # `total` is the sum of min distances after all k centroids were placed.
            inertia_values.data.unsafe_offset(idc)[] = total.cast[DType.float32]()

@inline(.always)
def _update_min_dists(dists: Matrix, mut min_distances: Matrix) -> Float64:
    """min_distances = elementwise min(min_distances, dists); returns the new sum (float64)."""
    var total = 0.0
    def minimum[simd_width: Int](idx: Int) {dists, mut min_distances, mut total}:
        var m = min(min_distances.data.unsafe_load[simd_width](idx), dists.data.unsafe_load[simd_width](idx))
        min_distances.data.unsafe_store[simd_width](idx, m)
        total += m.reduce_add().cast[DType.float64]()
    vectorize[Matrix.simd_width](dists.height, minimum)
    return total

@inline(.always)
def _sq_dist(X: Matrix, row: Int, C: Matrix, c_row: Int) -> Float32:
    var x_ptr = X.data.unsafe_offset(row * X.width)
    var c_ptr = C.data.unsafe_offset(c_row * C.width)
    var acc = SIMD[DType.float64, Matrix.simd_width](0)

    def sq[simd_width: Int](col: Int) {x_ptr, c_ptr, mut acc}:
        comptime if simd_width == Matrix.simd_width:
            var d = (
                x_ptr.unsafe_load[width=Matrix.simd_width](col).cast[DType.float64]()
                - c_ptr.unsafe_load[width=Matrix.simd_width](col).cast[DType.float64]()
            )
            acc += d * d
        else:
            var d = (
                x_ptr.unsafe_load[width=simd_width](col).cast[DType.float64]()
                - c_ptr.unsafe_load[width=simd_width](col).cast[DType.float64]()
            )
            acc[0] += (d * d).reduce_add()

    vectorize[Matrix.simd_width](X.width, sq)
    return acc.reduce_add().cast[DType.float32]()

def _sq_dists(X: Matrix, C: Matrix, c_row: Int, mut out: Matrix, out_col: Int):
    def p(row: Int) {X, C, c_row, mut out, out_col}:
        out.store[1](row, out_col, _sq_dist(X, row, C, c_row))
    parallelize(p, X.height)
