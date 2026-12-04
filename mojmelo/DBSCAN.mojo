from mojmelo.linalg.Matrix import Matrix
from mojmelo.linalg.utils import _check_finite
from mojmelo.utils.KDTree import KDTreeResultVector, KDTree
from mojmelo.utils.algorithm import parallelize

struct DBSCAN:
    """A density based clustering method that expands clusters from samples that have more neighbors within a radius."""
    var eps: Float32
    """The maximum distance between two samples for one to be considered as in the neighborhood of the other."""
    var min_samples: Int
    """The number of samples in a neighborhood for a point to be considered as a core point."""
    var metric: String
    """Metric to use for distance computation:
        Euclidean -> 'euc';
        Manhattan -> 'man'.
        """
    var labels: List[Int]

    def __init__(out self, eps: Float32 = 1.0, min_samples: Int = 5, metric: String = 'euc') raises:
        self.metric = metric.lower()
        self.eps = eps ** 2 if self.metric == 'euc' else eps
        self.min_samples = min_samples
        self.labels = List[Int]()

    def fit(mut self, X: Matrix) raises:
        """Perform clustering."""
        if self.metric != 'euc' and self.metric != 'man':
            raise Error("DBSCAN.fit: unknown metric '" + self.metric + "'; expected 'euc' or 'man'!")
        if self.eps - self.eps != 0 or not (self.eps > 0):
            raise Error("DBSCAN.fit: eps must be a positive, finite number!")
        if self.min_samples < 1:
            raise Error("DBSCAN.fit: min_samples must be >= 1!")
        if X.height == 0 or X.width == 0:
            raise Error("DBSCAN.fit: X must contain at least one sample and one feature!")
        _check_finite(X, 'DBSCAN.fit')

        var kdtree = KDTree(X, self.metric)

        var neighborhoods = List[List[Int]](capacity=X.height)
        neighborhoods.resize(X.height, List[Int]())
        # One slot per sample: each worker writes only to its own index.
        var errors = List[String](capacity=X.height)
        errors.resize(X.height, String(''))
        var failed = List[Bool](capacity=X.height)
        failed.resize(X.height, False)

        def p(i: Int) {kdtree, X, self, mut neighborhoods, mut failed, mut errors}:
            try:
                var kd_results = KDTreeResultVector()
                kdtree.r_nearest(Span(unsafe_ptr=X.data.unsafe_offset(i * X.width), length=X.width), self.eps, kd_results)
                for idp in range(len(kd_results)):
                    neighborhoods[i].append(kd_results[idp].idx)
            except e:
                failed[i] = True
                errors[i] = String(e)
        parallelize(p, X.height)

        # Propagate the first worker failure.
        for i in range(X.height):
            if failed[i]:
                raise Error("DBSCAN.fit: neighborhood query failed for sample " + String(i) + ": " + errors[i])

        # Only touch self.labels once all queries have succeeded.
        self.labels = List[Int](capacity=X.height)
        self.labels.resize(X.height, -2)

        var current_cluster = 0
        for idx in range(X.height):
            if self.labels[idx] != -2:
                continue
            if len(neighborhoods[idx]) < self.min_samples:
                self.labels[idx] = -1
                continue

            var stack = List[Int]()
            stack.append(idx)
            self.labels[idx] = current_cluster

            while len(stack) > 0:
                var nb = stack.pop()

                if self.labels[nb] == -1:
                    self.labels[nb] = current_cluster

                if self.labels[nb] != current_cluster:
                    continue

                if len(neighborhoods[nb]) >= self.min_samples:
                    for qnb in neighborhoods[nb]:
                        if self.labels[qnb] == -2:
                            self.labels[qnb] = current_cluster
                            stack.append(qnb)

            current_cluster += 1

    def fit_predict(mut self, X: Matrix) raises -> List[Int]:
        """Perform clustering and predict cluster indices.

        Returns:
            List of cluster indices.
        """
        self.fit(X)
        return self.labels.copy()
