from mojmelo.linalg.Matrix import Matrix
from mojmelo.linalg.SVD.bdcsvd import BDCSVD, INFO_SUCCESS, INFO_NO_CONVERGENCE
from mojmelo.linalg.SVD.linalg_core import Mat
from mojmelo.utils.utils import MODEL_IDS
from std.algorithm import vectorize
from mojmelo.utils.algorithm import parallelize

struct PCA(Copyable):
    """Principal component analysis (PCA).
    Linear dimensionality reduction using Singular Value Decomposition of the data to project it to a lower dimensional space.
    """
    var n_components: Int
    """Number of components to keep."""
    var components: Matrix
    var components_T: Matrix
    var explained_variance: Matrix
    """The amount of variance explained by each of the selected components."""
    var explained_variance_ratio: Matrix
    """Percentage of variance explained by each of the selected components."""
    var mean: Matrix
    var whiten: Bool
    """To transform data to have zero mean, unit variance, and no correlation between features."""
    var whiten_: Matrix
    comptime MODEL_ID = 12

    def __init__(out self, n_components: Int, whiten: Bool = False):
        self.n_components = n_components
        self.components = Matrix(0, 0)
        self.components_T = Matrix(0, 0)
        self.explained_variance = Matrix(0, 0)
        self.explained_variance_ratio = Matrix(0, 0)
        self.mean = Matrix(0, 0)
        self.whiten = whiten
        self.whiten_ = Matrix(0, 0)

    def fit(mut self, X: Matrix) raises:
        """Fit the model."""
        if X.height < 2:
            raise Error("PCA.fit: need at least 2 samples!")
        var k = min(X.height, X.width)
        if self.n_components < 1 or self.n_components > k:
            raise Error("PCA.fit: n_components must be between 1 and ", k)

        var X_F = X.asorder('f').cast_ptr[DType.float64]()
        # Mean centering
        self.mean = Matrix.zeros(1, X.width)
        var n_rows, n_cols = X.height, X.width

        def p(col: Int) {imm}:
            var offset = col * n_rows
            var acc = SIMD[DType.float64, X.simd_width](0)

            def mean[simd_width: Int](row: Int) {mut acc, X_F, offset, n_rows}:
                comptime if simd_width == X.simd_width:
                    acc += X_F.unsafe_load[X.simd_width](offset + row) / Float64(n_rows)
                else:
                    acc[0] += (X_F.unsafe_load[simd_width](offset + row) / Float64(n_rows)).reduce_add()
            vectorize[X.simd_width](n_rows, mean)

            var m = acc.reduce_add()

            def center[simd_width: Int](row: Int) {imm}:
                var idx = offset + row
                X_F.unsafe_store[simd_width](
                    idx,
                    X_F.unsafe_load[simd_width](idx) - m
                )
            vectorize[X.simd_width](n_rows, center)

            self.mean.data.unsafe_offset(col)[] = m.cast[DType.float32]()

        parallelize(p, n_cols)

        var X_f64 = Mat(X_F, n_rows, n_cols, 1, n_rows)
        X_f64.owns = True
        var svd = BDCSVD()
        var svd_info = svd.compute(X_f64, computeU=False, computeV=True, thinV=True)
        if svd_info != INFO_SUCCESS:
            raise Error("PCA.fit: SVD failed or did not converge!")
        var S = Matrix.__init__[consume=False](svd.singularValues().data, 1, k)
        self.components = Matrix.__init__[consume=False](svd.matrixV().data, self.n_components, n_cols)
        _ = svd

        self.components_T = self.components.T()
        var explained_variance = (S ** 2) / Float32(X.height - 1)
        self.explained_variance = explained_variance.load_columns(self.n_components)
        self.explained_variance_ratio = self.explained_variance / explained_variance.sum()
        if self.whiten:
            self.whiten_ = (self.explained_variance + 1e-8).sqrt() # Avoid division by zero

    def transform(self, X: Matrix) raises -> Matrix:
        """Apply dimensionality reduction to X.
        X is projected on the first principal components previously extracted from a training set.

        Returns:
            Projection of X in the first principal components.
        """
        # project data
        if self.whiten:
            return ((X - self.mean) * self.components_T) / self.whiten_
        return (X - self.mean) * self.components_T

    def inverse_transform(self, X_transformed: Matrix) raises -> Matrix:
        """Transform data back to its original space.
        
        Returns:
            Original data.
        """
        if self.whiten:
            return (X_transformed.ele_mul(self.whiten_) * self.components) + self.mean
        return (X_transformed * self.components) + self.mean

    def save(self, path: String) raises:
        """Save model data necessary for transformation to the specified path."""
        var _path = path if path.endswith('.mjml') else path + '.mjml'
        with open(_path, "w") as f:
            f.write_bytes(UInt8(Self.MODEL_ID).as_bytes())
            f.write_bytes(UInt64(self.n_components).as_bytes())
            f.write_bytes(UInt64(self.components.width).as_bytes())
            f.write_bytes(Span(unsafe_ptr=self.components.data.unsafe_bitcast[UInt8](), length=4*self.components.size))
            f.write_bytes(Span(unsafe_ptr=self.mean.data.unsafe_bitcast[UInt8](), length=4*self.mean.size))
            f.write_bytes(UInt8(self.whiten).as_bytes())
            if self.whiten:
                f.write_bytes(Span(unsafe_ptr=self.whiten_.data.unsafe_bitcast[UInt8](), length=4*self.whiten_.size))

    @staticmethod
    def load(path: String) raises -> Self:
        """Load a saved model from the specified path for transformation."""
        var _path = path if path.endswith('.mjml') else path + '.mjml'
        var model = Self(0)
        with open(_path, "r") as f:
            var id = f.read_bytes(1)[0]
            if id < 1 or id > UInt8(MODEL_IDS.length-1):
                raise Error('PCA.load: Input file with invalid metadata!')
            elif id != Self.MODEL_ID:
                raise Error('PCA.load: Based on the metadata, ', _path, ' belongs to ', materialize[MODEL_IDS]()[id], ' algorithm!')
            var n_components = Int(f.read_bytes(8).unsafe_ptr().unsafe_bitcast[UInt64]()[])
            var components_width = Int(f.read_bytes(8).unsafe_ptr().unsafe_bitcast[UInt64]()[])
            var components = f.read_bytes(4*n_components*components_width)
            model.components = Matrix(n_components, components_width, Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(components.unsafe_ptr())))
            _ = components
            model.components_T = model.components.T()
            var _mean = f.read_bytes(4*components_width)
            model.mean = Matrix(1, components_width, Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(_mean.unsafe_ptr())))
            _ = _mean
            model.whiten = Bool(f.read_bytes(1)[0])
            if model.whiten:
                var whiten_ = f.read_bytes(4*n_components)
                model.whiten_ = Matrix(1, n_components, Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(whiten_.unsafe_ptr())))
                _ = whiten_
        return model^
