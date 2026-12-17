from std.memory import alloc, Layout, unsafe_memcpy, unsafe_memset_zero
from std.math import sqrt
from std.sys import CompilationTarget, simd_width_of
from std.algorithm import vectorize
from ..mojmelo_matmul import matmul as GEMM
from mojmelo.utils.algorithm import parallelize
from mojmelo.linalg.utils import _max_abs, dot_unrolled

comptime RealScalar = Float64

comptime REAL_EPSILON = 2.220446049250313e-16  # Float64 unit roundoff
comptime REAL_MIN = 2.2250738585072014e-308  # smallest positive normal Float64
comptime SQRT_REAL_MAX = sqrt(1.7976931348623157e308)

comptime SIMD_WIDTH: Int = 4 * simd_width_of[RealScalar.DTYPE]() if CompilationTarget.is_apple_silicon() else 2 * simd_width_of[RealScalar.DTYPE]()
# ------------------------------------------------------------------------------
# Vec — a strided view/owner over a contiguous RealScalar buffer.
#
# Stands in for Eigen's ArrayXr / VectorXr / Block / VectorBlock / Map: a Vec
# produced by `.segment()`, `.head()`, `.tail()`, or a Mat's `.col()` /
# `.row()` / `.diagonal()` shares storage with its parent (via pointer +
# stride), so writes through the view land in the original buffer.
# ------------------------------------------------------------------------------
struct Vec(Sized):
    var data: Pointer[RealScalar, MutUntrackedOrigin]
    var n: Int
    var stride: Int
    var owns: Bool

    @inline(.always)
    def __init__(out self, n: Int):
        self.data = alloc(Layout[RealScalar](length=max(n, 1))).unsafe_leak()
        self.n = n
        self.stride = 1
        self.owns = True
        self.setZero()

    @inline(.always)
    def __init__(out self, data: Pointer[RealScalar, MutUntrackedOrigin], n: Int, stride: Int):
        self.data = data
        self.n = n
        self.stride = stride
        self.owns = False

    @inline(.always)
    def __deinit__(deinit self):
        if self.owns:
            self.data.unsafe_free()

    @inline(.always)
    def __len__(self) -> Int:
        return self.n

    @inline(.always)
    def __getitem__(self, i: Int) -> RealScalar:
        return self.data.unsafe_offset(i * self.stride)[]

    @inline(.always)
    def __setitem__(mut self, i: Int, v: RealScalar):
        self.data.unsafe_offset(i * self.stride)[] = v

    @inline(.always)
    def segment(self, start: Int, length: Int) -> Vec:
        return Vec(self.data.unsafe_offset(start * self.stride), length, self.stride)

    @inline(.always)
    def head(self, length: Int) -> Vec:
        return self.segment(0, length)

    @inline(.always)
    def tail(self, length: Int) -> Vec:
        return self.segment(self.n - length, length)

    @inline(.always)
    def copyFrom(self, other: Vec):
        if self.stride == 1 and other.stride == 1:
            unsafe_memcpy(dest=self.data, src=other.data, count=self.n)
        else:
            for i in range(self.n):
                self.data.unsafe_offset(i * self.stride)[] = other.data.unsafe_offset(i * other.stride)[]

    def setZero(self):
        if self.stride == 1:
            unsafe_memset_zero(self.data, self.n)
        else:
            for i in range(self.n):
                self.data.unsafe_offset(i * self.stride)[] = RealScalar(0)

    @inline(.always)
    def cwiseAbsMax(self) -> RealScalar:
        if self.stride == 1:
            return _max_abs[RealScalar.DTYPE, SIMD_WIDTH](self.data, self.n)
        var m = 0.0
        for i in range(self.n):
            var a = abs(self[i])
            if a > m:
                m = a
        return m

    @inline(.always)
    def norm(self) -> RealScalar:
        var scale = self.cwiseAbsMax()

        if scale == 0:
            return 0

        var sum = 0.0
        if self.stride == 1:
            def sumSquares[simd_width: Int](idx: Int) {self, scale, mut sum}:
                var x = self.data.unsafe_load[simd_width](idx) / scale
                sum += (x * x).reduce_add()
            vectorize[SIMD_WIDTH](self.n, sumSquares)
        else:
            for i in range(self.n):
                var x = self[i] / scale
                sum += x * x

        return scale * sqrt(sum)

    @inline(.always)
    def reverseInPlace(mut self):
        var i = 0
        var j = self.n - 1
        while i < j:
            swap(self[i], self[j])
            i += 1
            j -= 1

    @inline(.always)
    def stableNormalize(mut self):
        var nrm = self.norm()
        if nrm > 0:
            if self.stride == 1:
                def divide[simd_width: Int](idx: Int) {imm}:
                    self.data.unsafe_store[simd_width](idx, self.data.unsafe_load[simd_width](idx) / nrm)
                vectorize[SIMD_WIDTH](self.n, divide)
            else:
                for i in range(self.n):
                    self[i] = self[i] / nrm

    @staticmethod
    @inline(.always)
    def Unit(n: Int, k: Int) -> Vec:
        var v = Vec(n)
        v[k] = RealScalar(1)
        return v^

# ------------------------------------------------------------------------------
# IVec — the integer counterpart of Vec, standing in for Eigen's ArrayXi.
# ------------------------------------------------------------------------------
struct IVec(Sized):
    var data: Pointer[Int, MutUntrackedOrigin]
    var n: Int
    var owns: Bool

    @inline(.always)
    def __init__(out self, n: Int):
        self.data = alloc(Layout[Int](length=max(n, 1))).unsafe_leak()
        self.n = n
        self.owns = True
        unsafe_memset_zero(self.data, self.n)

    @inline(.always)
    def __init__(out self, data: Pointer[Int, MutUntrackedOrigin], n: Int):
        self.data = data
        self.n = n
        self.owns = False

    @inline(.always)
    def __deinit__(deinit self):
        if self.owns:
            self.data.unsafe_free()

    @inline(.always)
    def __len__(self) -> Int:
        return self.n

    @inline(.always)
    def __getitem__(self, i: Int) -> Int:
        return self.data.unsafe_offset(i)[]

    @inline(.always)
    def __setitem__(mut self, i: Int, v: Int):
        self.data.unsafe_offset(i)[] = v

    @inline(.always)
    def segment(self, start: Int, length: Int) -> IVec:
        return IVec(self.data.unsafe_offset(start), length)

# ------------------------------------------------------------------------------
# Mat — a column-major, strided view/owner over a RealScalar buffer.
# Stands in for Eigen's MatrixXr / Block. `.col()`, `.row()`, `.block()`, and
# `.diagonal()` all return comptimeing views, matching Eigen's Block semantics.
# ------------------------------------------------------------------------------
struct Mat(Copyable):
    var data: Pointer[RealScalar, MutUntrackedOrigin]
    var nrows: Int
    var ncols: Int
    var row_stride: Int
    var col_stride: Int
    var size: Int
    var owns: Bool

    @inline(.always)
    def __init__(out self, rows: Int, cols: Int):
        self.size = max(rows * cols, 1)
        self.data = alloc(Layout[RealScalar](length=self.size)).unsafe_leak()
        self.nrows = rows
        self.ncols = cols
        self.row_stride = 1
        self.col_stride = rows
        self.owns = True
        self.setZero()

    @inline(.always)
    def __init__(
        out self,
        data: Pointer[RealScalar, MutUntrackedOrigin],
        rows: Int,
        cols: Int,
        row_stride: Int,
        col_stride: Int,
    ):
        self.data = data
        self.nrows = rows
        self.ncols = cols
        self.row_stride = row_stride
        self.col_stride = col_stride
        self.size = self.nrows * self.ncols
        self.owns = False

    @inline(.always)
    def __init__(out self, *, copy: Self):
        self.nrows = copy.nrows
        self.ncols = copy.ncols
        self.size = max(copy.nrows * copy.ncols, 1)
        self.row_stride = 1
        self.col_stride = copy.nrows
        self.owns = True
        self.data = alloc(Layout[RealScalar](length=self.size)).unsafe_leak()
        for j in range(self.ncols):
            unsafe_memcpy(
                dest=self.data.unsafe_offset(j * self.col_stride),
                src=copy.data.unsafe_offset(j * copy.col_stride),
                count=self.nrows,
            )

    @inline(.always)
    def __deinit__(deinit self):
        if self.owns:
            self.data.unsafe_free()

    @inline(.always)
    def rows(self) -> Int:
        return self.nrows

    @inline(.always)
    def cols(self) -> Int:
        return self.ncols

    @inline(.always)
    def __getitem__(self, i: Int, j: Int) -> RealScalar:
        return self.data.unsafe_offset(i * self.row_stride + j * self.col_stride)[]

    @inline(.always)
    def __setitem__(mut self, i: Int, j: Int, v: RealScalar):
        self.data.unsafe_offset(i * self.row_stride + j * self.col_stride)[] = v

    @inline(.always)
    def block(self, i: Int, j: Int, rows: Int, cols: Int) -> Mat:
        var offset = i * self.row_stride + j * self.col_stride
        return Mat(self.data.unsafe_offset(offset), rows, cols, self.row_stride, self.col_stride)

    @inline(.always)
    def col(self, j: Int) -> Vec:
        var offset = j * self.col_stride
        return Vec(self.data.unsafe_offset(offset), self.nrows, self.row_stride)

    @inline(.always)
    def row(self, i: Int) -> Vec:
        var offset = i * self.row_stride
        return Vec(self.data.unsafe_offset(offset), self.ncols, self.col_stride)

    @inline(.always)
    def diagonal(self, k: Int = 0) -> Vec:
        # k == 0: main diagonal. k == -1: the first sub-diagonal.
        var offset: Int
        var length: Int
        if k >= 0:
            length = min(self.nrows, self.ncols - k)
            offset = k * self.col_stride
        else:
            length = min(self.nrows + k, self.ncols)
            offset = (-k) * self.row_stride
        var step = self.row_stride + self.col_stride
        return Vec(self.data.unsafe_offset(offset), length, step)

    @inline(.always)
    def copyFrom(self, other: Mat):
        for j in range(self.ncols):
            unsafe_memcpy(
                dest=self.data.unsafe_offset(j * self.col_stride),
                src=other.data.unsafe_offset(j * other.col_stride),
                count=self.nrows,
            )

    @inline(.always)
    def setZero(self):
        for j in range(self.ncols):
            unsafe_memset_zero(self.data.unsafe_offset(j * self.col_stride), self.nrows)

    @inline(.always)
    def cwiseAbsMax(self) -> RealScalar:
        var m = 0.0
        for j in range(self.ncols):
            var col_data = self.data.unsafe_offset(j * self.col_stride)
            def findMax[simd_width: Int](idx: Int) {col_data, mut m}:
                var max_in_vec = abs(col_data.unsafe_load[simd_width](idx)).reduce_max()
                if max_in_vec > m:
                    m = max_in_vec
            vectorize[SIMD_WIDTH](self.nrows, findMax)
        return m

    @inline(.always)
    def swap_cols(mut self, a: Int, b: Int):
        var a_col = Vec(self.nrows)
        a_col.copyFrom(self.col(a))
        self.col(a).copyFrom(self.col(b))
        self.col(b).copyFrom(a_col)

    @staticmethod
    def zeros(rows: Int, cols: Int) -> Mat:
        return Mat(rows, cols)

# ------------------------------------------------------------------------------
# A handful of small free-function Vec/Mat helpers shared across files.
# ------------------------------------------------------------------------------
comptime PAR_ELEMS = 1 << 16   # don't spawn threads for less work than this

@inline(.always)
def swap_vecs(mut a: Vec, mut b: Vec):
    var tmp = Vec(len(a))
    tmp.copyFrom(a)
    a.copyFrom(b)
    b.copyFrom(tmp)

@inline(.always)
def vec_dot(a: Vec, b: Vec) -> RealScalar:
    var n = len(a)
    if a.stride == 1 and b.stride == 1:
        return dot_unrolled[RealScalar.DTYPE, SIMD_WIDTH](a.data, b.data, n)
    var sum = 0.0
    for i in range(n):
        sum += a[i] * b[i]
    return sum

@inline(.always)
def sub_inplace(dst: Mat, src: Mat):
    """Dst -= Src for same-shape column-major views (row_stride == 1)."""
    def one_col(j: Int) {imm}:
        var d = dst.data.unsafe_offset(j * dst.col_stride)
        var s = src.data.unsafe_offset(j * src.col_stride)
        def f[w: Int](idx: Int) {imm}:
            d.unsafe_store[w](idx, d.unsafe_load[width=w](idx) - s.unsafe_load[width=w](idx))
        vectorize[SIMD_WIDTH](dst.rows(), f)

    if dst.rows() * dst.cols() < PAR_ELEMS:
        for j in range(dst.cols()):
            one_col(j)
    else:
        parallelize(one_col, dst.cols())

@inline(.always)
def reverse_cols(mut m: Mat, count: Int):
    var i = 0
    var j = count - 1
    while i < j:
        m.swap_cols(i, j)
        i += 1
        j -= 1

@inline(.always)
def mat_transpose(a: Mat) -> Mat:
    var mat = Mat(a.cols(), a.rows())
    var col_stride = a.col_stride
    if mat.size < 98304:
        for i in range(a.rows()):
            var tmpPtr = a.data.unsafe_offset(i * a.row_stride)
    
            def convert[simd_width: Int](idx: Int) {mat, i, col_stride, mut tmpPtr}:
                mat.data.unsafe_store[simd_width](idx + i * mat.rows(), tmpPtr.unsafe_strided_load[width=simd_width](col_stride))
                tmpPtr = tmpPtr.unsafe_offset(simd_width * col_stride)
            vectorize[SIMD_WIDTH](a.cols(), convert)
    else:
        def p(i: Int) {imm}:
            var tmpPtr = a.data.unsafe_offset(i * a.row_stride)
    
            def pconvert[simd_width: Int](idx: Int) {mat, i, col_stride, mut tmpPtr}:
                mat.data.unsafe_store[simd_width](idx + i * mat.rows(), tmpPtr.unsafe_strided_load[width=simd_width](col_stride))
                tmpPtr = tmpPtr.unsafe_offset(simd_width * col_stride)
            vectorize[SIMD_WIDTH](a.cols(), pconvert)
        parallelize(p, a.rows())
    return mat^

@inline(.always)
def mat_identity(rows: Int, cols: Int) -> Mat:
    var m = Mat(rows, cols)
    var n = min(rows, cols)

    var tmpPtr = m.data
    def convert[simd_width: Int](idx: Int) {mut tmpPtr, rows}:
        tmpPtr.unsafe_strided_store[width=simd_width](1.0, (rows + 1))
        tmpPtr = tmpPtr.unsafe_offset(simd_width * (rows + 1))
    vectorize[SIMD_WIDTH](n, convert)

    return m^

@inline(.always)
def embed_topleft(dst: Mat, src: Mat, n: Int):
    for i in range(n):
        var col_dst = dst.col(i)
        var col_src = src.col(i)
        unsafe_memcpy(dest=col_dst.data, src=col_src.data, count=n)

@inline(.always)
def matmul(a: Mat, b: Mat) -> Mat:
    var result = Mat(a.rows(), b.cols())

    var A_T_rm = GEMM.Matrix[RealScalar.DTYPE](a.data, GEMM.MatLayout((a.cols(), a.rows()), (a.col_stride, a.row_stride)))
    var B_T_rm = GEMM.Matrix[RealScalar.DTYPE](b.data, GEMM.MatLayout((b.cols(), b.rows()), (b.col_stride, b.row_stride)))
    var C_T_rm = GEMM.Matrix[RealScalar.DTYPE](result.data, (b.cols(), a.rows()))

    GEMM.matmul(b.cols(), a.rows(), a.cols(), C_T_rm, B_T_rm, A_T_rm)

    return result^

@inline(.always)
def matmul_acc(dst: Mat, a: Mat, b: Mat):
    """Dst += a * b."""
    var A_T_rm = GEMM.Matrix[RealScalar.DTYPE](a.data, GEMM.MatLayout((a.cols(), a.rows()), (a.col_stride, a.row_stride)))
    var B_T_rm = GEMM.Matrix[RealScalar.DTYPE](b.data, GEMM.MatLayout((b.cols(), b.rows()), (b.col_stride, b.row_stride)))
    var C_T_rm = GEMM.Matrix[RealScalar.DTYPE](dst.data, GEMM.MatLayout((b.cols(), a.rows()), (dst.col_stride, dst.row_stride)))
    GEMM.matmul(b.cols(), a.rows(), a.cols(), C_T_rm, B_T_rm, A_T_rm)
