from mojmelo.linalg.Matrix import Matrix
from mojmelo.utils.utils import CV, MODEL_IDS
from mojmelo.internal.libsvm.svm_parameter import svm_parameter
from mojmelo.internal.libsvm.svm_problem import svm_problem
from mojmelo.internal.libsvm.svm_node import svm_node
from mojmelo.internal.libsvm.svm_model import svm_model
from mojmelo.internal.libsvm.svm import svm_check_parameter, svm_train, svm_predict, svm_decision_function, svm_free_and_destroy_model
from mojmelo.utils.algorithm import parallelize
from std import random
from std.memory import unsafe_memcpy, alloc, Layout
from std.sys import size_of

struct SVC(CV, Copyable):
    """Support Vector Classification."""
    var C: Float64
    """Regularization parameter. When C != 0, C-Support Vector Classification model will be used."""
    var nu: Float64
    """An upper bound on the fraction of margin errors and a lower bound of the fraction of support vectors.
    When nu != 0, Nu-Support Vector Classification model will be used.
    """
    var kernel: String
    """Specifies the kernel type to be used in the algorithm: {'linear', 'poly', 'rbf', 'sigmoid', 'precomputed'}."""
    var degree: Int
    """Degree of the polynomial kernel function ('poly')."""
    var gamma: Float64
    """Kernel coefficient for 'rbf', 'poly' and 'sigmoid':
    if gamma='scale' (default) or -1 is passed then it uses 1 / (n_features * X.var());
    if gamma='auto' or -0.1, it uses 1 / n_features;
    if custom float value, it must be non-negative.
    """
    var coef0: Float64
    """Independent term in kernel function. It is only significant in 'poly' and 'sigmoid'."""

    var cache_size: Float64
    """Specify the size of the kernel cache (in MB)."""
    var tol: Float64
    """Tolerance for stopping criterion."""
    var shrinking: Bool
    """Whether to use the shrinking heuristic."""
    var probability: Bool
    """Whether to enable probability estimates."""
    var _model: Optional[Pointer[svm_model, MutUntrackedOrigin]]
    var _n_features: Int
    var _x_list: List[List[svm_node]]
    var _x_ptr: List[Pointer[svm_node, MutUntrackedOrigin]]
    comptime MODEL_ID = 6

    def __init__(out self, gamma: String = 'scale', C: Float64 = 0.0, nu: Float64 = 0.0, kernel: String = 'rbf', degree: Int = 2,
                coef0: Float64 = 0.0, cache_size: Float64 = 200, tol: Float64 = 1e-3, shrinking: Bool = True, probability: Bool = False, random_state: Int = -1):
        self.C = C
        self.nu = nu
        self.kernel = kernel.lower()
        self.degree = degree
        if gamma.lower() == 'scale':
            self.gamma = -1.0
        else:
            self.gamma = -0.1
        self.coef0 = coef0
        self.cache_size = cache_size
        self.tol = tol
        self.shrinking = shrinking
        self.probability = probability
        if random_state >= 0:
            random.seed(random_state)
        else:
            random.seed()
        self._model = None
        self._n_features = 0
        self._x_list = List[List[svm_node]]()
        self._x_ptr = List[Pointer[svm_node, MutUntrackedOrigin]]()

    def __init__(out self, gamma: Float64, C: Float64 = 0.0, nu: Float64 = 0.0, kernel: String = 'rbf', degree: Int = 2,
                coef0: Float64 = 0.0, cache_size: Float64 = 200, tol: Float64 = 1e-3, shrinking: Bool = True, probability: Bool = False, random_state: Int = -1):
        self.C = C
        self.nu = nu
        self.kernel = kernel.lower()
        self.degree = degree
        self.gamma = gamma
        self.coef0 = coef0
        self.cache_size = cache_size
        self.tol = tol
        self.shrinking = shrinking
        self.probability = probability
        if random_state >= 0:
            random.seed(random_state)
        else:
            random.seed()
        self._model = None
        self._n_features = 0
        self._x_list = List[List[svm_node]]()
        self._x_ptr = List[Pointer[svm_node, MutUntrackedOrigin]]()

    def fit(mut self, X: Matrix, y: Matrix) raises:
        """Fit the SVM model according to the given training data."""
        self._n_features = X.width

        var svm_type = 5
        if self.C != 0.0:
            svm_type = svm_parameter.C_SVC
        elif self.nu != 0.0:
            svm_type = svm_parameter.NU_SVC

        if self.gamma == -1.0:
            self.gamma = (1.0 / (Float32(X.width) * X._var())).cast[DType.float64]()
        elif self.gamma == -0.1:
            self.gamma = 1.0 / Float64(X.width)

        var svm_kernel = 5
        if self.kernel == 'linear':
            svm_kernel = svm_parameter.LINEAR
        elif self.kernel == 'poly':
            svm_kernel = svm_parameter.POLY
        elif self.kernel == 'rbf':
            svm_kernel = svm_parameter.RBF
        elif self.kernel == 'sigmoid':
            svm_kernel = svm_parameter.SIGMOID
        elif self.kernel == 'precomputed':
            svm_kernel = svm_parameter.PRECOMPUTED

        var param = svm_parameter(
            svm_type = svm_type,
            kernel_type = svm_kernel,
            degree = self.degree,
            gamma = self.gamma,
            coef0 = self.coef0,
            cache_size = self.cache_size,
            eps = self.tol,
            C = self.C,
            nr_weight = 0,
            weight_label = None,
            weight = None,
            nu = self.nu,
            p = 0.0,
            shrinking = Int(self.shrinking),
            probability = Int(self.probability))

        var X_float64 = X.cast_ptr[DType.float64]()

        self._x_list = List[List[svm_node]](capacity=X.height)
        self._x_list.resize(X.height, List[svm_node]())
        self._x_ptr = List[Pointer[svm_node, MutUntrackedOrigin]](capacity=X.height)
        self._x_ptr.resize(X.height, Pointer[svm_node, MutUntrackedOrigin].unsafe_dangling())

        def p(i: Int) {X, X_float64, mut self}:
            for c in range(X.width):
                var val: Float64
                if X.order == 'c':
                    val = X_float64.unsafe_offset((i * X.width) + c)[]
                else:
                    val = X_float64.unsafe_offset((c * X.height) + i)[]
                if val != 0.0:
                    self._x_list[i].append(svm_node(c+1, val))
            self._x_list[i].append(svm_node(-1, 0))
            self._x_ptr[i] = Pointer[svm_node, MutUntrackedOrigin](unsafe_from_address=Int(self._x_list[i].unsafe_ptr()))
        parallelize(p, X.height)

        X_float64.unsafe_free()

        var prob = svm_problem()
        prob.l = X.height
        prob.y = y.cast_ptr[DType.float64]()
        prob.x = Pointer[Pointer[svm_node, MutUntrackedOrigin], MutUntrackedOrigin](unsafe_from_address=Int(self._x_ptr.unsafe_ptr()))

        var check = svm_check_parameter(prob, param)
        if check != "":
            prob.y.unsafe_free()
            raise Error('SVC.fit:', check)

        self._model = svm_train(prob, param)

        prob.y.unsafe_free()
    
    def predict(self, X: Matrix) raises -> Matrix:
        """Perform classification on samples in X.

        Returns:
            The predicted classes.
        """
        var X_float64 = X.cast_ptr[DType.float64]()
        var y_ptr = alloc(Layout[Float64](length=X.height)).unsafe_leak()

        def p(i: Int) {X, X_float64, mut y_ptr, self}:
            var x_list = List[svm_node]()
            for c in range(X.width):
                var val: Float64
                if X.order == 'c':
                    val = X_float64.unsafe_offset((i * X.width) + c)[]
                else:
                    val = X_float64.unsafe_offset((c * X.height) + i)[]
                if val != 0.0:
                    x_list.append(svm_node(c+1, val))
            x_list.append(svm_node(-1, 0))
            y_ptr.unsafe_offset(i)[] = svm_predict(self._model.value()[], Pointer[svm_node, MutUntrackedOrigin](unsafe_from_address=Int(x_list.unsafe_ptr())))
            _ = x_list
        parallelize(p, X.height)

        X_float64.unsafe_free()

        return Matrix(data=y_ptr, height=X.height, width=1)

    def decision_function(self, X: Matrix) -> List[List[Float64]]:
        """Evaluate the decision function for the samples in X.
        
        Returns:
            The decision values in a 2D List format.
        """
        var X_float64 = X.cast_ptr[DType.float64]()
        var dec_values = List[List[Float64]](capacity=X.height)
        dec_values.resize(X.height, List[Float64]())

        def p(i: Int) {X, X_float64, mut dec_values, self}:
            var x_list = List[svm_node]()
            for c in range(X.width):
                var val: Float64
                if X.order == 'c':
                    val = X_float64.unsafe_offset((i * X.width) + c)[]
                else:
                    val = X_float64.unsafe_offset((c * X.height) + i)[]
                if val != 0.0:
                    x_list.append(svm_node(c+1, val))
            x_list.append(svm_node(-1, 0))
            dec_values[i] = svm_decision_function(self._model.value()[], Pointer[svm_node, MutUntrackedOrigin](unsafe_from_address=Int(x_list.unsafe_ptr())))
            _ = x_list
        parallelize(p, X.height)

        X_float64.unsafe_free()

        return dec_values^

    def save(self, path: String) raises:
        """Save model data necessary for prediction to the specified path."""
        var _path = path if path.endswith('.mjml') else path + '.mjml'
        with open(_path, "w") as f:
            f.write_bytes(UInt8(Self.MODEL_ID).as_bytes())
            var _model = self._model.value()
            # svm_parameter
            f.write_bytes(UInt8(_model[].param.svm_type).as_bytes())
            f.write_bytes(UInt8(_model[].param.kernel_type).as_bytes())
            f.write_bytes(UInt64(_model[].param.degree).as_bytes())
            f.write_bytes(_model[].param.gamma.as_bytes())
            f.write_bytes(_model[].param.coef0.as_bytes())
            f.write_bytes(_model[].param.cache_size.as_bytes())
            f.write_bytes(_model[].param.eps.as_bytes())
            f.write_bytes(_model[].param.C.as_bytes())
            f.write_bytes(UInt64(_model[].param.nr_weight).as_bytes())
            if _model[].param.nr_weight:
                f.write_bytes(Span(unsafe_ptr=_model[].param.weight_label.value().unsafe_bitcast[UInt8](), length=size_of[DType.int]()*_model[].param.nr_weight))
                f.write_bytes(Span(unsafe_ptr=_model[].param.weight.value().unsafe_bitcast[UInt8](), length=8*_model[].param.nr_weight))
            f.write_bytes(_model[].param.nu.as_bytes())
            f.write_bytes(UInt8(_model[].param.shrinking).as_bytes())
            f.write_bytes(UInt8(_model[].param.probability).as_bytes())
            ###
            f.write_bytes(UInt64(_model[].nr_class).as_bytes())
            f.write_bytes(UInt64(_model[].l).as_bytes())
            f.write_bytes(UInt64(self._n_features).as_bytes())
            var X = self.support_vectors()
            f.write_bytes(Span(unsafe_ptr=X.data.unsafe_bitcast[UInt8](), length=4*_model[].l*self._n_features))
            _ = X
            for i in range(_model[].nr_class-1):
                f.write_bytes(Span(unsafe_ptr=_model[].sv_coef.value().unsafe_offset(i)[].value().unsafe_bitcast[UInt8](), length=8*_model[].l))
            f.write_bytes(Span(unsafe_ptr=_model[].rho.value().unsafe_bitcast[UInt8](), length=8*(_model[].nr_class*(_model[].nr_class-1))//2))
            if self.probability:
                f.write_bytes(Span(unsafe_ptr=_model[].probA.value().unsafe_bitcast[UInt8](), length=8*(_model[].nr_class*(_model[].nr_class-1))//2))
                f.write_bytes(Span(unsafe_ptr=_model[].probB.value().unsafe_bitcast[UInt8](), length=8*(_model[].nr_class*(_model[].nr_class-1))//2))
            f.write_bytes(Span(unsafe_ptr=_model[].sv_indices.value().unsafe_bitcast[UInt8](), length=size_of[DType.int]()*_model[].l))
            f.write_bytes(Span(unsafe_ptr=_model[].label.value().unsafe_bitcast[UInt8](), length=size_of[DType.int]()*_model[].nr_class))
            f.write_bytes(Span(unsafe_ptr=_model[].nSV.value().unsafe_bitcast[UInt8](), length=size_of[DType.int]()*_model[].nr_class))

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
            var _model = alloc(Layout[svm_model](length=1)).unsafe_leak()
            var svm_type = Int(f.read_bytes(1)[0])
            var kernel_type = Int(f.read_bytes(1)[0])
            var degree = Int(f.read_bytes(8).unsafe_ptr().unsafe_bitcast[UInt64]()[])
            var gamma = f.read_bytes(8).unsafe_ptr().unsafe_bitcast[Float64]()[]
            var coef0 = f.read_bytes(8).unsafe_ptr().unsafe_bitcast[Float64]()[]
            var cache_size = f.read_bytes(8).unsafe_ptr().unsafe_bitcast[Float64]()[]
            var eps = f.read_bytes(8).unsafe_ptr().unsafe_bitcast[Float64]()[]
            var C = f.read_bytes(8).unsafe_ptr().unsafe_bitcast[Float64]()[]
            var nr_weight = Int(f.read_bytes(8).unsafe_ptr().unsafe_bitcast[UInt64]()[])
            var weight_label = Optional[Pointer[Int, MutUntrackedOrigin]]()
            var weight = Optional[Pointer[Float64, MutUntrackedOrigin]]()
            if nr_weight:
                weight_label = alloc(Layout[Int](length=nr_weight)).unsafe_leak()
                unsafe_memcpy(dest=weight_label.value(), src=f.read_bytes(size_of[DType.int]()*nr_weight).unsafe_ptr().unsafe_bitcast[Int](), count=nr_weight)
                weight = alloc(Layout[Float64](length=nr_weight)).unsafe_leak()
                unsafe_memcpy(dest=weight.value(), src=f.read_bytes(8*nr_weight).unsafe_ptr().unsafe_bitcast[Float64](), count=nr_weight)
            var nu = f.read_bytes(8).unsafe_ptr().unsafe_bitcast[Float64]()[]
            var shrinking = Int(f.read_bytes(1)[0])
            var probability = Int(f.read_bytes(1)[0])
            var param = svm_parameter(
                svm_type = svm_type,
                kernel_type = kernel_type,
                degree = degree,
                gamma = gamma,
                coef0 = coef0,
                cache_size = cache_size,
                eps = eps,
                C = C,
                nr_weight = nr_weight,
                weight_label = weight_label,
                weight = weight,
                nu = nu,
                p = 0.0,
                shrinking = shrinking,
                probability = probability)
            _model[].param = param^
            var nr_class = Int(f.read_bytes(8).unsafe_ptr().unsafe_bitcast[UInt64]()[])
            var l = Int(f.read_bytes(8).unsafe_ptr().unsafe_bitcast[UInt64]()[])
            var _n_features = Int(f.read_bytes(8).unsafe_ptr().unsafe_bitcast[UInt64]()[])
            var X = f.read_bytes(4*l*_n_features)
            var X_mat = Matrix(l, _n_features, Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(X.unsafe_ptr())))
            _ = X
            var X_float64 = X_mat.cast_ptr[DType.float64]()
            model._x_list = List[List[svm_node]](capacity=X_mat.height)
            model._x_list.resize(X_mat.height, List[svm_node]())
            model._x_ptr = List[Pointer[svm_node, MutUntrackedOrigin]](capacity=X_mat.height)
            model._x_ptr.resize(X_mat.height, Pointer[svm_node, MutUntrackedOrigin].unsafe_dangling())

            def p(i: Int) {X_mat, X_float64, mut model}:
                for c in range(X_mat.width):
                    var val: Float64
                    if X_mat.order == 'c':
                        val = X_float64.unsafe_offset((i * X_mat.width) + c)[]
                    else:
                        val = X_float64.unsafe_offset((c * X_mat.height) + i)[]
                    if val != 0.0:
                        model._x_list[i].append(svm_node(c+1, val))
                model._x_list[i].append(svm_node(-1, 0))
                model._x_ptr[i] = Pointer[svm_node, MutUntrackedOrigin](unsafe_from_address=Int(model._x_list[i].unsafe_ptr()))
            parallelize(p, X_mat.height)
            X_float64.unsafe_free()

            var sv_coef = alloc(Layout[Optional[Pointer[Float64, MutUntrackedOrigin]]](length=nr_class-1)).unsafe_leak()
            for i in range(nr_class-1):
                sv_coef.unsafe_offset(i)[] = alloc(Layout[Float64](length=l)).unsafe_leak()
                unsafe_memcpy(dest=sv_coef.unsafe_offset(i)[].value(), src=f.read_bytes(8*l).unsafe_ptr().unsafe_bitcast[Float64](), count=l)
            var rho = alloc(Layout[Float64](length=(nr_class*(nr_class-1))//2)).unsafe_leak()
            unsafe_memcpy(dest=rho, src=f.read_bytes(8*(nr_class*(nr_class-1))//2).unsafe_ptr().unsafe_bitcast[Float64](), count=(nr_class*(nr_class-1))//2)
            var probA = Optional[Pointer[Float64, MutUntrackedOrigin]]()
            var probB = Optional[Pointer[Float64, MutUntrackedOrigin]]()
            if probability:
                probA = alloc(Layout[Float64](length=(nr_class*(nr_class-1))//2)).unsafe_leak()
                unsafe_memcpy(dest=probA.value(), src=f.read_bytes(8*(nr_class*(nr_class-1))//2).unsafe_ptr().unsafe_bitcast[Float64](), count=(nr_class*(nr_class-1))//2)
                probB = alloc(Layout[Float64](length=(nr_class*(nr_class-1))//2)).unsafe_leak()
                unsafe_memcpy(dest=probB.value(), src=f.read_bytes(8*(nr_class*(nr_class-1))//2).unsafe_ptr().unsafe_bitcast[Float64](), count=(nr_class*(nr_class-1))//2)
            var sv_indices = alloc(Layout[Int](length=l)).unsafe_leak()
            unsafe_memcpy(dest=sv_indices, src=f.read_bytes(size_of[DType.int]()*l).unsafe_ptr().unsafe_bitcast[Scalar[DType.int]](), count=l)
            var label = alloc(Layout[Int](length=nr_class)).unsafe_leak()
            unsafe_memcpy(dest=label, src=f.read_bytes(size_of[DType.int]()*nr_class).unsafe_ptr().unsafe_bitcast[Int](), count=nr_class)
            var nSV = alloc(Layout[Int](length=nr_class)).unsafe_leak()
            unsafe_memcpy(dest=nSV, src=f.read_bytes(size_of[DType.int]()*nr_class).unsafe_ptr().unsafe_bitcast[Int](), count=nr_class)
            _model[].nr_class = nr_class
            _model[].l = l
            _model[].SV = Pointer[Pointer[svm_node, MutUntrackedOrigin], MutUntrackedOrigin](unsafe_from_address=Int(model._x_ptr.unsafe_ptr()))
            _model[].sv_coef = sv_coef
            _model[].rho = rho
            _model[].probA = probA
            _model[].probB = probB
            _model[].sv_indices = sv_indices
            _model[].label = label
            _model[].nSV = nSV
            model._n_features = _n_features
            model._model = _model
        return model^

    def __deinit__(deinit self):
        if self._model:
            svm_free_and_destroy_model(self._model)

    def support_vectors(self) raises -> Matrix:
        """Get support vectors."""
        var model = self._model.value()
        var support_vectors_ = Matrix.zeros(model[].l, self._n_features)
        for row in range(support_vectors_.height):
            var pointer = 0
            while model[].SV.value().unsafe_offset(row)[].unsafe_offset(pointer)[].index != -1:
                support_vectors_[row, model[].SV.value().unsafe_offset(row)[].unsafe_offset(pointer)[].index-1] = model[].SV.value().unsafe_offset(row)[].unsafe_offset(pointer)[].value.cast[DType.float32]()
                pointer += 1
        return support_vectors_^

    def __init__(out self, params: Dict[String, String]) raises:
        """Construct from a hyperparameter dictionary."""
        if 'C' in params:
            self.C = atof(String(params['C']))
        else:
            self.C = 0.0
        if 'nu' in params:
            self.nu = atof(String(params['nu']))
        else:
            self.nu = 0.0
        if 'kernel' in params:
            self.kernel = params['kernel']
        else:
            self.kernel = 'rbf'
        if 'degree' in params:
            self.degree = atol(String(params['degree']))
        else:
            self.degree = 2
        if 'gamma' in params:
            if params['gamma'].lower() == 'scale':
                self.gamma = -1.0
            elif params['gamma'].lower() == 'auto':
                self.gamma = -0.1
            else:
                self.gamma = atof(String(params['gamma']))
        else:
            self.gamma = -1.0
        if 'coef0' in params:
            self.coef0 = atof(String(params['coef0']))
        else:
            self.coef0 = 0.0
        if 'cache_size' in params:
            self.cache_size = atof(String(params['cache_size']))
        else:
            self.cache_size = 200
        if 'tol' in params:
            self.tol = atof(String(params['tol']))
        else:
            self.tol = 1e-3
        if 'shrinking' in params:
            if params['shrinking'] == 'True':
                self.shrinking = True
            else:
                self.shrinking = False
        else:
            self.shrinking = True
        if 'probability' in params:
            if params['probability'] == 'True':
                self.probability = True
            else:
                self.probability = False
        else:
            self.probability = False
        if 'random_state' in params and atol(String(params['random_state'])) >= 0:
            random.seed(atol(String(params['random_state'])))
        else:
            random.seed()
        self._model = None
        self._n_features = 0
        self._x_list = List[List[svm_node]]()
        self._x_ptr = List[Pointer[svm_node, MutUntrackedOrigin]]()
