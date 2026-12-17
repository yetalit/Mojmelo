# Re-implementation of kdtree2, a kd-tree implementation in C++ (and Fortran) by Matthew B. Kennel (https://github.com/jmhodges/kdtree2/) with some modifications.

from mojmelo.linalg.Matrix import Matrix
from std import math
from std.collections import BinaryHeap
from mojmelo.utils.utils import fill_indices_list

@inline(.always)
def Abs(val: Float32) -> Float32:
    return abs(val)

@inline(.always)
def Squared(val: Float32) -> Float32:
    return val*val

@fieldwise_init
struct interval(TrivialRegisterPassable):
    var lower: Float32
    var upper: Float32

@fieldwise_init
struct KDTreeResult(TrivialRegisterPassable, Comparable):
    var dis: Float32  # its square Euclidean distance
    var idx: Int    # which neighbor was found

    @inline(.always)
    def __gt__(self, rhs: Self) -> Bool:
        return self.dis > rhs.dis

    @inline(.always)
    def __ge__(self, rhs: Self) -> Bool:
        return self.dis >= rhs.dis

    @inline(.always)
    def __lt__(self, rhs: Self) -> Bool:
        return self.dis < rhs.dis

    @inline(.always)
    def __le__(self, rhs: Self) -> Bool:
        return self.dis <= rhs.dis

    @inline(.always)
    def __eq__(self, rhs: Self) -> Bool:
        return self.dis == rhs.dis

    @inline(.always)
    def __ne__(self, rhs: Self) -> Bool:
        return self.dis != rhs.dis

struct KDTreeResultVector(Copyable, Sized):
    # Bounded max-heap of the current best (largest-distance-first) neighbors.
    var _self: BinaryHeap[KDTreeResult]

    def __init__(out self):
        self._self = BinaryHeap[KDTreeResult]()

    @inline(.always)
    def __getitem__(self, index: Int) -> KDTreeResult:
        return self._self._data[index]

    @inline(.always)
    def __len__(self) -> Int:
        return len(self._self)

    def append_element_and_heapify(mut self, e: KDTreeResult):
        self._self.push(e)

    def max_value(self) -> Float32:
        return self._self.peek().dis

    def replace_maxpri_elt_return_new_maxpri(mut self, e: KDTreeResult) -> Float32:
        # Remove the current worst (largest-distance) neighbor and insert
        # the new candidate, then report the new worst distance.
        # Overwrite the root and sift it down once.
        var n = len(self._self._data)
        var i = 0
        while True:
            var child = 2 * i + 1
            if child >= n:
                break
            if child + 1 < n and self._self._data[child + 1].dis > self._self._data[child].dis:
                child += 1
            if not (self._self._data[child].dis > e.dis):
                break
            self._self._data[i] = self._self._data[child]
            i = child
        self._self._data[i] = e
        return self.max_value()

struct SearchRecord:
    var qv: Pointer[Float32, MutUntrackedOrigin]
    var nn: Int # 0 means fixed-radius search
    var ballsize: Float32
    var centeridx: Int
    var correltime: Int
    var count_only: Bool
    var count: Int

    def __init__(out self, qv_in: Span[Float32, MutUntrackedOrigin]):
        self.qv = qv_in.unsafe_ptr()
        self.nn = 0
        self.ballsize = math.inf[DType.float32]()
        self.centeridx = -1
        self.correltime = 0
        self.count_only = False
        self.count = 0

@inline(.always)
def dis_from_bnd(x: Float32, amin: Float32, amax: Float32) -> Float32:
    if x > amax:
        return x-amax
    if x < amin:
        return amin-x
    return 0.0

# The three Euclidean kernels below add their terms in the same order, so rounding
# can never make a box bound inconsistent with the distance to a point inside it.

@inline(.always)
def euc_point_dis(p: Pointer[Float32, MutUntrackedOrigin], q: Pointer[Float32, MutUntrackedOrigin], dim: Int, bound: Float32) -> Float32:
    # Squared distance. Returns early (with a partial sum) once it exceeds 'bound'.
    var dis: Float32 = 0.0
    var k = 0
    while k + Matrix.simd_width <= dim:
        var d = p.unsafe_load[width=Matrix.simd_width](k) - q.unsafe_load[width=Matrix.simd_width](k)
        dis += (d * d).reduce_add()
        if dis > bound:
            return dis
        k += Matrix.simd_width
    while k < dim:
        dis += Squared(p.unsafe_offset(k)[] - q.unsafe_offset(k)[])
        if dis > bound:
            break
        k += 1
    return dis

@inline(.always)
def euc_box_min_dis(lower: Pointer[Float32, _], upper: Pointer[Float32, _], q: Pointer[Float32, MutUntrackedOrigin], dim: Int, bound: Float32) -> Float32:
    # Squared distance to the closest point of the box.
    var dis: Float32 = 0.0
    var k = 0
    while k + Matrix.simd_width <= dim:
        var x = q.unsafe_load[width=Matrix.simd_width](k)
        var zero = SIMD[DType.float32, Matrix.simd_width](0.0)
        var d = max(lower.unsafe_load[width=Matrix.simd_width](k) - x, zero) + max(x - upper.unsafe_load[width=Matrix.simd_width](k), zero)
        dis += (d * d).reduce_add()
        if dis > bound:
            return dis
        k += Matrix.simd_width
    while k < dim:
        dis += Squared(dis_from_bnd(q.unsafe_offset(k)[], lower.unsafe_offset(k)[], upper.unsafe_offset(k)[]))
        if dis > bound:
            break
        k += 1
    return dis

@inline(.always)
def euc_box_max_dis(lower: Pointer[Float32, _], upper: Pointer[Float32, _], q: Pointer[Float32, MutUntrackedOrigin], dim: Int, bound: Float32) -> Float32:
    # Squared distance to the farthest corner of the box.
    var dis: Float32 = 0.0
    var k = 0
    while k + Matrix.simd_width <= dim:
        var x = q.unsafe_load[width=Matrix.simd_width](k)
        var d = max(x - lower.unsafe_load[width=Matrix.simd_width](k), upper.unsafe_load[width=Matrix.simd_width](k) - x)
        dis += (d * d).reduce_add()
        if dis > bound:
            return dis
        k += Matrix.simd_width
    while k < dim:
        var x = q.unsafe_offset(k)[]
        dis += Squared(max(x - lower.unsafe_offset(k)[], upper.unsafe_offset(k)[] - x))
        if dis > bound:
            break
        k += 1
    return dis

struct KDTreeNode(TrivialRegisterPassable):
    var cut_dim: Int # dimension to cut
    var cut_val: Float32
    var cut_val_left: Float32
    var cut_val_right: Float32
    var l: Int # extents in index array for searching
    var u: Int
    var left: Int # indices into KDTree.nodes, -1 for a terminal node
    var right: Int

    def __init__(out self, l: Int, u: Int):
        self.cut_dim = 0
        self.cut_val = self.cut_val_left = self.cut_val_right = 0.0
        self.l = l
        self.u = u
        self.left = self.right = -1

struct KDTree[sort_results: Bool = False, rearrange: Bool = True, EUC: Bool = False](Copyable):
    var _data: Matrix
    var N: Int   # number of data points
    var dim: Int
    var nodes: List[KDTreeNode] # nodes[0] is the root
    # bounding box of node n: entries [n*dim, (n+1)*dim)
    var lower: List[Float32]
    var upper: List[Float32]
    var ind: List[Int]
    # the index for the tree leaves.  Data in a leaf with bounds [l,u] are
    # in  'the_data[ind[l],*] to the_data[ind[u],*]
    var pos: List[Int] # inverse of 'ind', only filled when rearrange is True
    var metric: def(Float32) thin -> Float32 # only used when EUC is False
    comptime bucketsize = 64

    def __init__(out self, X: Matrix, metric: String = 'euc', *, build: Bool = True) raises:
        self._data = X
        self.N = self._data.height
        self.dim = self._data.width
        self.nodes = List[KDTreeNode]()
        self.lower = List[Float32]()
        self.upper = List[Float32]()
        self.ind = List[Int]()
        self.pos = List[Int]()
        if metric.lower() == 'man':
            self.metric = Abs
        else:
            self.metric = Squared

        if build:
            self.build_tree()

            comptime if Self.rearrange:
                var rearranged_data = Matrix(self.N, self.dim)
                self.pos = List[Int](length=self.N, fill=0)

                # permute the data for it.
                for i in range(self.N):
                    rearranged_data[i, unsafe=True] = self._data[self.ind[i], unsafe=True]
                    self.pos[self.ind[i]] = i
                self._data = rearranged_data^
            else:
                # the distance kernels need each point to be contiguous.
                if self._data.order != 'c':
                    var row_major = Matrix(self.N, self.dim)
                    for i in range(self.N):
                        for k in range(self.dim):
                            row_major.data.unsafe_offset(i * self.dim + k)[] = self._data.load[1](i, k)
                    self._data = row_major^

    def __init__(out self, *, deinit move: Self):
        self._data = move._data^
        self.N = move.N
        self.dim = move.dim
        self.nodes = move.nodes^
        self.lower = move.lower^
        self.upper = move.upper^
        self.ind = move.ind^
        self.pos = move.pos^
        self.metric = move.metric

    def build_tree(mut self) raises: # builds the tree.  Used upon construction
        self.ind = fill_indices_list(self.N)
        self.nodes.clear()
        self.lower.clear()
        self.upper.clear()
        if self.N > 0:
            _ = self.build_tree_for_range(0, self.N-1, -1)

    def build_tree_for_range(mut self, l: Int, u: Int, parent: Int) raises -> Int:
        # recursive function to build, returns the index of the new node.
        # 'nodes', 'lower' and 'upper' grow during recursion, so address them by index.
        var node = len(self.nodes)
        self.nodes.append(KDTreeNode(l, u))
        var base = node * self.dim
        for _ in range(self.dim):
            self.lower.append(0.0)
            self.upper.append(0.0)

        var c = -1
        if (u-l) > self.bucketsize:
            # Compute an APPROXIMATE bounding box for this node.
            # if there is no parent, then this is the root node, and
            # we compute for all dimensions.
            # Otherwise, we copy the bounding box from the parent for
            # all coordinates except for the parent's cut dimension.
            # That, we recompute ourself.
            var maxspread: Float32 = 0.0
            for i in range(self.dim):
                var box = interval(0.0, 0.0)
                if parent < 0 or self.nodes[parent].cut_dim == i:
                    self.spread_in_coordinate(i,l,u,box)
                else:
                    box = interval(self.lower[parent * self.dim + i], self.upper[parent * self.dim + i])
                self.lower[base + i] = box.lower
                self.upper[base + i] = box.upper
                if box.upper - box.lower > maxspread:
                    maxspread = box.upper - box.lower
                    c = i
            # now, c is the identity of which coordinate has the greatest spread.
            # It stays -1 if all the points are identical.

        if c < 0:
            # create a terminal node, with its true bounding box.
            for i in range(self.dim):
                var box = interval(0.0, 0.0)
                self.spread_in_coordinate(i,l,u,box)
                self.lower[base + i] = box.lower
                self.upper[base + i] = box.upper
            return node

        var sum: Float32 = 0.0
        for k in range(l, u+1):
            sum += self._data.load[1](self.ind[k], c)
        var m = self.select_on_coordinate_value(c, sum / Float32(u-l+1), l, u)

        if m < l or m >= u:
            # Everything fell on one side: the inherited box was too loose (or the
            # average was badly rounded). Cut the widest true spread at its middle.
            var maxspread: Float32 = 0.0
            var widest = interval(0.0, 0.0)
            c = -1
            for i in range(self.dim):
                var box = interval(0.0, 0.0)
                self.spread_in_coordinate(i,l,u,box)
                self.lower[base + i] = box.lower
                self.upper[base + i] = box.upper
                if box.upper - box.lower > maxspread:
                    maxspread = box.upper - box.lower
                    widest = box
                    c = i
            if c < 0:
                return node # identical points: terminal node
            var mid = (widest.lower + widest.upper) / 2.0
            if not (mid < widest.upper):
                mid = widest.lower
            m = self.select_on_coordinate_value(c, mid, l, u)

        self.nodes[node].cut_dim = c
        var left = self.build_tree_for_range(l, m, node)
        var right = self.build_tree_for_range(m+1, u, node)

        var cut_val_left = self.upper[left * self.dim + c]
        var cut_val_right = self.lower[right * self.dim + c]
        self.nodes[node].left = left
        self.nodes[node].right = right
        self.nodes[node].cut_val_left = cut_val_left
        self.nodes[node].cut_val_right = cut_val_right
        self.nodes[node].cut_val = (cut_val_left + cut_val_right) / 2.0

        # now recompute true bounding box as union of subtree boxes.
        for i in range(self.dim):
            self.lower[base + i] = min(self.lower[left * self.dim + i], self.lower[right * self.dim + i])
            self.upper[base + i] = max(self.upper[left * self.dim + i], self.upper[right * self.dim + i])
        return node

    def spread_in_coordinate(self, c: Int, l: Int, u: Int, mut interv: interval):
        # return the minimum and maximum of the indexed data between l and u in
        var smin: Float32
        var smax: Float32
        var lmin: Float32
        var lmax: Float32
        var i = l+2

        smin = self._data.load[1](self.ind[l], c)
        smax = smin
        
        # process two at a time.
        while i<= u:
            lmin = self._data.load[1](self.ind[i-1], c)
            lmax = self._data.load[1](self.ind[i], c)

            if lmin > lmax:
                swap(lmin,lmax)

            if smin > lmin:
                smin = lmin
            if smax <lmax:
                smax = lmax
            i += 2

        # is there one more element? 
        if i == u+1:
            var last = self._data.load[1](self.ind[u], c)
            if smin>last:
                smin = last
            if smax<last:
                smax = last
        interv.lower = smin
        interv.upper = smax

    def select_on_coordinate(mut self, c: Int, k: Int, var l: Int, var u: Int):
        #  Move indices in ind[l..u] so that the elements in [l .. k] 
        #  are less than the [k+1..u] elmeents, viewed across dimension 'c'. 
        while l < u:
            var t = self.ind[l]
            var m = l

            for i in range(l+1, u+1):
                if self._data.load[1](self.ind[i], c) < self._data.load[1](t, c):
                    m += 1
                    self.ind.swap_elements(i, m)
            self.ind.swap_elements(l, m)

            if (m <= k):
                l = m+1
            if (m >= k):
                u = m-1

    def select_on_coordinate_value(mut self, c: Int, alpha: Float32, l: Int, u: Int) -> Int:
        #  Move indices in ind[l..u] so that the elements in [l .. return]
        #  are <= alpha, and hence are less than the [return+1..u]
        #  elmeents, viewed across dimension 'c'.
        var lb = l
        var ub = u

        while lb < ub:
            if self._data.load[1](self.ind[lb], c) <= alpha:
                lb += 1 # good where it is.
            else:
                self.ind.swap_elements(lb, ub)
                ub -= 1

        # here ub=lb
        if self._data.load[1](self.ind[lb], c) <= alpha:
            return lb
        return lb-1

    @inline(.always)
    def _point_distance(self, row: Int, sr: SearchRecord) -> Float32:
        var p = self._data.data.unsafe_offset(row * self.dim)
        comptime if Self.EUC:
            return euc_point_dis(p, sr.qv, self.dim, sr.ballsize)
        else:
            var dis: Float32 = 0.0
            for k in range(self.dim):
                dis += self.metric(p.unsafe_offset(k)[] - sr.qv.unsafe_offset(k)[])
                if dis > sr.ballsize:
                    break
            return dis

    @inline(.always)
    def _box_in_search_range(self, node: Int, sr: SearchRecord) -> Bool:
        # does the bounding box of 'node' have any point which is within
        # 'sr.ballsize' of 'sr.qv'?
        var lower = self.lower.unsafe_ptr().unsafe_offset(node * self.dim)
        var upper = self.upper.unsafe_ptr().unsafe_offset(node * self.dim)
        comptime if Self.EUC:
            return euc_box_min_dis(lower, upper, sr.qv, self.dim, sr.ballsize) <= sr.ballsize
        else:
            var dis: Float32 = 0.0
            for k in range(self.dim):
                dis += self.metric(dis_from_bnd(sr.qv.unsafe_offset(k)[], lower.unsafe_offset(k)[], upper.unsafe_offset(k)[]))
                if dis > sr.ballsize:
                    return False
            return True

    @inline(.always)
    def _box_inside_ball(self, node: Int, sr: SearchRecord) -> Bool:
        # is every point of the bounding box of 'node' within the ball?
        var lower = self.lower.unsafe_ptr().unsafe_offset(node * self.dim)
        var upper = self.upper.unsafe_ptr().unsafe_offset(node * self.dim)
        comptime if Self.EUC:
            return euc_box_max_dis(lower, upper, sr.qv, self.dim, sr.ballsize) <= sr.ballsize
        else:
            var dis: Float32 = 0.0
            for k in range(self.dim):
                var x = sr.qv.unsafe_offset(k)[]
                dis += self.metric(max(x - lower.unsafe_offset(k)[], upper.unsafe_offset(k)[] - x))
                if dis > sr.ballsize:
                    return False
            return True

    def _search(self, node: Int, mut sr: SearchRecord, mut result: KDTreeResultVector): # recursive innermost core routine for searching..
        var n = self.nodes[node]

        # when only counting, a node entirely inside the ball needs no descent.
        # (not possible if some of its points may be excluded by decorrelation)
        if sr.count_only and (sr.centeridx < 0 or sr.correltime <= 0) and self._box_inside_ball(node, sr):
            sr.count += n.u - n.l + 1
            return

        if n.left < 0:
            # we are on a terminal node
            if sr.nn == 0:
                self._process_terminal_node_fixedball(n, sr, result)
            else:
                self._process_terminal_node(n, sr, result)
            return

        var ncloser: Int
        var nfarther: Int
        var extra: Float32
        var qval = sr.qv.unsafe_offset(n.cut_dim)[]
        # value of the wall boundary on the cut dimension.
        if qval < n.cut_val:
            ncloser = n.left
            nfarther = n.right
            extra = n.cut_val_right-qval
        else:
            ncloser = n.right
            nfarther = n.left
            extra = qval-n.cut_val_left

        self._search(ncloser, sr, result)

        # first cut
        var bound: Float32
        comptime if Self.EUC:
            bound = Squared(extra)
        else:
            bound = self.metric(extra)
        # points exactly on the radius belong to a fixed-ball search.
        if bound < sr.ballsize or (sr.nn == 0 and bound == sr.ballsize):
            if self._box_in_search_range(nfarther, sr):
                self._search(nfarther, sr, result)

    # for processing final buckets.
    def _process_terminal_node(self, n: KDTreeNode, mut sr: SearchRecord, mut result: KDTreeResultVector):
        for i in range(n.l, n.u + 1):
            var indexofi: Int
            var dis: Float32
            # with rearranged data the index is only read for points that qualify.
            comptime if Self.rearrange:
                dis = self._point_distance(i, sr)
                if dis > sr.ballsize:
                    continue
                indexofi = self.ind[i]
            else:
                indexofi = self.ind[i]
                dis = self._point_distance(indexofi, sr)
                if dis > sr.ballsize:
                    continue

            # decorrelation interval (centeridx is -1 when not in use)
            if sr.centeridx >= 0 and abs(indexofi-sr.centeridx) < sr.correltime:
                continue # skip this point.

            # The list so far is either undersized, or it is not.
            var e = KDTreeResult(dis, indexofi)
            if len(result) < sr.nn:
                result.append_element_and_heapify(e)
                if len(result) == sr.nn:
                    sr.ballsize = result.max_value()
            else:
                sr.ballsize = result.replace_maxpri_elt_return_new_maxpri(e)

    def _process_terminal_node_fixedball(self, n: KDTreeNode, mut sr: SearchRecord, mut result: KDTreeResultVector):
        for i in range(n.l, n.u + 1):
            var indexofi: Int
            var dis: Float32
            comptime if Self.rearrange:
                dis = self._point_distance(i, sr)
                if dis > sr.ballsize:
                    continue
                indexofi = self.ind[i]
            else:
                indexofi = self.ind[i]
                dis = self._point_distance(indexofi, sr)
                if dis > sr.ballsize:
                    continue

            if sr.centeridx >= 0 and abs(indexofi-sr.centeridx) < sr.correltime:
                continue # skip this point.

            if sr.count_only:
                sr.count += 1
            else:
                result.append_element_and_heapify(KDTreeResult(dis, indexofi))

    def _run(self, mut sr: SearchRecord, mut result: KDTreeResultVector) raises:
        if len(self.nodes) == 0:
            raise Error('KDTree: the tree has not been built!')
        self._search(0, sr, result)

    def _sort(self, mut result: KDTreeResultVector):
        comptime if Self.sort_results:
            def cmp_fn(a: KDTreeResult, b: KDTreeResult) -> Bool:
                return a.dis < b.dis
            sort(Span(unsafe_ptr= result._self._data.unsafe_ptr(), length= len(result)), cmp_fn)

    def _point(self, idx: Int) -> Span[Float32, MutUntrackedOrigin]:
        # the stored coordinates of original point 'idx', used as a query vector.
        var row = idx
        comptime if Self.rearrange:
            row = self.pos[idx]
        return Span(unsafe_ptr=self._data.data.unsafe_offset(row * self.dim), length=self.dim)

    def n_nearest(self, qv: Span[Float32, MutUntrackedOrigin], nn: Int, mut result: KDTreeResultVector) raises:
        var sr = SearchRecord(qv)
        sr.nn = nn
        result._self.clear()
        self._run(sr, result)
        self._sort(result)

    def n_nearest_around_point(self, idxin: Int, correltime: Int, nn: Int,
                        mut result: KDTreeResultVector) raises:
        var sr = SearchRecord(self._point(idxin))
        sr.centeridx = idxin
        sr.correltime = correltime
        sr.nn = nn
        result._self.clear()
        self._run(sr, result)
        self._sort(result)

    def r_nearest(self, qv: Span[Float32, MutUntrackedOrigin], r2: Float32, mut result: KDTreeResultVector) raises:
        # search for all within a ball of a certain radius
        var sr = SearchRecord(qv)
        sr.ballsize = r2
        result._self.clear()
        self._run(sr, result)
        self._sort(result)

    def r_count(self, qv: Span[Float32, MutUntrackedOrigin], r2: Float32) raises -> Int:
        # count all within a ball of a certain radius
        var sr = SearchRecord(qv)
        sr.ballsize = r2
        sr.count_only = True
        var unused = KDTreeResultVector()
        self._run(sr, unused)
        return sr.count

    def r_nearest_around_point(self, idxin: Int, correltime: Int, r2: Float32,
                        mut result: KDTreeResultVector) raises:
        var sr = SearchRecord(self._point(idxin))
        sr.centeridx = idxin
        sr.correltime = correltime
        sr.ballsize = r2
        result._self.clear()
        self._run(sr, result)
        self._sort(result)

    def r_count_around_point(self, idxin: Int, correltime: Int, r2: Float32) raises -> Int:
        var sr = SearchRecord(self._point(idxin))
        sr.centeridx = idxin
        sr.correltime = correltime
        sr.ballsize = r2
        sr.count_only = True
        var unused = KDTreeResultVector()
        self._run(sr, unused)
        return sr.count
