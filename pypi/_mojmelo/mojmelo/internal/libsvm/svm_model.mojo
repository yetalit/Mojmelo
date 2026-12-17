from .svm_parameter import svm_parameter
from .svm_node import svm_node

struct svm_model:
	var param: svm_parameter # parameter
	var nr_class: Int # number of classes, = 2 in regression/one class svm
	var l: Int # total SV
	var SV: Optional[Pointer[Pointer[svm_node, MutUntrackedOrigin], MutUntrackedOrigin]] # SVs (SV[l])
	var sv_coef: Optional[Pointer[Optional[Pointer[Float64, MutUntrackedOrigin]], MutUntrackedOrigin]]	# coefficients for SVs in decision functions (sv_coef[k-1][l])
	var rho: Optional[Pointer[Float64, MutUntrackedOrigin]]	# constants in decision functions (rho[k*(k-1)/2])
	var probA: Optional[Pointer[Float64, MutUntrackedOrigin]] # pariwise probability information
	var probB: Optional[Pointer[Float64, MutUntrackedOrigin]]
	var prob_density_marks: Optional[Pointer[Float64, MutUntrackedOrigin]] # probability information for ONE_CLASS
	var sv_indices: Optional[Pointer[Int, MutUntrackedOrigin]] # sv_indices[0,...,nSV-1] are values in [1,...,num_traning_data] to indicate SVs in the training set

	# for classification only

	var label: Optional[Pointer[Int, MutUntrackedOrigin]] # label of each class (label[k])
	var nSV: Optional[Pointer[Int, MutUntrackedOrigin]]	# number of SVs for each class (nSV[k])
				# nSV[0] + nSV[1] + ... + nSV[k-1] = l
	var free_sv: Int # 1 if svm_model is created by svm_load_model
				# 0 if svm_model is created by svm_train
