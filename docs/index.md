<a id="readme-top"></a>

[![Issues][issues-shield]][issues-url]
[![BSD-3-Clause License][license-shield]][license-url]
![CodeQL](https://github.com/yetalit/Mojmelo/workflows/CodeQL/badge.svg)

<br />
<div align="center">
  <a href="https://github.com/yetalit/mojmelo">
    <img src="https://pypi-camo.freetls.fastly.net/44d368ea64684e7f6fe64370d658e29271256a24/68747470733a2f2f7261772e67697468756275736572636f6e74656e742e636f6d2f796574616c69742f4d6f6a6d656c6f2f6d61696e2f696d616765732f6c6f676f2d6d696e2e6a7067" alt="Logo" width="256" height="256">
  </a>
  <h3 align="center">Mojmelo</h3>
  <p align="center">
    <a href="https://github.com/yetalit/mojmelo/issues/new?labels=bug&template=bug-report---.md">Report Bug</a>
    ·
    <a href="https://github.com/yetalit/mojmelo/issues/new?labels=enhancement&template=feature-request---.md">Request Feature</a>
  </p>
</div>

## About The Project

The name `Mojmelo` is derived from the "Mojo Machine Learning" expression. It includes the implementation of Machine Learning algorithms from scratch in pure Mojo.
Here is the list of the algorithms:
* Linear Regression
* Polynomial Regression
* Logistic Regression
* KNN
* KMeans
* HDBSCAN
* DBSCAN
* SVM
* Naive Bayes
    1. GaussianNB
    2. MultinomialNB
    3. BernoulliNB
* Decision Tree (Regression/Classification)
* Random Forest (Regression/Classification)
* GBDT (Regression/Classification)
* PCA

Preprocessing:
* normalize
* MinMaxScaler
* StandardScaler
* KFold
* GridSearchCV
* LabelEncoder

**Documentation:** https://yetalit.github.io/Mojmelo/docs/_index.html

## Getting Started

If you are not familiar with Mojo projects, you can get started here: https://mojolang.org/docs/manual/get-started/

### Prerequisites

* mojo-compiler 1.3.0 or later

Optionally, bellow Python packages can be installed for a better usability and to run tests:
1. Numpy
2. Pandas
3. Scikit-learn
4. Matplotlib

### Installation

There are three ways to install mojmelo: Using Pixi CLI, PyPI CLI and through the source code.

Additionally, completing the setup process (discussed later) is recommended.

#### Pixi CLI

Make sure you have the Modular community channel (https://repo.prefix.dev/modular-community) in your `pixi.toml` file in the channels section, then add mojmelo this way:
```
pixi add mojmelo
```

To start the setup process, run the following command from the `main folder` of your project:
```
bash ./.pixi/envs/default/etc/conda/test-files/mojmelo/0/tests/setup.sh
```

Note: If CPU cache details are available by the OS, benchmarking parts of the setup will be skipped. Otherwise, please try not to run other tasks on your pc during the process for better results.

#### PyPI CLI

Using the command below, the PyPI package containing the source code will be installed:
```
pip install mojmelo
```

Then start the setup process this way:
```
mojmelo-setup
```

Note: If CPU cache details are available by the OS, benchmarking parts of the setup will be skipped. Otherwise, please try not to run other tasks on your pc during the process for better results.

#### Source Code

Mojmelo can also be installed through the source code. This way, you will have the source code in your project.

First, Download `mojmelo` folder and `setup.mojo` file. To start the setup process, run these commands from where `mojmelo` folder and `setup.mojo` file are stored:
```
mojo build setup.mojo -o setup &&
./setup &&
./setup 1 &&
./setup 2 &&
./setup 3 &&
./setup 4 &&
./setup 5 &&
./setup 6 &&
./setup 7 &&
./setup 8 &&
./setup 9 &&
rm -f ./setup
```

Note: If CPU cache details are available by the OS, benchmarking parts of the setup will be skipped. Otherwise, please try not to run other tasks on your pc during the process for better results.

## Usage

Importing models is straightforward:
```python 
from mojmelo.LinearRegression import LinearRegression
```
You may also want to use the utility codes written for this project:
```python 
from mojmelo.linalg.Matrix import Matrix
from mojmelo.utils.utils import *
```
Here is an example code demonstrating a common training process:
```python
from mojmelo.KNN import KNN
from mojmelo.linalg.Matrix import Matrix
from mojmelo.preprocessing import train_test_split, GridSearchCV, LabelEncoder
from mojmelo.utils.utils import accuracy_score
from std.python import Python
from std import os

def main() raises:
    # Load the Iris dataset from scikit-learn using the Python interoperability API.
    var iris = Python.import_module("sklearn.datasets").load_iris()

    # Create a LabelEncoder instance.
    # This converts class labels into integer values that the model can work with.
    var le = LabelEncoder()

    # Convert the NumPy feature array into a native Matrix.
    var X = Matrix.from_numpy(iris.data)
    # Encode the target labels into integer values.
    var y = le.fit_transform(iris.target)

    # Define the hyperparameter values to test.
    # Here we evaluate KNN with k = 3, 5, and 7.
    var params = Dict[String, List[String]]()
    params["k"] = ["3", "5", "7"]
    # Find the best hyperparameters using grid search.
    # - accuracy_score is the evaluation metric.
    # - n_jobs=-1 uses all available CPU cores.
    #
    # GridSearchCV returns the best hyperparameters and their score. [0] contains the best parameters.
    var best_params = GridSearchCV[KNN[]](
        X,
        y,
        params,
        accuracy_score,
        cv=4,
        n_jobs=-1,
    )[0].copy()
    print("Tuned parameters:", best_params)

    # Split the dataset into training and testing sets.
    var X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=1234,
    )

    # Create a KNN model using the best hyperparameters found above.
    var knn = KNN(best_params)
    # Train the model using the training data.
    knn.fit(X_train, y_train)
    # Save the trained model to disk.
    knn.save("knn")

    # Load the saved model back from disk.
    knn = KNN.load("knn")
    # Predict the labels for the test samples.
    var y_pred = knn.predict(X_test)
    # Compare the predictions with the expected labels.
    print("KNN classification accuracy:", accuracy_score(y_test, y_pred))

    # Remove the saved model file created by this example.
    os.remove("knn.mjml")
```
More examples are available in [`tests`](https://github.com/yetalit/Mojmelo/blob/main/tests) folder.

## Benchmarks (AMD Zen 4)

[`KMeans`](https://github.com/yetalit/Mojmelo/blob/main/benchmarks/kmeans_bench.mojo)

| Model          | Fit Time (s)    | ARI vs sklearn | ARI vs truth |
|----------------|-----------------|----------------|--------------|
| sklearn KMeans | 0.1142 ± 0.0054 |       -        | 0.9389       |
| mojmelo KMeans | 0.1096 ± 0.0074 | 0.8821         | 0.9389       |

[`HDBSCAN`](https://github.com/yetalit/Mojmelo/blob/main/benchmarks/hdbs_bench.mojo) (algorithm='boruvka_kdtree')

| Model            | Fit Time (s)    | ARI vs sklearn | ARI vs fast_hdbscan | ARI vs truth |
|------------------|-----------------|----------------|---------------------|--------------|
| skl-contrib HDBS | 1.1714 ± 0.0041 |       -        |          -          | 0.9990       |
| fast hdbscan     | 0.2689 ± 0.0018 |       -        |          -          | 0.9913       |
| mojmelo HDBS     | 0.2683 ± 0.0022 | 0.9922         | 0.9913              | 0.9912       |

[`DBSCAN`](https://github.com/yetalit/Mojmelo/blob/main/benchmarks/dbs_bench.mojo) (algorithm='kd_tree')

| Model       | Fit Time (s)    | ARI vs sklearn | ARI vs truth |
|-------------|-----------------|----------------|--------------|
| sklearn DBS | 0.4164 ± 0.0068 |       -        | 0.8600       |
| mojmelo DBS | 0.3923 ± 0.0076 | 1.0000         | 0.8600       |

[`KNN`](https://github.com/yetalit/Mojmelo/blob/main/benchmarks/knn_bench.mojo) (algorithm='kd_tree')

| Model       | Fit Time (s)    | Predict Time (s) | Accuracy |
|-------------|-----------------|------------------|----------|
| sklearn KNN | 0.0233 ± 0.0006 | 0.3491 ± 0.0091  | 0.9509   |
| mojmelo KNN | 0.0072 ± 0.0002 | 0.2579 ± 0.0059  | 0.9509   |

[`SVM`](https://github.com/yetalit/Mojmelo/blob/main/benchmarks/svm_bench.mojo)

| Model       | Fit Time (s)    | Predict Time (s) | Accuracy |
|-------------|-----------------|------------------|----------|
| sklearn SVM | 1.8872 ± 0.0087 | 0.5241 ± 0.0004  | 0.9520   |
| mojmelo SVM | 1.1735 ± 0.0177 | 0.0869 ± 0.0004  | 0.9520   |

[`DecisionTreeClassifier`](https://github.com/yetalit/Mojmelo/blob/main/benchmarks/dtc_bench.mojo)

| Model       | Fit Time (s)    | Predict Time (s) | Accuracy |
|-------------|-----------------|------------------|----------|
| sklearn DTC | 0.7962 ± 0.0022 | 0.0006 ± 0.0001  | 0.9127   |
| mojmelo DTC | 0.0707 ± 0.0032 | 0.0001 ± 0.0000  | 0.9132   |

[`DecisionTreeRegressor`](https://github.com/yetalit/Mojmelo/blob/main/benchmarks/dtr_bench.mojo)

| Model       | Fit Time (s)    | Predict Time (s) | MSE       |
|-------------|-----------------|------------------|-----------|
| sklearn DTR | 0.5725 ± 0.0003 | 0.0007 ± 0.0000  | 7485.3490 |
| mojmelo DTR | 0.0662 ± 0.0042 | 0.0001 ± 0.0000  | 7481.7056 |

[`RandomForestClassifier`](https://github.com/yetalit/Mojmelo/blob/main/benchmarks/rfc_bench.mojo)

| Model       | Fit Time (s)    | Predict Time (s) | Accuracy |
|-------------|-----------------|------------------|----------|
| sklearn RFC | 0.4282 ± 0.0081 | 0.0141 ± 0.0002  | 0.9294   |
| mojmelo RFC | 0.3811 ± 0.0039 | 0.0016 ± 0.0003  | 0.9204   |

[`RandomForestRegressor`](https://github.com/yetalit/Mojmelo/blob/main/benchmarks/rfr_bench.mojo)

| Model       | Fit Time (s)    | Predict Time (s) | MSE       |
|-------------|-----------------|------------------|-----------|
| sklearn RFR | 2.0257 ± 0.0050 | 0.0134 ± 0.0004  | 8454.5517 |
| mojmelo RFR | 1.2247 ± 0.0094 | 0.0067 ± 0.0002  | 9155.6895 |

[`PCA`](https://github.com/yetalit/Mojmelo/blob/main/benchmarks/pca_bench.mojo) (svd_solver='full')

| Model       | Fit Time (s)    | Transform Time (s) | Explained Var |
|-------------|-----------------|--------------------|---------------|
| sklearn PCA | 1.0741 ± 0.0193 | 0.0380 ± 0.0030    | 0.5375        |
| mojmelo PCA | 1.3186 ± 0.0103 | 0.0605 ± 0.0005    | 0.5375        |

## Contributing

Contributions are what make the open source community such an amazing place to learn, inspire, and create. Any contributions you make are **greatly appreciated**.

Contributions can be done to the project in these 3 ways:
1. Applying improvements to the code and opening a Pull Request
2. Reporting a bug
3. Suggesting new features

<!-- ACKNOWLEDGMENTS -->
## Acknowledgments

* Mojo usage and distribution are licensed under the [Modular Community License](https://www.modular.com/legal/community).

* <a href='https://www.csie.ntu.edu.tw/~cjlin/libsvm/'>Libsvm</a>, A Library for Support Vector Machines by Chih-Chung Chang and Chih-Jen Lin licensed under the BSD-3-Clause license.

* `HDBSCAN` implementation is partially based on <a href='https://hdbscan.readthedocs.io/en/latest/'>hdbscan</a> by Leland McInnes, John Healy and Steve Astels licensed under the BSD-3-Clause license and <a href='https://fast-hdbscan.readthedocs.io/en/latest/'>Fast Multicore HDBSCAN</a> by Tutte Institute for Mathematics and Computing licensed under the BSD-2-Clause license.

* `BDCSVD` implementation is based on <a href='https://libeigen.gitlab.io'>Eigen</a>, a C++ template library for linear algebra: matrices, vectors, numerical solvers, and related algorithms by Benoit Jacob, Gael Guennebaud and others licensed under the MPL-2.0 license.

* `matmul` implementation is based on <a href='https://github.com/YichengDWu/matmul.mojo/'>matmul.mojo</a> by Ethan Wu (YichengDWu) licensed under the Apache-2.0 license.

* `argmin` and `argmax` implementations and `utils.algorithm` submodule are based on codes from <a href='https://github.com/modular/modular/'>Modular</a> licensed under the Apache License v2.0 with LLVM Exceptions.

* <a href='https://arxiv.org/abs/physics/0408067/'>KDTREE2</a>, a kd-tree implementation in Fortran 95 and C++ by Matthew B. Kennel.

* Initially drew inspiration from Patrick Loeber's <a href='https://github.com/patrickloeber/MLfromscratch/'>MLfromscratch</a>.


[issues-shield]: https://img.shields.io/github/issues/yetalit/mojmelo
[issues-url]: https://github.com/yetalit/mojmelo/issues
[license-shield]: https://img.shields.io/badge/license-BSD%203--Clause-blue
[license-url]: https://github.com/yetalit/Mojmelo/blob/main/LICENSE
