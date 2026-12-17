Mojo function

# `KFold`

```mojo
fn def KFold[m_type: CV](mut model: m_type, X: Matrix, y: Matrix, scoring: def(Matrix, Matrix) raises thin -> Float32, n_splits: Int = Int(5), random_state: Int = Int(-1)) -> Float32
```

K-Fold cross-validator.

**Parameters:**

- **m_type** (`CV`): Model type.

**Args:**

- **model** (`m_type`): Model.
- **X** (`Matrix`): Samples.
- **y** (`Matrix`): Targets.
- **scoring** (`def(Matrix, Matrix) raises thin -> Float32`): Scoring function.
- **n_splits** (`Int`): Number of folds.
- **random_state** (`Int`): Controls the shuffling applied to the data. A negative value means "time-seeded".

**Returns:**

`Float32`: Score.

**Raises:**

