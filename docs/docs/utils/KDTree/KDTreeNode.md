Mojo struct

# `KDTreeNode`

```mojo
@register_passable_trivial
struct KDTreeNode
```

## Fields

- **cut_dim** (`Int`)
- **cut_val** (`Float32`)
- **cut_val_left** (`Float32`)
- **cut_val_right** (`Float32`)
- **l** (`Int`)
- **u** (`Int`)
- **left** (`Int`)
- **right** (`Int`)

## Implemented traits

`AnyType`, `Copyable`, `Deinitable`, `ImplicitlyCopyable`, `Movable`, `RegisterPassable`, `TrivialRegisterPassable`

## Methods

### `__init__`

```mojo
fn def __init__(l: Int, u: Int) -> Self
```

**Args:**

- **l** (`Int`)
- **u** (`Int`)

**Returns:**

`Self`


