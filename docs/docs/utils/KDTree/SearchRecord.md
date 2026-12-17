Mojo struct

# `SearchRecord`

```mojo
@memory_only
struct SearchRecord
```

## Fields

- **qv** (`Pointer[Float32, MutUntrackedOrigin]`)
- **nn** (`Int`)
- **ballsize** (`Float32`)
- **centeridx** (`Int`)
- **correltime** (`Int`)
- **count_only** (`Bool`)
- **count** (`Int`)

## Implemented traits

`AnyType`, `Deinitable`, `Movable`

## Methods

### `__init__`

```mojo
fn def __init__(out self, qv_in: Span[Float32, MutUntrackedOrigin])
```

**Args:**

- **qv_in** (`Span[Float32, MutUntrackedOrigin]`)
- **self** (`Self`)

**Returns:**

`Self`


