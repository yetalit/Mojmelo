Mojo function

# `sync_parallelize`

```mojo
fn def sync_parallelize[FuncType: def(Int) raises -> None](func: FuncType, num_work_items: Int)
```

Executes func(0) ... func(num_work_items-1) as parallel sub-tasks, and returns when all are complete.

Non-raising closures still bind this signature. Exceptions raised by
`func` abort rather than propagating to the caller.

**Parameters:**

- **FuncType** (`def(Int) raises -> None`): The body function type.

**Args:**

- **func** (`FuncType`): The closure carrying the captured state of the body function.
- **num_work_items** (`Int`): Number of parallel tasks.

