# IR Specification

* **Graph**: named DAG with ordered inputs/outputs and a tensor table.
* **Node**: `op_type`, ordered input/output tensor names, attribute map. Passes mark nodes
  `removed`; `Graph::Compact()` drops them and renumbers ids.
* **TensorInfo**: name, shape (`-1` = dynamic), dtype, layout, `is_constant`.
* **SSA invariant**: every tensor has at most one producer. `Graph::Validate()` enforces this
  and that every consumed tensor is defined. `PassManager` validates after every pass.
