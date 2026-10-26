# System architecture
This file provides an overview of Topologiq's architecture.

## 🏗️  Overview
Topologiq iteratively converts a traditional quantum circuit into a logical version of itself, which we call a `BlockGraph` and is also typically referred in the literature on quantum error correction as a space-time diagram.


## 🧩 Core Components
1. Input
  - qBraid circuit manager (`src/topologiq/input/circuit_manager.py`):
    - Manage traditional circuits (e.g. Qiskit, pytket).
    - Convert traditional circuits into QASM.
    - Possible to manage one graph or a collection thereof.
  - ZX manager (`src/topologiq/input/zx_manager.py`):
    - Manage PyZX graphs.
    - QASM -> `AugmentedZXGraph`
    - PyZX graphs -> `AugmentedZXGraph`
    - Other PyZX compatible formats -> `AugmentedZXGraph`.
    - Possible to manage one graph or a collection thereof.
2. MetaGraph manager (`src/topologiq/core/meta_graph.py`)
    - Create a NetworkX `MetaGraph` to act as the searchable space (open/infinite 3D space -> closed/bounded graph space)
    - The `MetaGraph` graph will be based on
      - Valid pattern combinations of the chosen error correction code (surface code)
      - Dimensions and qubit count of the target chip.
3. BlockGraph manager (`src/topologiq/core/bgraph_manager.py`)
    - Iteratively place edges of the primary object in the `AugmentedZXGraph` on the `MetaGraph`.
    - On completion, extract the output `BlockGraph` from the `MetaGraph`.
    - On completion, produce written outputs and any applicable visuals

> Note 1. An `AugmentedZXGraph` is an intermediate representation that holds the full and reduced versions of the PyZX graph used to create it, as well as auxiliary methods to facilitate lattice surgery.
> Note 2. We believe it is possible to slice an input PyZX graph into subgraphs, transform it slightly to ensure all slices are fully internally connected, request a surgery for each slice, then join slice-outputs into an unified output. We are NOT implementing this yet to ensure all other aspects of Topologiq run at maximum performance, but hope and believe this will enable completion of very large circuits.

## Data Flow
In terms of data-flows, Topologiq is as a compiler with a dual-track iterative loop in the middle. 
- Algorithmic track:
  - Traditional circuit [Optional] -> PyZX graph ->
  - `AugmentedZXGraph` ->
  - `MetaGraph` <-> `BlockGraphManager`
  - `BlockGraph`.

## Interoperability
Topologiq is highly interoperable at both input and output levels:
- Input (PyZXs graph or traditional circuits): 
  - Consume PyZX graphs directly
  - Consume a circuit in any qBraid-supported format and transform it into a PyZX graph.
- Output (`BlockGraph`):
  - Directly compatible with TQEC/tqec
  - Easily transformable into a space-time diagram of arbitrary syntax.
