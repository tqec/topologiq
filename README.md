# Topologiq: Algorithmic Lattice Surgery
**Topologiq** is a logical compiler for the surface code.

[![Unitary Foundation](https://img.shields.io/badge/Supported%20By-UNITARY%20FOUNDATION-FFFF00.svg?style=for-the-badge)](https://unitary.foundation)

## ✨ Overview
Topologiq traverses the input circuit's graph exchanging gates/edges for their corresponding [lattice surgery primitives](https://tqec.github.io/tqec/user_guide/terminology.html).
- Input: Consume a traditional quantum circuit (PyZX graphs supported natively) (Qiskit, pytket, and other circuits transpiled into PyZX graphs, via QASM).
- First ID: Define the ID, position, and kind of the very first spider in the QUEUE.
- Queue: Pre-calculate the full QUEUE ahead of surgery
    - For the time being, all graph traversing rationales follow one or another type of bread-first-search (BFS) approach.
    - Pre-calculating the queue allows for multiple queuing rationales and facilitates dynamic adjustments and recursiveness.
- Compile (main loop): Visit each `(u,v)` pair in the queue.
    - Check that `u` was processed as part of a prior visitation.
    - Pathfinding:
        - Standard edge (`v` has not been placed previously): find shortest paths to many viable positions positions for `v`
        - Cross edge (`v` was placed in a prior visitation): find the shortest path between `u` and `v`
    - Path distillation:
        - Standard edge: eliminate paths not compatible with completion of future `(u,v)` placements.
        - Cross edge: discard path and re-run pathfinding if path is not compatible with completion of future `(u,v)` placements.
    - Value function:
        - Standard edge: Choose a winner path between all paths that survive distillation.
        - Cross edge: Accept the first path that survives distillation (also shortest possible path).

> NB! The description of the algorithm above offers a fair logical overview of Topologiq but does not include *"keep-alive"* subroutines that keep placements from blocking one another. These subroutines have thus far required implementing the algorithm in a less bulletted and manner.

An animated visualisation is given below.

![Algorithmic lattice surgery of three CNOTs using Topologiq](./assets/media/cnots.gif)

*Figure 1. Algorithmic lattice surgery of three CNOTs using Topologiq.*

## 🔗 Gate support
Topologiq supports the following gate set and combinations thereof:

> NB! The block patterns in the images below are **SOFT patterns**. Topologiq yields the patterns in the images if there are no other gates in the circuit. However, the patterns are flexible and will bend and stretch during the lattice surgery. That is, *literally*, what Topologiq does. It bends patterns around in ways that do not break the topology of the computation.

| CLIFFORD | | NON-CLIFFORD | |
| -------- | ------------ | ------------ | ------------ |
| **X, Z, I:** | ![Block pattern (X/Z/I)](./assets/media/xzi.png) | **Cultivation:** | ![Block pattern (MSC)](./assets/media/msc.png) |
| **CNOT, CZ:** | ![Block pattern (CNOT/CZ)](./assets/media/cnot_cz.png) | **Conditional:** | ![Block pattern (MSC)](./assets/media/conditional.png)  |
| **Hadamard:** | ![Block pattern (Hadamard)](./assets/media/hadamard.png) | **T:** | ![Block pattern (T)](./assets/media/t.png) |
| **Y:** | ![Block pattern (Y)](./assets/media/yi.png) |  |  |
| **S:** | ![Block pattern (S)](./assets/media/s.png) |  |  |

## 🏛️ Architecture
Topologiq is designed to be (or at the very least, become) highly modular. The final goal is to allow anyone to easily modify aspects of Topologiq and even develop end-to-end "flavours" re-interpreting several components.

An overview of Topologiq's general architecture is available [here](docs/concepts/architecture.md).

## 🛠 Install
Currently, the best way to test **Topologiq** is to clone the repository, recreate the environment, and install dependencies.

### Using UV
```bash
# 1. Clone repository. 
git clone https://github.com/jbolns/topologiq.git

# 2. Sync environment.
uv sync  # Topologiq
# or
uv sync --group integration  # Topologiq w. TQEC/tqec

# Additional steps needed only for contributors
# 3. Opt for an editable installation
uv sync --group all
uv pip install -e .
```

### Using PIP
```bash
# 1. Clone repository. 
git clone https://github.com/jbolns/topologiq.git

# 2. Recreate environment.
# 2.1. Environment creation
python -m venv .venv

# 2.2. Environment activation
.venv\Scripts\activate.bat  # Windows
source .venv/bin/activate  # Linux

# 2.3. Install dependencies
pip install .

# Additional steps needed only for contributors
# 3. Opt for an editable installation
pip install -e .
```

### Optional: verify results with bloq
`BlockGraph.verify()` checks a finished block graph against a PyZX graph using [bloq](https://github.com/inmzhang/bloq). It needs a small Rust extension, so [install Rust](https://rustup.rs) first. The first build downloads and compiles bloq, which can take several minutes.

```bash
# Using UV. A later `uv sync` without `--group verify` uninstalls the extension.
uv sync --group verify

# Using PIP (with the environment activated)
pip install ./rust/verification
```

```python
builder.compile()
builder.bgraph.verify(pyzx_graph)  # True, or raises an error saying what is wrong
```

> NB! T gates must be gadgetized. QASM input is gadgetized automatically. For PyZX graphs, run `zx.simplify.gadgetize(graph, graphlike=False)` and `zx.id_simp(graph)` before compiling.

> NB! Write a π/4 rotation about X as `h; t; h`. Topologiq does not currently convert `rx(pi/4)`, or an X spider with phase π/4, correctly.

## 🚀 Documentation
There is a growing number of examples showing how to use Topologiq in a variety of circumstances.

### Beginner
Using Topologiq with circuits designed in a number of frameworks compatible with Topologiq:
- [Using small ***PyZX*** circuits (basic gates, CNOT, small CNOT-based graphs) as input](docs/examples/panel_small.py).
- [Using ***QASM*** files as input (CNOTs, multiple)](docs/examples/input_qasm.py).
- [Using ***Qiskit*** circuits as input (GHZ)](docs/examples/input_qiskit.py).
- $\textcolor{red}{\textsf{[Pending]}}$ [Using ***Qrisp*** circuits as input (H-Z-S-T)]().
- $\textcolor{red}{\textsf{[Pending]}}$ Other qBraid supported formats: [Open an issue to contribute an example](https://github.com/tqec/topologiq/issues/new/choose).
- $\textcolor{red}{\textsf{[Pending]}}$ Other circuit design framework able to output QASM: [Open an issue to contribute an example](https://github.com/tqec/topologiq/issues/new/choose).


### Intermediate
Using Topologiq programmatically and taking advantage of configurable options.
- [Varying depth HT-sequences in highly restrained surface/space](docs/examples/variations_ht.py).
- [Lattice surgery in (a) restrained space, (b) pseudo-open spaces, and (c) with outputs available in time](docs/examples/variations_steane.py).
- [Randomised testing using Clifford and Clifford+T random input circuits](docs/examples/panel_random.py).

### Advanced
Using Topologiq as a step in a broader fault-tolerant (FT) pipeline.
- $\textcolor{red}{\textsf{[Pending]}}$ Topologiq + TQEC: [Open an issue to contribute an example](https://github.com/tqec/topologiq/issues/new/choose).
- $\textcolor{red}{\textsf{[Pending]}}$ Topologiq + bloq: [Open an issue to contribute an example](https://github.com/tqec/topologiq/issues/new/choose).

## 🕹️ Desktop UX
> NB! The UX is temporarily out of service due to changes in the data objects that resulted from a recent massive update. For the latest working version, see branch `stable_v1`.

Topologiq has an interactive User Interface (UX) powered jointly by [qBraid](https://github.com/qBraid/qBraid), [PyZX](https://github.com/zxcalc/pyzx), [ZXLive](https://github.com/zxcalc/zxlive) and, of course, Topologiq.

The UX is highly recommended for:
*   **Learning:** The UX makes it easy to visually explore Topologiq's capabilities and understand how specific parameter choices impact outputs.
*   **Research:** The UX makes it easy to programmatically and visually create and manage a collection of slightly-different versions of a given circuit and compare the respective outputs.

You can launch the UX from the root of the repository (no additional installation steps needed).

```bash
uv run src/topologiq/app.py
```

You can also find a video showing usage of the UX by clicking [here](docs/media/ux_intro.mp4).

## 👷🏽‍♂️ Contributing
Pull requests and issues are more than welcomed!

See [CONTRIBUTING](./CONTRIBUTING.md) for specific instructions to start contributing.

## 📜 License
Topologiq is licensed under an [Apache 2.0 license](./LICENSE).

The [`ETHICAL_NOTICE.md`](ETHICAL_NOTICE.md) contains additional **ethical use** pointers.

## 🏟️ Community
Every Wednesday at 8:30am PST, we hold [meetings](https://meet.jit.si/TQEC-design-automation) to discuss project progress and conduct educational talks related to TQEC.

Here are some helpful links to learn more about the TQEC community and Topologiq:
- Overview of state of the art 2D QEC: [Slides](https://docs.google.com/presentation/d/1xYBfkVMpA1YEVhpgTZpKvY8zeOO1VyHmRWvx_kDJEU8/edit?usp=sharing)/[Video](https://www.youtube.com/watch?v=aUtH7wdwBAM&t=2s)
- Introduction to surface code quantum computation: [Slides](https://docs.google.com/presentation/d/1GxGD9kzDYJA6X47BXGII2qjDVVoub5BsSVrGHRZINO4/edit?usp=sharing)
- Programming a quantum computer using SketchUp: [Slides](https://docs.google.com/presentation/d/1MjFuODipnmF-jDstEnQrqbsOtbSKZyPsuTOMo8wpSJc/edit?usp=sharing)/[Video](https://drive.google.com/file/d/1o1LMiidtYDcVoEFZXsJPb7XdTkZ83VFX/view?usp=drive_link)
- Overview of Topologiq: [Video](https://drive.google.com/file/d/1C9Kke4qSYd0lX5qO_yvUX88DsPt8kyaP/view?usp=drive_link)
- Qiskit->QASM->Topologiq interoperability: [Video](https://drive.google.com/file/d/1tFYNmvvyNDT04BK6U3ESRZVXB1PrObGd/view).

All the resources and group meeting recordings are available at [this link](https://docs.google.com/spreadsheets/d/11DSA2wzKLOrfTGNHunFvzsMYeO7jZ8Ny8kpzoC_wKQg/edit?usp=sharing&resourcekey=0-PdGFkp5s-4XWihMSxk0UIg).

Please join the [Google group](https://groups.google.com/g/tqec-design-automation) to receive more updates and information!



<br />
<br />
<br />
