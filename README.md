# Topologiq: Algorithmic Lattice Surgery
**Topologiq** is tool to convert quantum circuits into logical versions of themselves based on the surface code.

[![Unitary Foundation](https://img.shields.io/badge/Supported%20By-UNITARY%20FOUNDATION-FFFF00.svg?style=for-the-badge)](https://unitary.foundation)

## ✨ Overview
The general algorithmic rationale is as follows:
- This
- That
- Something else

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
pip install -r requirements.txt

# Additional steps needed only for contributors
# 3. Opt for an editable installation
pip install -e .
```

## 🚀 Documentation
There is a growing number of examples showing how to use Topologiq in a variety of circumstances.

### Beginner
Examples of how to use Topologiq with circuits designed in a number of frameworks compatible with Topologiq:
- 

### Intermediate
Examples using Topologiq programmatically and with human-readable output files in [BGRAPH](src/topologiq/assets/cnots.bgraph) format.
- 

### Advanced
Examples of how to use Topologiq with [TQEC/tqec](https://github.com/tqec/tqec).
- $\textcolor{red}{\textsf{[Pending]}}$ Using Topologiq and TQEC as part of a shared environment: [Open an issue to contribute an example](https://github.com/tqec/topologiq/issues/new/choose).
- $\textcolor{red}{\textsf{[Pending]}}$ Using Topologiq from within a TQEC environment: [Open an issue to contribute an example](https://github.com/tqec/topologiq/issues/new/choose).

## 🕹️ Desktop UX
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
