use bloq_graph::BlockGraph;
use bloq_graph::verify::{
    BoundaryOrder, LogicalVerifier, QuizxGraph,
};
use glam::IVec3;
use pyo3::{exceptions::PyValueError, prelude::*};
use quizx::graph::{EType, GraphLike, VType};
use quizx::phase::Phase;

type Pos = (i32, i32, i32);

fn err(e: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// vertices: (id, PyZX type, phase numerator, phase denominator), phase in units of pi
#[pyfunction]
fn verify(
    blog: &str,
    vertices: Vec<(usize, u8, i64, i64)>,
    edges: Vec<(usize, usize, bool)>,
    inputs: Vec<usize>,
    outputs: Vec<usize>,
    input_ports: Vec<Pos>,
    output_ports: Vec<Pos>,
) -> PyResult<bool> {
    let mut expected = QuizxGraph::new();
    let mut ids = std::collections::HashMap::new();
    for (id, ty, num, den) in vertices {
        let ty = match ty {
            0 => VType::B,
            1 => VType::Z,
            2 => VType::X,
            _ => return Err(err("unsupported vertex type")),
        };
        ids.insert(id, expected.add_vertex_with_phase(ty, Phase::from((num, den))));
    }
    let v = |id: usize| ids.get(&id).copied().ok_or_else(|| err("unknown vertex id"));
    for (s, t, hadamard) in edges {
        let ety = if hadamard { EType::H } else { EType::N };
        expected.add_edge_with_type(v(s)?, v(t)?, ety);
    }
    expected.set_inputs(inputs.into_iter().map(v).collect::<PyResult<_>>()?);
    expected.set_outputs(outputs.into_iter().map(v).collect::<PyResult<_>>()?);

    let graph = BlockGraph::from_blog_text(blog).map_err(err)?;
    let pos = |p: Vec<Pos>| p.into_iter().map(|(x, y, z)| IVec3::new(x, y, z)).collect();
    let order = BoundaryOrder::new(pos(input_ports), pos(output_ports));
    let verifier = LogicalVerifier::with_boundaries_and_internal_measurements(&graph, order).map_err(err)?;
    verifier.verify(&expected, 64, 0).map_err(err)?;
    Ok(true)
}

#[pymodule]
fn verification(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(verify, m)?)
}