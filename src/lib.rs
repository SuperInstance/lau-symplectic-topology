#![doc = include_str!("../README.md")]
#![warn(missing_docs)]
#![allow(
    clippy::empty_line_after_doc_comments,
    clippy::doc_lazy_continuation,
    clippy::needless_range_loop
)]
//! # lau-symplectic-topology
//!
//! Symplectic topology: the study of symplectic manifolds beyond local linear algebra.
//!
//! Covers symplectic capacities, embedding problems, Arnold's conjecture,
//! Lagrangian submanifolds, symplectic reduction, moment maps, Floer homology,
//! and agent phase space structure.

pub mod agent_phase;
pub mod arnold;
pub mod capacity;
pub mod embedding;
pub mod floer;
pub mod lagrangian;
pub mod moment_map;
pub mod reduction;
pub mod symplectic_form;

pub use agent_phase::*;
pub use arnold::*;
pub use capacity::*;
pub use embedding::*;
pub use floer::*;
pub use lagrangian::*;
pub use moment_map::*;
pub use reduction::*;
pub use symplectic_form::*;
