//! Assay Core: the engine behind Assay. The command-line tool in `main.rs` is its first
//! client; an API or MCP server can be added later without changing this library.

pub mod agent;
pub mod audit;
pub mod compare;
pub mod config;
pub mod disclosure;
pub(crate) mod fs_exec;
pub mod fs_policy;
pub mod id;
pub mod join_all;
pub mod model_client;
pub mod policy;
pub mod protocol;
pub mod run;
#[cfg(unix)]
pub mod sandbox;
pub mod sanitize;
pub mod workspace;
