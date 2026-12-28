//! LLM Server Launcher: a small desktop front end for llama.cpp's llama-server and Strata.

pub mod catalog;
pub mod config;
pub mod gguf;
pub mod llama;
pub mod monitor;
pub mod params;
pub mod recommend;
pub mod server;
pub mod strata;

pub const APP_NAME: &str = "LLM Server Launcher";
