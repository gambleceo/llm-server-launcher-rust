//! Recommended settings for a model on this machine, tuned for AMD Radeon cards.
//!
//! Measured on an RX 9070 XT (16 GB, Vulkan, Windows) with a Ryzen 7 9800X3D.
//!
//! Qwen4-35B-A3B, 64K context, MTP depth 2 (code / prose / explanation, tok/s):
//!   * IQ3_XXS, all of it on the card: 180 / 110 / 138. Depth 3 is slower on prose, a DFlash2 draft on everything;
//!   * UD-Q4_K_XL, 1.4 times the card: 89 / 59 / 75 with the MoE cache against 74 / 45 / 60 with `--fit`;
//!   * filling the card to the brim makes Windows move a part to RAM, and prompts are read at 600 tok/s instead of
//!     2100 to 2900. The MoE cache needs a 2 GB reserve to stay clear of that.
//!
//! Strata on the same Qwen4 UD-Q4_K_XL: 160 / 117 / 138 with its draft layer at depth 3, so it wins wherever a MoE model
//! does not fit. It keeps the cache of experts filled by what the answer uses, and drafts with a layer that stays on the
//! card. Less than 2 GB of reserve was not tried.
//!
//! A 111 GB MoE model, 6 times the card:
//!   * `--ubatch-size 2048` instead of 512 reads long prompts about 9 times faster;
//!   * auto placement (`--fit`) generates as fast as hand-tuned `--n-cpu-moe` (20.5 against 20.8 tok/s) and cannot
//!     overfill the card. Overfilling matters: on Windows such a request hangs for minutes and then fails;
//!   * loading into RAM (`--load-mode none`) works, while mlock hits a Windows quota.

use crate::catalog::Model;
use crate::llama::{Device, Machine, best_device};
use crate::params::{LLAMA, STRATA, Values};
use crate::strata::Profile;

/// Changes the recommendation for llama.cpp into the one for Strata.
pub fn for_strata(v: &mut Values, profile: Option<&Profile>) {
    v.set("reserve", 2048);
    v.set("kv_type_k", "q8_0");
    if let Some(profile) = profile {
        v.set("mtp", profile.has_draft_layer());
        v.set("mtp_depth", profile.draft_depth().clamp(2, 16));
    }
}

/// Strata is worth it for a MoE model that does not fit the card, once the model is prepared.
pub fn best_engine(model: &Model, devices: &[Device], profile: Option<&Profile>) -> &'static str {
    if profile.is_some() && model.is_moe() && offloads(model, devices) { STRATA } else { LLAMA }
}

fn card_memory(devices: &[Device]) -> f64 {
    best_device(devices).filter(|d| !d.is_integrated()).map_or(0, |d| d.total_mib << 20) as f64
}

/// What the card would have to hold.
fn weights(model: &Model) -> f64 {
    model.size.saturating_sub(model.tables) as f64
}

fn offloads(model: &Model, devices: &[Device]) -> bool {
    weights(model) > card_memory(devices) * 0.85 // the rest of the card goes to context and compute buffers
}

pub fn recommend(model: &Model, devices: &[Device], pc: Machine) -> Values {
    let gpu = best_device(devices);
    let offloads = offloads(model, devices);
    let fits_ram = (model.size as f64) < pc.ram as f64 * 0.9;
    let big_moe = model.is_moe() && offloads;
    let cache = big_moe && weights(model) <= card_memory(devices) * 2.0; // not measured on models that are larger against the card
    let vendor_sampling = model.temp.is_some() || model.top_p.is_some() || model.top_k.is_some();

    let mut v = Values::default();
    v.set("engine", LLAMA);
    v.set("ctx", if model.context > 0 { model.context.clamp(1024, 65536) } else { 65536 });
    v.set("reasoning", "");
    v.set("effort", "");
    v.set("vision", false);
    v.set("mmproj", model.mmproj.as_ref().map_or(String::new(), |p| p.to_string_lossy().into_owned()));
    v.set("parallel", 1);
    v.set("device", gpu.map_or("", |d| d.id.as_str()));
    v.set("placement", if cache { "cache" } else { "auto" });
    // a model that just fits needs the room, and one that leaves plenty free does not care
    v.set("reserve", if cache { 2048 } else if offloads { 1024 } else { 512 });
    v.set("gpu_layers", 999);
    v.set("cpu_moe", if big_moe { model.layers.clamp(0, 999) } else { 0 });
    v.set("kv_type_k", if model.quant_kv_k { "q8_0" } else { "f16" });
    v.set("kv_type_v", if model.quant_kv_v { "q8_0" } else { "f16" });
    v.set("flash_attn", "on");
    v.set("load_mode", if fits_ram { "none" } else { "mmap" });
    v.set("batch", 2048);
    v.set("ubatch", if big_moe { 2048 } else { 512 });
    v.set("threads", pc.cores.clamp(1, 512));
    v.set("mtp", model.has_mtp);
    v.set("mtp_depth", 2);
    v.set("temp", model.temp.unwrap_or(0.8));
    v.set("top_p", model.top_p.unwrap_or(0.95));
    v.set("top_k", model.top_k.unwrap_or(40));
    v.set("min_p", model.min_p.unwrap_or(if vendor_sampling { 0.0 } else { 0.05 }));
    v.set("presence", 0.0);
    v.set("repeat", 1.0);
    v.set("extra", "");
    v.set("lan", false);
    v.set("port", 8080);
    v.set("alias", model.alias());
    v
}
