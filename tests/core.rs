use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

use llm_server_launcher::catalog::{Model, scan};
use llm_server_launcher::config::{Config, opencode_config};
use llm_server_launcher::gguf::{self, Value as Meta};
use llm_server_launcher::llama::{Build, Device, Machine, best_device, parse_devices, parse_flags};
use llm_server_launcher::params::{PARAMS, Value, Values, build_args, relevant, shell_line, split_extra};
use llm_server_launcher::recommend::{best_engine, for_strata, recommend};
use llm_server_launcher::strata::Strata;

const HELP: &str = "\
----- common params -----

-h,    --help, --usage                  print usage and exit
-c,    --ctx-size N                     size of the prompt context, see --not-an-option
-fa,   --flash-attn [on|off|auto]       set Flash Attention use
--host HOST                             IP address to listen on
                                        --also-not-an-option in a description
";
const DEVICES: &str = "\
Available devices:
  Vulkan0: AMD Radeon RX 9070 XT (16304 MiB, 11461 MiB free)
  Vulkan1: AMD Radeon(TM) Graphics (104983 MiB, 99733 MiB free)
";
const PC: Machine = Machine { ram: 128_000_000_000, cores: 8 };

fn text(s: &str) -> Meta {
    Meta::Text(s.into())
}

fn put(out: &mut Vec<u8>, value: &Meta, with_kind: bool) {
    let kind = |k: u32, out: &mut Vec<u8>| {
        if with_kind {
            out.extend(k.to_le_bytes());
        }
    };
    match value {
        Meta::Int(n) => {
            kind(10, out);
            out.extend((*n as u64).to_le_bytes());
        }
        Meta::Float(x) => {
            kind(6, out);
            out.extend((*x as f32).to_le_bytes());
        }
        Meta::Bool(b) => {
            kind(7, out);
            out.push(u8::from(*b));
        }
        Meta::Text(s) => {
            kind(8, out);
            out.extend((s.len() as u64).to_le_bytes());
            out.extend(s.as_bytes());
        }
        Meta::List(items) => {
            kind(9, out);
            let mut first = Vec::new();
            put(&mut first, &items[0], true);
            out.extend(&first[..4]);
            out.extend((items.len() as u64).to_le_bytes());
            items.iter().for_each(|i| put(out, i, false));
        }
        Meta::Skipped => unreachable!(),
    }
}

fn make_gguf(path: &Path, meta: &[(&str, Meta)]) {
    let mut out = b"GGUF\x03\0\0\0\0\0\0\0\0\0\0\0".to_vec();
    out.extend((meta.len() as u64).to_le_bytes());
    for (key, value) in meta {
        put(&mut out, &text(key), false);
        put(&mut out, value, true);
    }
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, out).unwrap();
}

/// Adds tensors of the given sizes to a file without any; the data itself is a hole.
fn add_tensors(path: &Path, tensors: &[(&str, u64)]) {
    let mut out = fs::read(path).unwrap();
    out[8..16].copy_from_slice(&(tensors.len() as u64).to_le_bytes());
    let mut offset = 0u64;
    for (name, size) in tensors {
        put(&mut out, &text(name), false);
        out.extend(1u32.to_le_bytes());
        out.extend(size.to_le_bytes());
        out.extend(0u32.to_le_bytes());
        out.extend(offset.to_le_bytes());
        offset += size.next_multiple_of(32);
    }
    let data = (out.len() as u64).next_multiple_of(32);
    fs::write(path, out).unwrap();
    fs::OpenOptions::new().write(true).open(path).unwrap().set_len(data + offset).unwrap();
}

fn moe_meta(name: &str) -> Vec<(&'static str, Meta)> {
    vec![
        ("general.architecture", text("testmoe")),
        ("general.type", text("model")),
        ("general.name", text(name)),
        ("general.sampling.temp", Meta::Float(1.0)),
        ("general.sampling.top_p", Meta::Float(0.95)),
        ("tokenizer.ggml.tokens", Meta::List((0..200).map(|i| text(&format!("tok{i}"))).collect())),
        ("tokenizer.ggml.scores", Meta::List(vec![Meta::Float(0.0); 200])),
        ("testmoe.block_count", Meta::Int(40)),
        ("testmoe.context_length", Meta::Int(262_144)),
        ("testmoe.expert_count", Meta::Int(256)),
        ("testmoe.nextn_predict_layers", Meta::Int(1)),
        ("testmoe.ple.layers", Meta::List(vec![Meta::Int(1)])),
    ]
}

fn moe(root: &Path) -> Model {
    make_gguf(&root.join("m/Test-MoE-UD-Q4_K_XL.gguf"), &moe_meta("Test MoE 35B"));
    make_gguf(&root.join("m/mmproj-F16.gguf"), &[("general.architecture", text("clip")), ("general.type", text("mmproj"))]);
    let mut models = scan(&[root.to_path_buf()]);
    assert_eq!(models.len(), 1);
    Model { size: 36_000_000_000, ..models.remove(0) }
}

fn all_flags() -> HashSet<String> {
    let special = [
        "--fit", "--fit-ctx", "--fit-target", "--gpu-layers", "--n-cpu-moe", "--override-tensor", "--moe-cache-fit",
        "--mmproj", "--spec-type", "--spec-draft-n-max", "--host", "--api-key-file", "--cors-origins",
    ];
    PARAMS.iter().map(|p| p.flag).filter(|f| !f.is_empty()).chain(special).map(String::from).collect()
}

fn after<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
    args.iter().position(|a| a == flag).map(|i| args[i + 1].as_str())
}

#[test]
fn metadata_after_long_arrays_is_read() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("a.gguf");
    make_gguf(&file, &moe_meta("x"));
    let meta = gguf::read_metadata(&file).unwrap();
    assert_eq!(meta["tokenizer.ggml.tokens"], Meta::Skipped);
    assert_eq!(meta["testmoe.ple.layers"], Meta::List(vec![Meta::Int(1)]));
}

#[test]
fn damaged_files_are_listed_with_a_reason() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("short.gguf"), b"GGUF\x03").unwrap();
    // one key whose length claims exabytes
    let mut huge = b"GGUF\x03\0\0\0\0\0\0\0\0\0\0\0\x01\0\0\0\0\0\0\0".to_vec();
    huge.extend([0xff; 8]);
    fs::write(dir.path().join("huge.gguf"), huge).unwrap();
    let models = scan(&[dir.path().into()]);
    assert_eq!(models.len(), 2);
    assert!(models.iter().all(|m| m.problem.contains("не читается")));
}

#[test]
fn scan_groups_shards_and_skips_helpers() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let m = moe(root);
    assert_eq!((m.name.as_str(), m.quant.as_str(), m.experts, m.has_mtp, m.has_engram), ("Test MoE 35B", "UD-Q4_K_XL", 256, true, true));
    assert_eq!(m.alias(), "test-moe-35b");
    assert_eq!(m.top_p, Some(0.95));
    assert!(m.mmproj.unwrap().ends_with("mmproj-F16.gguf"));

    for n in 1..=2 {
        make_gguf(&root.join(format!("s/Big-Q8_0-0000{n}-of-00002.gguf")), &moe_meta("Big_Name"));
    }
    make_gguf(&root.join("p/Part-Q4_K_M-00002-of-00002.gguf"), &moe_meta("ignored"));
    make_gguf(&root.join(".cache/ghost.gguf"), &moe_meta("ghost"));
    make_gguf(&root.join("MTP/mtp-Big-Q8_0.gguf"), &moe_meta("draft"));
    make_gguf(&root.join("dflash2-Big-Q8_0.gguf"), &moe_meta("draft"));
    make_gguf(&root.join("prepared/trunk40.gguf"), &moe_meta("copy"));
    fs::write(root.join("prepared/trunk40.gguf.prepared.json"), "{}").unwrap();
    let models = scan(&[root.into(), root.join("s")]); // overlapping folders do not duplicate models
    let names: Vec<&str> = models.iter().map(|m| m.name.as_str()).collect();
    assert_eq!(names, ["Big Name", "Part", "Test MoE 35B"]);
    assert!(models[0].path.ends_with("Big-Q8_0-00001-of-00002.gguf") && models[0].problem.is_empty());
    assert!(models[1].problem.contains("1 из 2"));
}

#[test]
fn flags_come_from_the_option_column_only() {
    let expected = ["-h", "--help", "--usage", "-c", "--ctx-size", "-fa", "--flash-attn", "--host"];
    assert_eq!(parse_flags(HELP), expected.map(String::from).into());
}

#[test]
fn integrated_gpus_are_recognised() {
    let integrated = |name: &str| Device { id: "Vulkan0".into(), name: name.into(), total_mib: 1 }.is_integrated();
    for name in ["AMD Radeon RX 9070 XT", "AMD Radeon RX 9070 XT (RADV NAVI48)", "AMD Radeon RX 7900 XTX", "Intel(R) Arc(TM) B580 Graphics", "NVIDIA GeForce RTX 5090"] {
        assert!(!integrated(name), "{name}");
    }
    for name in ["AMD Radeon(TM) Graphics", "AMD Radeon 780M Graphics (RADV PHOENIX)", "AMD Ryzen 7 9800X3D 8-Core Processor (RADV RAPHAEL_MENDOCINO)", "Intel(R) UHD Graphics 770"] {
        assert!(integrated(name), "{name}");
    }
    assert_eq!(best_device(&parse_devices(DEVICES)).unwrap().id, "Vulkan0");
}

#[test]
fn short_version() {
    let short = |v: &str| Build { version: v.into(), ..Default::default() }.short_version();
    assert_eq!(short("1.2.0-dev (build 13710, commit 5090ef288)"), "b13710");
    assert_eq!(short("7100 (abc1234)"), "b7100");
    assert_eq!(short("custom"), "custom");
}

#[test]
fn amd_defaults_for_a_big_moe() {
    let dir = tempfile::tempdir().unwrap();
    let m = moe(dir.path());
    let v = recommend(&m, &parse_devices(DEVICES), PC);
    let line = build_args(&m, &v, &all_flags(), "key.txt").unwrap();
    assert!(line.unknown.is_empty());
    let get = |flag| after(&line.args, flag);
    assert_eq!(get("--device"), Some("Vulkan0"));
    assert_eq!(get("--ubatch-size"), Some("2048"));
    assert_eq!(get("--fit"), Some("on"));
    assert_eq!(get("--override-tensor"), None); // --fit refuses to work with it
    assert_eq!(get("--spec-type"), Some("draft-mtp"));
    assert_eq!(get("--threads"), Some("8"));
    assert_eq!(get("--temp"), Some("1"));
    assert_eq!(get("--host"), Some("127.0.0.1"));
    assert_eq!(get("--api-key-file"), Some("key.txt"));
    assert_eq!((get("--mmproj"), get("--reasoning")), (None, None));
    assert_eq!(recommend(&m, &[], Machine { ram: 32_000_000_000, cores: 8 }).text("load_mode"), "mmap");
}

#[test]
fn lookup_tables_do_not_count_as_video_memory() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("a.gguf");
    make_gguf(&file, &moe_meta("x"));
    assert_eq!(gguf::table_bytes(&file).unwrap(), 0);
    add_tensors(&file, &[("token_embd.weight", 320), ("blk.0.ffn_up_exps.weight", 6400), ("per_layer_token_embd.weight", 960)]);
    assert_eq!(gguf::table_bytes(&file).unwrap(), 960); // the token embedding is the output matrix too
    make_gguf(&file, &moe_meta("x"));
    add_tensors(&file, &[("token_embd.weight", 320), ("output.weight", 320), ("per_layer_token_embd.weight", 960)]);
    assert_eq!(gguf::table_bytes(&file).unwrap(), 1280);
    assert_eq!(scan(&[dir.path().into()])[0].tables, 1280);
}

#[test]
fn placement_follows_what_the_card_must_hold() {
    let dir = tempfile::tempdir().unwrap();
    let base = moe(dir.path());
    let pick = |size: u64, tables: u64| {
        let v = recommend(&Model { size, tables, ..base.clone() }, &parse_devices(DEVICES), PC);
        (v.text("placement").to_string(), v.int("reserve"), v.int("ubatch"))
    };
    // Qwen4-35B-A3B: IQ3_XXS and UD-Q4_K_XL, then a 111 GB model
    assert_eq!(pick(27_058_172_384, 12_537_376_960), ("auto".into(), 512, 512));
    assert_eq!(pick(36_239_364_384, 12_537_376_960), ("cache".into(), 2048, 2048));
    assert_eq!(pick(111_000_000_000, 0), ("auto".into(), 1024, 2048));
}

#[test]
fn manual_placement_vision_and_lan() {
    let dir = tempfile::tempdir().unwrap();
    let m = moe(dir.path());
    let mut v = recommend(&m, &parse_devices(DEVICES), PC);
    v.set("placement", "manual");
    v.set("cpu_moe", 30);
    v.set("vision", true);
    v.set("lan", true);
    v.set("mtp", false);
    let args = build_args(&m, &v, &all_flags(), "k").unwrap().args;
    assert_eq!(after(&args, "--fit"), Some("off"));
    assert_eq!(after(&args, "--n-cpu-moe"), Some("30"));
    assert_eq!(after(&args, "--override-tensor"), Some("per_layer_token_embd=CPU"));
    assert!(after(&args, "--mmproj").unwrap().ends_with("mmproj-F16.gguf"));
    assert_eq!(after(&args, "--host"), Some("0.0.0.0"));
    assert_eq!((after(&args, "--fit-target"), after(&args, "--spec-type")), (None, None));
}

#[test]
fn unknown_options_are_left_out_and_reported() {
    let dir = tempfile::tempdir().unwrap();
    let m = moe(dir.path());
    let mut flags = all_flags();
    flags.remove("--fit-target");
    let line = build_args(&m, &recommend(&m, &[], PC), &flags, "k").unwrap();
    assert_eq!(line.unknown, ["--fit-target"]);
    assert_eq!(after(&line.args, "--fit-target"), None);
}

#[test]
fn every_setting_has_an_acceptable_default() {
    let dir = tempfile::tempdir().unwrap();
    let v = recommend(&moe(dir.path()), &parse_devices(DEVICES), PC);
    assert_eq!(v.0.len(), PARAMS.len());
    for p in PARAMS {
        let value = v.get(p.key).unwrap_or_else(|| panic!("no default for {}", p.key));
        assert_eq!(p.accept(value).as_ref(), Some(value), "{}", p.key);
    }
    let ctx = PARAMS.iter().find(|p| p.key == "ctx").unwrap();
    assert_eq!(ctx.accept(&Value::Int(5)), None);
    assert_eq!(ctx.accept(&Value::Text("x".into())), None);
}

#[test]
fn extra_arguments() {
    let words = split_extra(r#"--slot-save-path "C:\My dir\x"  --top-k 5 --x ''"#).unwrap();
    assert_eq!(words, ["--slot-save-path", r"C:\My dir\x", "--top-k", "5", "--x", ""]);
    assert!(split_extra("--x \"open").is_err());
}

#[test]
fn copied_command_quotes_spaces() {
    let line = shell_line("/my apps/llama-server", &["--alias".into(), "it's".into()]);
    let expected = if cfg!(windows) { "& '/my apps/llama-server' --alias 'it''s'" } else { r"'/my apps/llama-server' --alias 'it'\''s'" };
    assert_eq!(line, expected);
}

#[test]
fn settings_roundtrip_and_key() {
    let dir = tempfile::tempdir().unwrap();
    let mut c = Config::load(dir.path().join("new"));
    assert!(c.first_run);
    let mut own = Values::default();
    own.set("ctx", 4096);
    own.set("temp", 1.0);
    c.settings.models.insert("m".into(), own);
    c.save().unwrap();
    let key = c.api_key().unwrap();
    assert!(key.len() >= 32);
    let again = Config::load(dir.path().join("new"));
    assert!(!again.first_run);
    assert_eq!(again.settings, c.settings);
    assert_eq!(again.api_key().unwrap(), key);
}

#[test]
fn python_settings_are_understood_and_broken_ones_kept_aside() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("settings.json");
    fs::write(&file, r#"{"binary": "b", "model_dirs": ["d"], "key_file": "", "last_model": "m", "shared": {"lan": true, "port": 9000}, "models": {"m": {"temp": 0.7, "alias": "a"}}}"#).unwrap();
    let c = Config::load(dir.path().into());
    assert!(c.settings.shared.on("lan") && c.settings.shared.int("port") == 9000);
    assert_eq!(c.settings.models["m"].get("temp"), Some(&Value::Float(0.7)));

    fs::write(&file, "{oops").unwrap();
    assert!(Config::load(dir.path().into()).settings.models.is_empty());
    assert_eq!(fs::read_to_string(dir.path().join("settings.broken.json")).unwrap(), "{oops");
}

#[test]
fn opencode() {
    let config: serde_json::Value = serde_json::from_str(&opencode_config("http://h:1/v1", "k", "a", "A", 8192)).unwrap();
    assert_eq!(config["model"], "local/a");
    assert_eq!(config["providers"]["local"]["models"]["a"]["limit"]["output"], 4096);
}

/// A folder with Strata, a prepared Qwen4 model and its run config.
fn strata(dir: &Path, model: &Model) -> Strata {
    let (root, configs, prepared) = (dir.join("strata"), dir.join("install"), dir.join("prepared"));
    let python = if cfg!(windows) { "python/python.exe" } else { "python/bin/python3" };
    for file in [root.join("VERSION"), root.join("serve/server.py"), root.join(python)] {
        fs::create_dir_all(file.parent().unwrap()).unwrap();
        fs::write(file, "0.1.96\n").unwrap();
    }
    for file in ["dense.bin", "draft_vocab.bin"] {
        fs::create_dir_all(prepared.join("mtp-rt-blk40")).unwrap();
        fs::write(prepared.join("mtp-rt-blk40").join(file), "").unwrap();
    }
    fs::create_dir_all(&configs).unwrap();
    let config = serde_json::json!({
        "exe": "component:engine", "arch": "qwen4exp_q4_lite", "model_name": "own-name", "gpu": 1, "drafting": "off", "thinking": "on",
        "args": ["--native", prepared.join("trunk40.gguf"), "--ple-gguf", model.id(), "--spec", "2", "--vision", "--kv", "int8", "--max-context", "65536"],
        "args_written": ["x"], "ui_choice": true, "vision": {"exe": "x"},
    });
    fs::write(configs.join("strata-a.json"), config.to_string()).unwrap();
    fs::write(configs.join("strata-b.json"), r#"{"args": ["--native", "other.gguf"]}"#).unwrap();
    fs::write(configs.join("strata-c.json"), "{oops").unwrap();
    Strata::open(&root, &configs).unwrap()
}

#[test]
fn strata_is_recommended_for_a_prepared_moe_that_does_not_fit() {
    let dir = tempfile::tempdir().unwrap();
    let m = moe(dir.path());
    let profile = strata(dir.path(), &m).profile(&m);
    let devices = parse_devices(DEVICES);
    let engine = |size, experts, profile| best_engine(&Model { size, experts, ..m.clone() }, &devices, profile);
    assert_eq!(engine(24_000_000_000, 8, profile.as_ref()), "strata");
    assert_eq!(engine(24_000_000_000, 8, None), "llama");
    assert_eq!(engine(24_000_000_000, 0, profile.as_ref()), "llama");
    assert_eq!(engine(10_000_000_000, 8, profile.as_ref()), "llama");
    let other = Model { path: dir.path().join("other-model.gguf"), ..m.clone() };
    assert!(strata(dir.path(), &m).profile(&other).is_none());
    assert!(Strata::open(&dir.path().join("nothing"), dir.path()).is_none());
}

#[test]
fn strata_gets_the_settings_of_the_window() {
    let dir = tempfile::tempdir().unwrap();
    let m = moe(dir.path());
    let strata = strata(dir.path(), &m);
    let profile = strata.profile(&m).unwrap();
    let mut v = recommend(&m, &parse_devices(DEVICES), PC);
    for_strata(&mut v, Some(&profile));
    v.set("engine", "strata");
    assert_eq!((v.on("mtp"), v.int("mtp_depth"), v.int("reserve")), (true, 3, 2048));
    v.set("ctx", 16384);
    v.set("reasoning", "off");
    v.set("lan", true);
    v.set("alias", "mine");
    let make = |v: &Values| profile.run_config(&strata, &m, v, "secret", Path::new("server.log")).unwrap();
    let args = |c: &serde_json::Value| -> Vec<String> { c["args"].as_array().unwrap().iter().map(|a| a.as_str().unwrap().into()).collect() };

    let config = make(&v);
    let list = args(&config);
    assert_eq!(after(&list, "--max-context"), Some("16384"));
    assert_eq!(after(&list, "--kv-resident"), Some("16384"));
    assert_eq!(after(&list, "--vram-reserve-mib"), Some("2048"));
    assert_eq!(after(&list, "--spec"), Some("3"));
    assert!(!list.contains(&"--vision".into()));
    assert!(config["qwen4_mtp"].as_str().unwrap().ends_with("mtp-rt-blk40"));
    assert_eq!((&config["model_name"], &config["aliases"][0], &config["api_key"]), (&"own-name".into(), &"mine".into(), &"secret".into()));
    assert_eq!((&config["reasoning_effort"], &config["sampling"]["temperature"], &config["gpu"]), (&"none".into(), &1.0.into(), &1.into()));
    for gone in ["args_written", "ui_choice", "vision", "thinking"] {
        assert!(config.get(gone).is_none(), "{gone}");
    }
    let line = strata.server_args(Path::new("run.json"), &v);
    assert_eq!((after(&line, "--config"), after(&line, "--host")), (Some("run.json"), Some("0.0.0.0")));
    assert!(!line.contains(&"secret".into()));

    v.set("mtp", false);
    assert!(make(&v).get("qwen4_mtp").is_none());
    v.set("ctx", m.context + 1);
    assert!(profile.run_config(&strata, &m, &v, "", Path::new("")).is_err());
    assert!(relevant("reserve", &m, &v) && !relevant("ubatch", &m, &v));
}

/// The repository is public.
#[test]
fn no_private_paths_in_sources() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let sources = ["src", "ui"].iter().filter_map(|d| root.join(d).read_dir().ok()).flatten().flatten().map(|e| e.path()).filter(|p| p.extension().is_none_or(|e| e != "png"));
    for file in sources.chain([root.join("README.md")]) {
        let text = fs::read_to_string(&file).unwrap();
        assert!(!text.contains(concat!("192", ".168.")) && !text.contains(concat!("C:\\", "Users\\")), "{file:?}");
    }
}

#[test]
fn the_cache_is_quantized_only_when_the_model_allows_it() {
    let dir = tempfile::tempdir().unwrap();
    let types = |extra: &[(&'static str, Meta)]| {
        let mut meta = moe_meta("Test");
        meta.extend_from_slice(extra);
        make_gguf(&dir.path().join("a.gguf"), &meta);
        let v = recommend(&scan(&[dir.path().to_path_buf()])[0], &[], PC);
        (v.text("kv_type_k").to_string(), v.text("kv_type_v").to_string())
    };
    let is = |k: &str, v: &str| (k.to_string(), v.to_string());
    let sizes = [("testmoe.embedding_length", Meta::Int(64)), ("testmoe.attention.head_count", Meta::Int(8))];
    assert_eq!(types(&sizes), is("f16", "f16")); // heads of 8 values
    assert_eq!(types(&[("testmoe.attention.key_length", Meta::Int(128)), sizes[0].clone(), sizes[1].clone()]), is("q8_0", "f16"));
    assert_eq!(types(&[("testmoe.embedding_length", Meta::Int(4096)), ("testmoe.attention.head_count", Meta::Int(32))]), is("q8_0", "q8_0"));
}
