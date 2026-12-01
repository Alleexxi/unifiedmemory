#![allow(clippy::type_complexity, clippy::print_literal)]
//! Developer workflows. Run as `cargo xtask <command>`.
//!
//! ```text
//! bench   [--save NAME] [--runs N] [--quick] [-- <um-bench args>]   scenario benches → bench-results/NAME.json
//! compare A B [--threshold PCT] [--all]                                diff two bench results (names or paths)
//! flame   SCENARIO [--quick] [--top N] [--rate HZ]                     samply profile + text hot-spot report
//! report  PROFILE.json [--top N]                                       text hot-spot report of a saved profile
//! micro   [FILTER]                                                     criterion micro benches
//! ci                                                                   fmt --check, clippy -D warnings, tests
//! ```

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use serde_json::Value;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_path_buf()
}

fn exe(name: &str) -> String {
    if cfg!(windows) { format!("{name}.exe") } else { name.to_string() }
}

fn run(cmd: &mut Command) -> bool {
    eprintln!("$ {cmd:?}");
    cmd.current_dir(root()).status().map(|s| s.success()).unwrap_or(false)
}

fn cargo() -> Command {
    Command::new(std::env::var("CARGO").unwrap_or_else(|_| "cargo".into()))
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let ok = match args.first().map(String::as_str) {
        Some("bench") => bench(&args[1..]),
        Some("compare") => compare(&args[1..]),
        Some("flame") => flame(&args[1..]),
        Some("report") => report_cmd(&args[1..]),
        Some("micro") => run(cargo().args(["bench", "--workspace", "--benches", "--"]).args(&args[1..])),
        Some("ci") => ci(),
        _ => {
            eprintln!(
                "{}",
                include_str!("main.rs")
                    .lines()
                    .skip_while(|l| !l.starts_with("//!"))
                    .take_while(|l| l.starts_with("//!"))
                    .map(|l| l.trim_start_matches("//!").trim_start_matches(' '))
                    .collect::<Vec<_>>()
                    .join("\n")
            );
            false
        }
    };
    if ok { ExitCode::SUCCESS } else { ExitCode::FAILURE }
}

fn flag(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1).cloned())
}

fn has(args: &[String], name: &str) -> bool {
    args.iter().any(|a| a == name)
}

// ---------------------------------------------------------------------------------------------

fn bench(args: &[String]) -> bool {
    let (ours, passthrough) = match args.iter().position(|a| a == "--") {
        Some(i) => (&args[..i], &args[i + 1..]),
        None => (args, &[][..]),
    };
    let name = flag(ours, "--save").unwrap_or_else(|| {
        let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs();
        format!("run-{t}")
    });
    if !run(cargo().args(["build", "--release", "-p", "um-bench"])) {
        return false;
    }
    let out = root().join("bench-results").join(format!("{name}.json"));
    let mut cmd = Command::new(root().join("target/release").join(exe("um-bench")));
    cmd.arg("--json").arg(&out).arg("--runs").arg(flag(ours, "--runs").unwrap_or_else(|| "3".into()));
    if has(ours, "--quick") {
        cmd.arg("--quick");
    }
    cmd.args(passthrough);
    if !run(&mut cmd) {
        return false;
    }
    eprintln!("\nsaved {}  (compare with: cargo xtask compare <baseline> {name})", out.display());
    true
}

fn load_result(name: &str) -> Option<Value> {
    let p = if Path::new(name).exists() {
        PathBuf::from(name)
    } else {
        root().join("bench-results").join(format!("{name}.json"))
    };
    let text = std::fs::read_to_string(&p).map_err(|e| eprintln!("cannot read {}: {e}", p.display())).ok()?;
    serde_json::from_str(&text).map_err(|e| eprintln!("bad json {}: {e}", p.display())).ok()
}

/// Compares medians metric by metric. A change is flagged only if it exceeds both the
/// threshold and the run-to-run spread observed in either result (noise).
fn compare(args: &[String]) -> bool {
    let (Some(a), Some(b)) = (args.first(), args.get(1)) else {
        eprintln!("usage: cargo xtask compare BASE NEW [--threshold PCT] [--all]");
        return false;
    };
    let threshold: f64 = flag(args, "--threshold").and_then(|t| t.parse().ok()).unwrap_or(5.0);
    let show_all = has(args, "--all");
    let (Some(ra), Some(rb)) = (load_result(a), load_result(b)) else { return false };
    for (label, r) in [("base", &ra), ("new ", &rb)] {
        eprintln!(
            "{label}: commit {} dirty={} mark={} runs={} quick={}",
            r["git"]["commit"], r["git"]["dirty"], r["config"]["mark_mode"], r["config"]["runs"], r["config"]["quick"]
        );
    }
    for key in ["quick", "mark_mode", "copy_method", "upload_gap_pages", "guest_bytes", "build"] {
        if ra["config"][key] != rb["config"][key] {
            eprintln!(
                "WARNING: config.{key} differs ({} vs {}) - results are not comparable",
                ra["config"][key], rb["config"][key]
            );
        }
    }
    if ra["host"] != rb["host"] {
        eprintln!("WARNING: different hosts - results are not comparable");
    }
    let index = |r: &Value| -> HashMap<String, Value> {
        r["scenarios"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|s| (s["name"].as_str().unwrap_or("").to_string(), s.clone()))
            .collect()
    };
    let (ia, ib) = (index(&ra), index(&rb));
    let mut rows = Vec::new();
    for (name, sb) in &ib {
        let Some(sa) = ia.get(name) else { continue };
        let (Some(ma), Some(mb)) = (sa["summary"].as_object(), sb["summary"].as_object()) else { continue };
        for (metric, vb) in mb {
            let Some(va) = ma.get(metric) else { continue };
            let better = vb["better"].as_str().unwrap_or("info");
            let (x, y) = (va["median"].as_f64().unwrap_or(0.0), vb["median"].as_f64().unwrap_or(0.0));
            if x.abs() < 1e-9 && y.abs() < 1e-9 {
                continue;
            }
            let delta = if x.abs() > 1e-9 { (y - x) / x.abs() * 100.0 } else { 100.0 };
            let noise = va["spread_pct"].as_f64().unwrap_or(0.0).max(vb["spread_pct"].as_f64().unwrap_or(0.0));
            let significant = delta.abs() > threshold && delta.abs() > noise;
            let verdict = match (better, significant) {
                (_, false) => "",
                ("lower", true) if delta > 0.0 => "REGRESSION",
                ("higher", true) if delta < 0.0 => "REGRESSION",
                ("lower" | "higher", true) => "improved",
                _ => "changed",
            };
            // Signed "badness": positive = worse.
            let badness = match better {
                "lower" => delta,
                "higher" => -delta,
                _ => 0.0,
            };
            rows.push((
                name.clone(),
                metric.clone(),
                x,
                y,
                delta,
                noise,
                vb["unit"].as_str().unwrap_or("").to_string(),
                verdict,
                badness,
            ));
        }
    }
    rows.sort_by(|a, b| b.8.partial_cmp(&a.8).unwrap().then(a.0.cmp(&b.0)));
    println!(
        "{:<20} {:<32} {:>12} {:>12} {:>9} {:>7}  {}",
        "scenario", "metric", "base", "new", "delta", "noise", "verdict"
    );
    let mut regressions = 0;
    for (s, m, x, y, d, n, unit, verdict, _) in &rows {
        if !show_all && verdict.is_empty() {
            continue;
        }
        if *verdict == "REGRESSION" {
            regressions += 1;
        }
        println!("{s:<20} {m:<32} {x:>12.3} {y:>12.3} {d:>+8.1}% {n:>6.1}%  {verdict} {unit}");
    }
    println!(
        "\n{} metrics compared, {} significant changes, {regressions} regressions (threshold {threshold}%, noise-aware)",
        rows.len(),
        rows.iter().filter(|r| !r.7.is_empty()).count()
    );
    true
}

// ---------------------------------------------------------------------------------------------

fn flame(args: &[String]) -> bool {
    let Some(scenario) = args.first().filter(|a| !a.starts_with("--")) else {
        eprintln!("usage: cargo xtask flame SCENARIO [--quick] [--top N] [--rate HZ]");
        return false;
    };
    // Separate target dir: on Windows we embed the absolute PDB path (Rust's default
    // /PDBALTPATH:%_PDB% stores only the file name, which profilers cannot resolve).
    let tdir = root().join("target").join("flame");
    let mut build = cargo();
    build.args(["build", "--profile", "profiling", "-p", "um-bench", "--target-dir"]).arg(&tdir);
    if cfg!(windows) {
        let pdb = tdir.join("profiling").join("um_bench.pdb");
        build.env("RUSTFLAGS", format!("-Clink-arg=/PDBALTPATH:{}", pdb.display()));
    }
    if !run(&mut build) {
        return false;
    }
    let dir = root().join("profiles");
    let _ = std::fs::create_dir_all(&dir);
    let file = dir.join(format!("{}.json", scenario.replace('/', "_")));
    let mut cmd = Command::new("samply");
    // Rust/MSVC embeds only the PDB file name, so point samply at the build dir.
    cmd.args(["record", "--save-only", "--unstable-presymbolicate", "--rate"])
        .arg(flag(args, "--rate").unwrap_or_else(|| "4000".into()))
        .arg("-o")
        .arg(&file)
        .arg("--")
        .arg(tdir.join("profiling").join(exe("um-bench")))
        .args(["--scenario", scenario, "--runs", "1"]);
    if has(args, "--quick") {
        cmd.arg("--quick");
    }
    if !run(&mut cmd) {
        eprintln!("samply failed (install: cargo install samply)");
        return false;
    }
    let top = flag(args, "--top").and_then(|t| t.parse().ok()).unwrap_or(25);
    report(&file, top);
    eprintln!("\ninteractive flame graph: samply load {}", file.display());
    true
}

fn report_cmd(args: &[String]) -> bool {
    let Some(p) = args.first() else {
        eprintln!("usage: cargo xtask report PROFILE.json [--top N]");
        return false;
    };
    report(Path::new(p), flag(args, "--top").and_then(|t| t.parse().ok()).unwrap_or(25))
}

/// Symbolized self/inclusive sample counts per thread group, from a samply profile and its
/// `.syms.json` sidecar. Thread groups: named threads by name, unnamed ones merged.
fn report(profile: &Path, top: usize) -> bool {
    let Ok(text) = std::fs::read_to_string(profile) else {
        eprintln!("cannot read {}", profile.display());
        return false;
    };
    let p: Value = serde_json::from_str(&text).expect("profile json");
    let syms_path = profile.with_extension("syms.json");
    let syms: Value =
        std::fs::read_to_string(&syms_path).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or(Value::Null);
    // debug_name -> sorted [(rva, size, name)]
    let strings: Vec<&str> = syms["string_table"].as_array().into_iter().flatten().filter_map(Value::as_str).collect();
    let mut tables: HashMap<String, Vec<(u64, u64, &str)>> = HashMap::new();
    for lib in syms["data"].as_array().into_iter().flatten() {
        let mut t: Vec<(u64, u64, &str)> = lib["symbol_table"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|e| {
                (
                    e["rva"].as_u64().unwrap_or(0),
                    e["size"].as_u64().unwrap_or(0),
                    strings.get(e["symbol"].as_u64().unwrap_or(0) as usize).copied().unwrap_or("?"),
                )
            })
            .collect();
        t.sort_by_key(|e| e.0);
        tables.insert(lib["debug_name"].as_str().unwrap_or("").to_string(), t);
    }
    let libs = p["libs"].as_array().cloned().unwrap_or_default();

    let mut groups: Vec<(String, HashMap<String, u64>, HashMap<String, u64>, u64)> = Vec::new();
    for th in p["threads"].as_array().into_iter().flatten() {
        let samples = th["samples"]["stack"].as_array().cloned().unwrap_or_default();
        if samples.is_empty() {
            continue;
        }
        let name = th["name"].as_str().unwrap_or("?");
        let group = if name.starts_with("Thread <") { "unnamed threads".to_string() } else { name.to_string() };
        let st_prefix = th["stackTable"]["prefix"].as_array().cloned().unwrap_or_default();
        let st_frame = th["stackTable"]["frame"].as_array().cloned().unwrap_or_default();
        let fr_addr = th["frameTable"]["address"].as_array().cloned().unwrap_or_default();
        let fr_func = th["frameTable"]["func"].as_array().cloned().unwrap_or_default();
        let fn_res = th["funcTable"]["resource"].as_array().cloned().unwrap_or_default();
        let res_lib = th["resourceTable"]["lib"].as_array().cloned().unwrap_or_default();
        let strs = th["stringArray"].as_array().cloned().unwrap_or_default();
        let fn_name = th["funcTable"]["name"].as_array().cloned().unwrap_or_default();
        let symbolize = |frame: usize| -> String {
            let func = fr_func[frame].as_u64().unwrap_or(0) as usize;
            let addr = fr_addr[frame].as_i64().unwrap_or(-1);
            let res = fn_res.get(func).and_then(Value::as_i64).unwrap_or(-1);
            if res >= 0 && addr >= 0 {
                let lib = res_lib[res as usize].as_u64().unwrap_or(0) as usize;
                let dbg = libs.get(lib).and_then(|l| l["debugName"].as_str()).unwrap_or("");
                let short = libs.get(lib).and_then(|l| l["name"].as_str()).unwrap_or("?");
                if let Some(t) = tables.get(dbg) {
                    let a = addr as u64;
                    let i = t.partition_point(|e| e.0 <= a);
                    if i > 0 && a < t[i - 1].0 + t[i - 1].1.max(1) {
                        return format!("{} [{short}]", clean(t[i - 1].2));
                    }
                }
                return format!("{short}+{addr:#x}");
            }
            strs.get(fn_name.get(func).and_then(Value::as_u64).unwrap_or(0) as usize)
                .and_then(Value::as_str)
                .unwrap_or("?")
                .to_string()
        };
        let mut cache: HashMap<usize, String> = HashMap::new();
        let gi = match groups.iter().position(|g| g.0 == group) {
            Some(i) => i,
            None => {
                groups.push((group.clone(), HashMap::new(), HashMap::new(), 0));
                groups.len() - 1
            }
        };
        for s in &samples {
            let Some(mut stack) = s.as_u64().map(|x| x as usize) else { continue };
            let g = &mut groups[gi];
            g.3 += 1;
            let mut seen: Vec<String> = Vec::new();
            let mut leaf = true;
            loop {
                let frame = st_frame[stack].as_u64().unwrap_or(0) as usize;
                let n = cache.entry(frame).or_insert_with(|| symbolize(frame)).clone();
                if leaf {
                    *g.1.entry(n.clone()).or_default() += 1;
                    leaf = false;
                }
                if !seen.contains(&n) {
                    *g.2.entry(n.clone()).or_default() += 1;
                    seen.push(n);
                }
                match st_prefix[stack].as_u64() {
                    Some(prev) => stack = prev as usize,
                    None => break,
                }
            }
        }
    }
    groups.sort_by_key(|g| std::cmp::Reverse(g.3));
    for (name, selfc, incl, total) in &groups {
        if *total < 20 {
            continue;
        }
        println!("\n=== thread group: {name}  ({total} samples) ===");
        let mut s: Vec<_> = selfc.iter().collect();
        s.sort_by(|a, b| b.1.cmp(a.1));
        let mut i: Vec<_> = incl.iter().filter(|(k, _)| !is_boring(k)).collect();
        i.sort_by(|a, b| b.1.cmp(a.1));
        println!("  {:<6} {:<70}   {:<6} inclusive", "self%", "function", "incl%");
        for row in 0..top {
            let l = s
                .get(row)
                .map(|(k, v)| format!("{:>5.1}  {:<70}", **v as f64 * 100.0 / *total as f64, trunc(k, 70)))
                .unwrap_or_else(|| " ".repeat(77));
            let r = i
                .get(row)
                .map(|(k, v)| format!("{:>5.1}  {}", **v as f64 * 100.0 / *total as f64, trunc(k, 70)))
                .unwrap_or_default();
            if l.trim().is_empty() && r.is_empty() {
                break;
            }
            println!("  {l}   {r}");
        }
    }
    true
}

fn is_boring(name: &str) -> bool {
    [
        "RtlUserThreadStart",
        "BaseThreadInitThunk",
        "std::sys::",
        "std::rt::",
        "core::ops::function",
        "__scrt_common_main",
        "main [",
        "std::thread::",
        "invoke_main",
    ]
    .iter()
    .any(|b| name.contains(b))
}

/// Strips Rust hash suffixes and generic noise from demangled names.
fn clean(s: &str) -> String {
    let s = match s.rfind("::h") {
        Some(i) if s.len() - i == 19 => &s[..i],
        _ => s,
    };
    s.replace("unifiedmemory::", "um::")
        .replace("um_device::mock::", "mock::")
        .replace("<um_device::mock::MockDevice>", "")
}

fn trunc(s: &str, n: usize) -> String {
    if s.chars().count() <= n { s.to_string() } else { format!("{}…", s.chars().take(n - 1).collect::<String>()) }
}

// ---------------------------------------------------------------------------------------------

fn ci() -> bool {
    run(cargo().args(["fmt", "--all", "--check"]))
        && run(cargo().args(["clippy", "--workspace", "--all-targets", "--", "-D", "warnings"]))
        && run(cargo().args(["test", "--workspace"]))
        && run(cargo().args(["test", "--release", "-p", "unifiedmemory", "--test", "concurrency"]))
}
