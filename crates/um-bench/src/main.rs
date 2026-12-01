//! Scenario benchmark runner.
//!
//! ```text
//! um-bench [--scenario NAME[,NAME..]|all] [--runs N] [--quick] [--json PATH] [--list]
//!          [--mark-mode barrier|fenced|unconditional] [--gap PAGES] [--copy rep|atomic]
//! ```
//!
//! Each scenario is run `--runs` times (fresh instance each run). Output: a human summary on
//! stdout and, with `--json`, a schema-versioned JSON report for `cargo xtask compare`.
//!
//! Metric conventions: every metric has a unit and a direction (`lower`, `higher`, or `info`
//! for counters that explain a result but are not judged).

mod scenarios;

use std::collections::BTreeMap;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};
use unifiedmemory::Config;
use unifiedmemory::um_core::bitmap::MarkMode;
use unifiedmemory::um_core::shared_copy::CopyMethod;

pub const SCHEMA_VERSION: u32 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Better {
    Lower,
    Higher,
    Info,
}

impl Better {
    fn as_str(self) -> &'static str {
        match self {
            Better::Lower => "lower",
            Better::Higher => "higher",
            Better::Info => "info",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Metric {
    pub name: String,
    pub value: f64,
    pub unit: &'static str,
    pub better: Better,
}

#[derive(Default)]
pub struct Metrics(pub Vec<Metric>);

impl Metrics {
    pub fn push(&mut self, name: impl Into<String>, value: f64, unit: &'static str, better: Better) {
        self.0.push(Metric { name: name.into(), value, unit, better });
    }

    /// p50 / p99 / max of a nanosecond sample set, in microseconds.
    pub fn latency(&mut self, name: &str, samples: &mut [u64], better: Better) {
        if samples.is_empty() {
            return;
        }
        samples.sort_unstable();
        let pick = |q: f64| samples[((samples.len() - 1) as f64 * q).round() as usize] as f64 / 1e3;
        self.push(format!("{name}_p50_us"), pick(0.50), "us", better);
        self.push(format!("{name}_p99_us"), pick(0.99), "us", better);
        self.push(format!("{name}_max_us"), pick(1.0), "us", Better::Info);
        let mean = samples.iter().sum::<u64>() as f64 / samples.len() as f64 / 1e3;
        self.push(format!("{name}_mean_us"), mean, "us", better);
    }

    /// Library counters (deltas over the measured section).
    pub fn library(&mut self, s: &unifiedmemory::StatsSnapshot, frames: u64) {
        let per = |v: u64| v as f64 / frames.max(1) as f64;
        for (name, v) in s.fields() {
            let (unit, better, val) = if name.ends_with("_ns") {
                // Waiting is what this library exists to remove: judge it.
                let better = if name.starts_with("cpu_wait") || name == "staging_wait_ns" {
                    Better::Lower
                } else {
                    Better::Info
                };
                ("us/frame", better, per(v) / 1e3)
            } else if name.ends_with("_bytes") {
                ("KiB/frame", Better::Info, per(v) / 1024.0)
            } else {
                ("/frame", Better::Info, per(v))
            };
            let name = name.trim_end_matches("_ns").trim_end_matches("_bytes");
            self.push(format!("lib.{name}"), val, unit, better);
        }
    }
}

#[derive(Clone, Debug)]
pub struct Opts {
    pub quick: bool,
    pub mark_mode: Option<MarkMode>,
    pub gap: Option<usize>,
    pub copy: Option<CopyMethod>,
    /// CPU writer threads for multi-writer scenarios.
    pub writers: Option<usize>,
}

impl Opts {
    /// Switch 2 sized guest, committed lazily, with the CLI overrides applied.
    pub fn config(&self) -> Config {
        let mut c = Config::switch2();
        if let Some(m) = self.mark_mode {
            c.mark_mode = Some(m);
        }
        if let Some(g) = self.gap {
            c.upload_gap_pages = g;
        }
        if let Some(m) = self.copy {
            c.copy_method = m;
        }
        c
    }
}

fn usage() -> ! {
    eprintln!(
        "usage: um-bench [--scenario NAME[,NAME..]|all] [--runs N] [--quick] [--json PATH] [--list]\n\
         \x20               [--mark-mode barrier|fenced|unconditional] [--gap PAGES] [--copy rep|atomic] [--writers N]"
    );
    std::process::exit(2)
}

fn main() {
    let mut args = std::env::args().skip(1);
    let mut which = "all".to_string();
    let mut runs = 3usize;
    let mut json_path: Option<String> = None;
    let mut opts = Opts { quick: false, mark_mode: None, gap: None, copy: None, writers: None };
    while let Some(a) = args.next() {
        let mut val = || args.next().unwrap_or_else(|| usage());
        match a.as_str() {
            "--scenario" | "-s" => which = val(),
            "--runs" | "-n" => runs = val().parse().unwrap_or_else(|_| usage()),
            "--quick" | "-q" => opts.quick = true,
            "--json" => json_path = Some(val()),
            "--mark-mode" => {
                opts.mark_mode = Some(match val().as_str() {
                    "barrier" => MarkMode::Barrier,
                    "fenced" => MarkMode::Fenced,
                    "unconditional" => MarkMode::Unconditional,
                    _ => usage(),
                })
            }
            "--writers" => opts.writers = Some(val().parse().unwrap_or_else(|_| usage())),
            "--gap" => opts.gap = Some(val().parse().unwrap_or_else(|_| usage())),
            "--copy" => {
                opts.copy = Some(match val().as_str() {
                    "rep" => CopyMethod::RepMovsb,
                    "atomic" => CopyMethod::AtomicWords,
                    _ => usage(),
                })
            }
            "--list" => {
                for s in scenarios::all() {
                    println!("{:<22} {}", s.name, s.about);
                }
                return;
            }
            _ => usage(),
        }
    }

    let selected: Vec<_> = scenarios::all()
        .into_iter()
        .filter(|s| which == "all" || which.split(',').any(|w| s.name == w || s.name.starts_with(&format!("{w}/"))))
        .collect();
    if selected.is_empty() {
        eprintln!("no scenario matches {which:?}; use --list");
        std::process::exit(2);
    }

    let probe = unifiedmemory::UnifiedMemory::new(
        Config { commit_all: false, ..Config::new(1 << 20) },
        scenarios::device(1 << 20),
    )
    .expect("probe instance");
    let effective_mark_mode = opts.mark_mode.unwrap_or(probe.mark_mode());
    let barrier_kind = probe.barrier_kind();
    drop(probe);

    let mut reports = Vec::new();
    for s in &selected {
        eprint!("{:<22}", s.name);
        let mut run_metrics: Vec<Vec<Metric>> = Vec::new();
        for r in 0..runs {
            let m = (s.run)(&opts);
            eprint!(" run{}", r + 1);
            run_metrics.push(m.0);
        }
        eprintln!();
        reports.push(summarize(s.name, s.params(&opts), run_metrics));
    }

    print_table(&reports);

    if let Some(path) = json_path {
        let doc = json!({
            "schema": SCHEMA_VERSION,
            "created_unix": SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0),
            "git": git_info(),
            "host": host_info(),
            "config": {
                "quick": opts.quick,
                "runs": runs,
                "mark_mode": format!("{effective_mark_mode:?}"),
                "barrier": format!("{barrier_kind:?}"),
                "upload_gap_pages": opts.config().upload_gap_pages,
                "copy_method": format!("{:?}", opts.config().copy_method),
                "guest_bytes": opts.config().guest_size,
                "build": if cfg!(debug_assertions) { "debug" } else { "release" },
            },
            "scenarios": reports,
        });
        if let Some(dir) = std::path::Path::new(&path).parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        std::fs::write(&path, serde_json::to_string_pretty(&doc).unwrap()).expect("write json");
        eprintln!("wrote {path}");
    }
}

fn summarize(name: &str, params: Value, runs: Vec<Vec<Metric>>) -> Value {
    let mut by_name: BTreeMap<String, (Vec<f64>, &'static str, Better)> = BTreeMap::new();
    let mut order = Vec::new();
    for run in &runs {
        for m in run {
            let e = by_name.entry(m.name.clone()).or_insert_with(|| {
                order.push(m.name.clone());
                (Vec::new(), m.unit, m.better)
            });
            e.0.push(m.value);
        }
    }
    let mut summary = serde_json::Map::new();
    for n in &order {
        let (vals, unit, better) = &by_name[n];
        let mut s = vals.clone();
        s.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let median = s[s.len() / 2];
        let (min, max) = (s[0], s[s.len() - 1]);
        let spread = if median.abs() > 1e-12 { (max - min) / median.abs() * 100.0 } else { 0.0 };
        summary.insert(
            n.clone(),
            json!({
                "median": median, "min": min, "max": max, "spread_pct": spread,
                "unit": unit, "better": better.as_str(), "samples": vals,
            }),
        );
    }
    json!({ "name": name, "params": params, "summary": summary })
}

fn print_table(reports: &[Value]) {
    for r in reports {
        println!("\n== {} ==", r["name"].as_str().unwrap());
        let summary = r["summary"].as_object().unwrap();
        for (k, v) in summary {
            let better = v["better"].as_str().unwrap();
            if better == "info" && v["median"].as_f64().unwrap() == 0.0 {
                continue;
            }
            println!(
                "  {:<34} {:>12.3} {:<10} ±{:>5.1}%  {}",
                k,
                v["median"].as_f64().unwrap(),
                v["unit"].as_str().unwrap(),
                v["spread_pct"].as_f64().unwrap(),
                match better {
                    "lower" => "↓",
                    "higher" => "↑",
                    _ => "",
                }
            );
        }
    }
}

fn git_info() -> Value {
    let run = |args: &[&str]| {
        std::process::Command::new("git")
            .args(args)
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
    };
    json!({
        "commit": run(&["rev-parse", "--short", "HEAD"]),
        "dirty": run(&["status", "--porcelain"]).map(|s| !s.is_empty()),
    })
}

fn host_info() -> Value {
    let cpu = std::env::var("PROCESSOR_IDENTIFIER").ok().or_else(|| {
        std::fs::read_to_string("/proc/cpuinfo")
            .ok()?
            .lines()
            .find(|l| l.starts_with("model name"))
            .map(|l| l.split(':').nth(1).unwrap_or("").trim().to_string())
    });
    json!({
        "os": std::env::consts::OS,
        "arch": std::env::consts::ARCH,
        "cpu": cpu,
        "threads": std::thread::available_parallelism().map(|n| n.get()).unwrap_or(0),
    })
}
