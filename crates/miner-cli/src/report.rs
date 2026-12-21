//! Terminal output: a live speed line (with optional Linux AMD GPU telemetry)
//! plus a printed line per improved hit.

use std::io::Write;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use miner_backend::speed::SpeedSummary;
use miner_backend::{Hit, Reporter};
use miner_core::{MineMode, to_checksum_address};

const CLEAR_LINE: &str = "\x1b[2K\r";
const TELEMETRY_INTERVAL: Duration = Duration::from_secs(1);

#[derive(Default)]
struct GpuTelemetry {
    device_dir: Option<PathBuf>,
    hwmon_dir: Option<PathBuf>,
    last_read: Option<Instant>,
    cached: String,
}

impl GpuTelemetry {
    fn discover() -> Self {
        #[cfg(target_os = "linux")]
        {
            let mut best: Option<(u8, PathBuf, PathBuf)> = None;
            if let Ok(entries) = std::fs::read_dir("/sys/class/drm") {
                for entry in entries.flatten() {
                    let name = entry.file_name();
                    let s = name.to_string_lossy();
                    if !s.starts_with("card") || s.contains('-') {
                        continue;
                    }
                    let dev = entry.path().join("device");
                    let hwmon_root = dev.join("hwmon");
                    let Ok(hwmons) = std::fs::read_dir(&hwmon_root) else {
                        continue;
                    };
                    for hm in hwmons.flatten() {
                        let hp = hm.path();
                        // Prefer discrete AMD GPU (has power1_average / junction temp / mem temp)
                        let mut score: u8 = 0;
                        if hp.join("power1_average").exists() {
                            score += 4;
                        }
                        if hp.join("temp2_input").exists() {
                            score += 2;
                        }
                        if hp.join("temp3_input").exists() {
                            score += 1;
                        }
                        if score > 0 && best.as_ref().is_none_or(|b| score > b.0) {
                            best = Some((score, dev.clone(), hp));
                        }
                    }
                }
            }
            if let Some((_, device_dir, hwmon_dir)) = best {
                return Self {
                    device_dir: Some(device_dir),
                    hwmon_dir: Some(hwmon_dir),
                    last_read: None,
                    cached: String::new(),
                };
            }
        }
        Self::default()
    }

    fn read_u64(path: &std::path::Path) -> Option<u64> {
        std::fs::read_to_string(path).ok()?.trim().parse::<u64>().ok()
    }

    fn format_cached(&mut self) -> &str {
        #[cfg(target_os = "linux")]
        {
            let now = Instant::now();
            if self
                .last_read
                .is_some_and(|t| now.duration_since(t) < TELEMETRY_INTERVAL)
            {
                return &self.cached;
            }
            self.last_read = Some(now);
            let (Some(dev), Some(hm)) = (&self.device_dir, &self.hwmon_dir) else {
                self.cached.clear();
                return &self.cached;
            };

            let mut metrics: Vec<String> = Vec::with_capacity(3);
            if let Some(busy) = Self::read_u64(&dev.join("gpu_busy_percent")) {
                metrics.push(format!("{busy}%"));
            }
            if let Some(uw) = Self::read_u64(&hm.join("power1_average"))
                .or_else(|| Self::read_u64(&hm.join("power1_input")))
            {
                metrics.push(format!("{}W", (uw + 500_000) / 1_000_000));
            }
            if let Some(hz) = Self::read_u64(&hm.join("freq1_input")) {
                metrics.push(format!("{}MHz", hz / 1_000_000));
            }

            let mut edge = None;
            let mut junc = None;
            let mut mem = None;
            for idx in 1..=4 {
                let label_path = hm.join(format!("temp{idx}_label"));
                let input_path = hm.join(format!("temp{idx}_input"));
                let (Ok(label), Some(mc)) = (
                    std::fs::read_to_string(label_path),
                    Self::read_u64(&input_path),
                ) else {
                    continue;
                };
                let c = (mc + 500) / 1000;
                match label.trim() {
                    "edge" => edge = Some(c),
                    "junction" => junc = Some(c),
                    "mem" => mem = Some(c),
                    _ => {}
                }
            }
            let mut temps: Vec<String> = Vec::with_capacity(3);
            if let Some(c) = edge {
                temps.push(format!("edge {c}°C"));
            }
            if let Some(c) = junc {
                temps.push(format!("junc {c}°C"));
            }
            if let Some(c) = mem {
                temps.push(format!("mem {c}°C"));
            }

            let mut sections: Vec<String> = Vec::with_capacity(2);
            if !metrics.is_empty() {
                sections.push(metrics.join("  "));
            }
            if !temps.is_empty() {
                sections.push(temps.join("  "));
            }

            if sections.is_empty() {
                self.cached.clear();
            } else {
                self.cached = format!("  |  {}", sections.join("  |  "));
            }
        }
        &self.cached
    }
}

pub struct TerminalReporter {
    mode: MineMode,
    start: Instant,
    quiet: bool,
    /// The exact masks as they were written, indexed by Hit::pattern.
    masks: Vec<String>,
    telemetry: GpuTelemetry,
    pub hits: usize,
    pub unverified: usize,
    /// Matches the result buffers could not keep, across the whole run.
    pub dropped: u64,
}

impl TerminalReporter {
    pub fn new(mode: MineMode, quiet: bool, masks: Vec<String>) -> Self {
        Self {
            mode,
            start: Instant::now(),
            quiet,
            masks,
            telemetry: GpuTelemetry::discover(),
            hits: 0,
            unverified: 0,
            dropped: 0,
        }
    }
}

impl Reporter for TerminalReporter {
    fn on_hit(&mut self, hit: &Hit) {
        self.hits += 1;
        let seconds = self.start.elapsed().as_secs();

        let detail = match self.mode {
            MineMode::Nft => hit
                .magic
                .map(|m| format!("Magic: 0x{}", hex::encode(m)))
                .unwrap_or_default(),
            MineMode::Profanity => hit
                .offset
                .map(|o| match hit.variant {
                    Some(v) => format!("Offset: 0x{}  Variant: {v}", hex::encode(o)),
                    None => format!("Offset: 0x{}", hex::encode(o)),
                })
                .unwrap_or_default(),
            _ => hit
                .salt
                .map(|s| format!("Salt: 0x{}", hex::encode(s)))
                .unwrap_or_default(),
        };

        let flag = if hit.verified {
            String::new()
        } else {
            self.unverified += 1;
            "  [UNVERIFIED: the CPU does not agree this hit follows from its inputs]".to_string()
        };

        let what = match hit.pattern.and_then(|i| self.masks.get(i)) {
            Some(mask) => format!("Mask: {mask:>6}"),
            None => format!("Score: {:>2}", hit.score),
        };

        print!("{CLEAR_LINE}");
        println!(
            "  Time: {seconds:>5}s  {what}  GPU{}  {detail}  Address: {}{flag}",
            hit.device_index,
            to_checksum_address(&hit.address),
        );
        let _ = std::io::stdout().flush();
    }

    fn on_dropped(&mut self, count: u32, device_index: usize) {
        self.dropped += u64::from(count);
        print!("{CLEAR_LINE}");
        println!("         (+{count} more this round on GPU{device_index}, not kept)");
        let _ = std::io::stdout().flush();
    }

    fn on_summary(&mut self, summary: &SpeedSummary) {
        print!("{CLEAR_LINE}");
        println!(
            "Measured: {:.3} MH/s over {:.1}s ({} hashes)",
            summary.rate / 1.0e6,
            summary.elapsed.as_secs_f64(),
            summary.hashes,
        );
        let _ = std::io::stdout().flush();
    }

    fn on_speed(&mut self, total: f64, per_device: &[f64]) {
        if self.quiet {
            return;
        }
        let mut line = format!("{CLEAR_LINE}Speed: {:.1} MH/s", total / 1.0e6);
        if per_device.len() > 1 {
            for (i, speed) in per_device.iter().enumerate() {
                line.push_str(&format!("  GPU{i}: {:.3} MH/s", speed / 1.0e6));
            }
        }
        line.push_str(self.telemetry.format_cached());
        print!("{line}");
        let _ = std::io::stdout().flush();
    }
}
