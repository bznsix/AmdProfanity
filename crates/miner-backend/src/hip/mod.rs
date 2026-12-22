//! Native AMD ROCm HIP compute backend (RDNA 4 / gfx1201 C ± j*G dual-step edition).

use std::ffi::{CStr, c_char, c_int, c_void};
use std::time::Instant;

use miner_core::{ModeConfig, ProfanityConfig};

use crate::profanity::{
    MpPoint, ResultSlot, RoundContext, Ulong4, be_bytes_to_ulong4, check_offset_fields,
    device_seed, offset_scalar, precomp_table,
};
use crate::speed::{DEFAULT_WINDOW, SpeedMeter};
use crate::{
    Backend, BackendError, DeviceInfo, EXACT_CAPACITY, Hit, Job, MAX_SCORE, Progress, Reporter,
    Result, wire,
};

const PIPELINE: usize = 2;
const SLOTS: usize = EXACT_CAPACITY + 1;
const SYM_BITS: u32 = 3;
const SYM_MASK: u32 = (1 << SYM_BITS) - 1;
const STEP_BITS: u32 = 11;
const STEP_MASK: u32 = (1 << STEP_BITS) - 1;
const PACKED_SHIFT: u32 = SYM_BITS + STEP_BITS;

unsafe extern "C" {
    fn hip_get_device_count(out_count: *mut c_int) -> c_int;
    fn hip_get_device_info(
        idx: c_int,
        name_buf: *mut c_char,
        name_len: usize,
        cus: *mut c_int,
        vram: *mut u64,
    ) -> c_int;
    fn hip_profanity_create(
        device_idx: c_int,
        requested_half_width: u32,
        requested_threads: u32,
        precomp_ptr: *const c_void,
        precomp_bytes: usize,
        out_half_width: *mut u32,
        out_num_threads: *mut u32,
    ) -> *mut c_void;
    fn hip_profanity_init(
        ctx: *mut c_void,
        seed: *const u64,
        seed_x: *const u64,
        seed_y: *const u64,
        block_size: u32,
    ) -> c_int;
    fn hip_profanity_upload_patterns(
        ctx: *mut c_void,
        patterns_ptr: *const c_void,
        count: u32,
    ) -> c_int;
    fn hip_profanity_launch_round(
        ctx: *mut c_void,
        slot: c_int,
        score_max: u32,
        contract: u32,
        mode_ptr: *const c_void,
        pattern_count: u32,
        exact_capacity: u32,
        is_exact: u32,
        keep_all: u32,
        block_size: u32,
    ) -> c_int;
    fn hip_profanity_wait_slot(
        ctx: *mut c_void,
        slot: c_int,
        out_results: *mut c_void,
        out_exact_count: *mut u32,
    ) -> c_int;
    fn hip_profanity_destroy(ctx: *mut c_void);
}

struct HipCtx(*mut c_void);

impl Drop for HipCtx {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: self.0 was returned by hip_profanity_create and is only freed once here.
            unsafe { hip_profanity_destroy(self.0) };
        }
    }
}

fn add_u64_to_ulong4(seed: &Ulong4, delta: u64) -> Ulong4 {
    let mut lanes = seed.0;
    let mut carry = u128::from(delta);
    for lane in &mut lanes {
        let sum = u128::from(*lane) + (carry & 0xFFFF_FFFF_FFFF_FFFF);
        *lane = sum as u64;
        carry = (carry >> 64) + (sum >> 64);
    }
    Ulong4(lanes)
}

pub struct HipBackend {
    infos: Vec<DeviceInfo>,
}

impl HipBackend {
    pub fn new(skip: &[usize]) -> Result<Self> {
        let mut count: c_int = 0;
        // SAFETY: count is a valid mutable pointer.
        let rc = unsafe { hip_get_device_count(&mut count) };
        if rc != 0 {
            return Err(BackendError::Other(format!(
                "hipGetDeviceCount failed (code {rc})"
            )));
        }
        if count <= 0 {
            return Err(BackendError::NoDevices("hip"));
        }

        let mut infos = Vec::new();
        for idx in 0..(count as usize) {
            if skip.contains(&idx) {
                continue;
            }
            let mut buf = [0u8; 256];
            let mut cus: c_int = 0;
            let mut vram: u64 = 0;
            // SAFETY: pointers are valid stack buffers.
            let rc = unsafe {
                hip_get_device_info(
                    idx as c_int,
                    buf.as_mut_ptr().cast::<c_char>(),
                    buf.len(),
                    &mut cus,
                    &mut vram,
                )
            };
            if rc != 0 {
                return Err(BackendError::Other(format!(
                    "hipGetDeviceProperties({idx}) failed (code {rc})"
                )));
            }
            // SAFETY: hip_get_device_info NUL-terminates buf via snprintf.
            let name = unsafe { CStr::from_ptr(buf.as_ptr().cast::<c_char>()) }
                .to_string_lossy()
                .into_owned();
            infos.push(DeviceInfo {
                index: idx,
                name,
                compute_units: cus.max(0) as u32,
                global_memory: vram,
                driver: Some("ROCm HIP".to_string()),
            });
        }

        if infos.is_empty() {
            return Err(BackendError::NoDevices("hip"));
        }
        Ok(Self { infos })
    }

    fn run_profanity(
        &self,
        cfg: &ProfanityConfig,
        job: &Job,
        reporter: &mut dyn Reporter,
        should_stop: &(dyn Fn() -> bool + Sync),
    ) -> Result<()> {
        let dev = &self.infos[0];
        let precomp = precomp_table();

        let mut half_width: u32 = 0;
        let mut num_threads: u32 = 0;
        // SAFETY: precomp is a valid contiguous slice of MpPoint.
        let raw = unsafe {
            hip_profanity_create(
                dev.index as c_int,
                job.tuning.inverse_size as u32,
                job.tuning.inverse_multiple as u32,
                precomp.as_ptr().cast::<c_void>(),
                precomp.len() * size_of::<MpPoint>(),
                &mut half_width,
                &mut num_threads,
            )
        };
        if raw.is_null() {
            return Err(BackendError::Other(format!(
                "hip_profanity_create failed for device {}",
                dev.index
            )));
        }
        let ctx = HipCtx(raw);

        // `gid` occupies [0, num_threads), well below 2^32 device slot boundary.
        check_offset_fields(num_threads as usize, &self.infos)?;

        let mode = wire::Mode::from(&job.score);
        let contract = u32::from(cfg.contract);
        let is_exact = u32::from(job.is_exact());
        let keep_all = u32::from(job.min_score.is_some());
        let fast_6way = is_exact == 0 && contract == 0 && mode.function == 3;
        let round_hashes = (if fast_6way { 6u64 } else { 1u64 })
            * 2u64
            * u64::from(half_width)
            * u64::from(num_threads);
        let round_stride = 2u64 * u64::from(half_width) + 1u64;

        let seed = device_seed(dev.index);
        // Initial center for pass 0 is at `seed + half_width + (gid << 192)`.
        let seed_center0 = add_u64_to_ulong4(&seed, u64::from(half_width));
        let (seed_x_bytes, seed_y_bytes) = cfg.seed_public_key.to_bytes();
        let seed_x = be_bytes_to_ulong4(&seed_x_bytes);
        let seed_y = be_bytes_to_ulong4(&seed_y_bytes);

        let block_size = job.tuning.work_size as u32;
        // SAFETY: pointers point to [u64; 4] arrays.
        let rc = unsafe {
            hip_profanity_init(
                ctx.0,
                seed_center0.0.as_ptr(),
                seed_x.0.as_ptr(),
                seed_y.0.as_ptr(),
                block_size,
            )
        };
        if rc != 0 {
            return Err(BackendError::Other(format!(
                "hip_profanity_init failed (code {rc})"
            )));
        }

        let patterns = wire::patterns(job.exact.as_deref());
        if job.is_exact() {
            // SAFETY: patterns is a valid slice of wire::Pattern.
            let rc = unsafe {
                hip_profanity_upload_patterns(
                    ctx.0,
                    patterns.as_ptr().cast::<c_void>(),
                    patterns.len() as u32,
                )
            };
            if rc != 0 {
                return Err(BackendError::Other(format!(
                    "hip_profanity_upload_patterns failed (code {rc})"
                )));
            }
        }

        let start = Instant::now();
        let mut meter = SpeedMeter::new(DEFAULT_WINDOW, job.tuning.warmup);
        let mut hashes: u64 = 0;
        let mut best: u64 = job.min_score.map_or(0, |m| u64::from(m.saturating_sub(1)));
        let mut in_flight: Option<(usize, u64)> = None;
        let mut slot_buf = vec![ResultSlot::default(); SLOTS];

        let mut retire = |slot: usize,
                          done: u64,
                          best: &mut u64,
                          reporter: &mut dyn Reporter|
         -> Result<()> {
            let mut exact_count: u32 = 0;
            // SAFETY: slot_buf has SLOTS elements of ResultSlot, matching RESULT_SLOTS in C++.
            let rc = unsafe {
                hip_profanity_wait_slot(
                    ctx.0,
                    slot as c_int,
                    slot_buf.as_mut_ptr().cast::<c_void>(),
                    &mut exact_count,
                )
            };
            if rc != 0 {
                return Err(BackendError::Other(format!(
                    "hip_profanity_wait_slot failed (code {rc})"
                )));
            }

            let found = if job.is_exact() {
                let stored = (exact_count as usize).min(EXACT_CAPACITY);
                let mut items = Vec::with_capacity(stored + 1);
                for s in 1..=stored {
                    let mut single = [ResultSlot::default(); 2];
                    let packed = slot_buf[s].found_id;
                    let gid = packed >> PACKED_SHIFT;
                    let step_idx = u64::from((packed >> SYM_BITS) & STEP_MASK);
                    single[1] = slot_buf[s];
                    single[1].found_id = gid;
                    let context = RoundContext {
                        cfg,
                        job,
                        device_index: dev.index,
                        seed: &seed,
                        round: done * round_stride + step_idx,
                    };
                    items.extend(context.drain_exact(&single, 1));
                }
                if let Some(dropped) = exact_count
                    .checked_sub(stored as u32)
                    .filter(|&d| d > 0)
                {
                    items.push(Progress::Dropped {
                        count: dropped,
                        device_index: dev.index,
                    });
                }
                items
            } else if let Some(min_score) = job.min_score {
                let stored = (exact_count as usize).min(EXACT_CAPACITY);
                let mut items = Vec::with_capacity(stored + 1);
                for s in 1..=stored {
                    let packed = slot_buf[s].found_id;
                    let gid = packed >> PACKED_SHIFT;
                    let step_idx = u64::from((packed >> SYM_BITS) & STEP_MASK);
                    let variant = (packed & SYM_MASK) as u8;
                    let reported_score = slot_buf[s].found;
                    let address = slot_buf[s].found_hash;
                    let offset = offset_scalar(&seed, done * round_stride + step_idx, gid);
                    let verified = if !job.verify {
                        true
                    } else {
                        let addr_ok = if fast_6way {
                            miner_core::secp256k1::address_for_offset_variant(
                                &cfg.seed_public_key,
                                &offset,
                                variant,
                            ) == Some(address)
                        } else {
                            cfg.address_for_offset(&offset) == Some(address)
                        };
                        let score_ok = miner_core::score(&job.score, &address) == reported_score
                            && reported_score >= min_score;
                        addr_ok && score_ok
                    };
                    items.push(Progress::Hit(Hit {
                        score: reported_score,
                        address,
                        salt: None,
                        magic: None,
                        offset: Some(offset),
                        variant: fast_6way.then_some(variant),
                        pattern: None,
                        device_index: dev.index,
                        verified,
                    }));
                }
                if let Some(dropped) = exact_count.checked_sub(stored as u32).filter(|&d| d > 0) {
                    items.push(Progress::Dropped {
                        count: dropped,
                        device_index: dev.index,
                    });
                }
                items
            } else {
                let mut top_step = 0u64;
                let mut top_variant = 0u8;
                for score in (1..=MAX_SCORE).rev() {
                    if slot_buf[score].found == 0 {
                        continue;
                    }
                    if score as u64 <= *best {
                        break;
                    }
                    let packed = slot_buf[score].found_id;
                    slot_buf[score].found_id = packed >> PACKED_SHIFT;
                    top_step = u64::from((packed >> SYM_BITS) & STEP_MASK);
                    top_variant = (packed & SYM_MASK) as u8;
                    break;
                }
                let context = RoundContext {
                    cfg,
                    job,
                    device_index: dev.index,
                    seed: &seed,
                    round: done * round_stride + top_step,
                };
                let res = if fast_6way {
                    context.take_best_with_variant(&slot_buf, *best, top_variant)
                } else {
                    context.take_best(&slot_buf, *best)
                };
                match res {
                    Some((bar, hit)) => {
                        *best = u64::from(bar);
                        vec![Progress::Hit(hit)]
                    }
                    None => Vec::new(),
                }
            };

            for progress in found {
                progress.report(reporter);
            }
            Ok(())
        };

        for passes in 0u64.. {
            if should_stop() || job.expired(start) {
                break;
            }
            let slot = (passes as usize) % PIPELINE;

            // SAFETY: mode is a valid wire::Mode struct.
            let rc = unsafe {
                hip_profanity_launch_round(
                    ctx.0,
                    slot as c_int,
                    best as u32,
                    contract,
                    (&raw const mode).cast::<c_void>(),
                    patterns.len() as u32,
                    EXACT_CAPACITY as u32,
                    is_exact,
                    keep_all,
                    block_size,
                )
            };
            if rc != 0 {
                return Err(BackendError::Other(format!(
                    "hip_profanity_launch_round failed (code {rc})"
                )));
            }

            if let Some((prev_slot, done)) = in_flight.replace((slot, passes)) {
                retire(prev_slot, done, &mut best, reporter)?;
                hashes += round_hashes;
                meter.sample(hashes);
                let rate = meter.rate();
                reporter.on_speed(rate, &[rate]);
            }
        }

        if let Some((last_slot, done)) = in_flight.take() {
            retire(last_slot, done, &mut best, reporter)?;
            hashes += round_hashes;
            meter.sample(hashes);
        }

        if let Some(summary) = meter.summary() {
            reporter.on_summary(&summary);
        }
        Ok(())
    }
}

impl Backend for HipBackend {
    fn name(&self) -> &'static str {
        "hip"
    }

    fn devices(&self) -> &[DeviceInfo] {
        &self.infos
    }

    fn run(
        &mut self,
        job: &Job,
        reporter: &mut dyn Reporter,
        should_stop: &(dyn Fn() -> bool + Sync),
    ) -> Result<()> {
        match &job.mode {
            ModeConfig::Profanity(cfg) => self.run_profanity(cfg, job, reporter, should_stop),
            other => Err(BackendError::Unsupported("hip", other.mode().as_str())),
        }
    }
}
