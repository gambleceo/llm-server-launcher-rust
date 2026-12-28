//! Load of the graphics card, processor, memory and disks, measured the way Task Manager does it.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, Thread};
use std::time::{Duration, Instant};

use sysinfo::{CpuRefreshKind, System};

use crate::llama::Device;

/// One measurement a second, one minute on the graph.
pub const PERIOD: Duration = Duration::from_secs(1);
pub const HISTORY: usize = 60;

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Gpu {
    pub name: String,
    /// Percent, of the busiest engine.
    pub load: Option<f64>,
    pub used: u64,
    pub total: u64,
    /// System RAM the card borrows. It grows when the model does not fit into video memory.
    pub shared: Option<u64>,
    pub celsius: Option<f64>,
}

impl Gpu {
    fn is_integrated(&self) -> bool {
        Device { id: String::new(), name: self.name.clone(), total_mib: 0 }.is_integrated()
    }
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Disk {
    /// "0 C: E:" on Windows, "nvme0n1" on Linux.
    pub name: String,
    /// Percent of the time the disk was busy.
    pub active: f64,
    /// Bytes per second.
    pub read: f64,
    pub write: f64,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Sample {
    pub cpu_name: String,
    pub cpu: f64,
    pub mhz: u64,
    pub ram_used: u64,
    pub ram_total: u64,
    pub gpus: Vec<Gpu>,
    pub disks: Vec<Disk>,
}

pub struct Sampler {
    system: System,
    platform: platform::Platform,
}

impl Sampler {
    /// Loads are measured between two calls, so the first sample makes sense about a second later.
    pub fn new() -> Option<Self> {
        let mut system = System::new().ok()?;
        system.refresh_cpu_all();
        Some(Sampler { system, platform: platform::Platform::new() })
    }

    pub fn sample(&mut self) -> Sample {
        self.system.refresh_cpu_specifics(CpuRefreshKind::nothing().with_usage().with_frequency());
        self.system.refresh_memory();
        let cpus = self.system.cpus();
        let mut sample = Sample {
            cpu_name: cpus.first().map_or(String::new(), |c| c.brand().trim().into()),
            cpu: f64::from(self.system.global_cpu_usage()).clamp(0.0, 100.0),
            mhz: cpus.iter().map(|c| c.frequency()).max().unwrap_or(0),
            ram_used: self.system.used_memory(),
            ram_total: self.system.total_memory(),
            ..Default::default()
        };
        self.platform.measure(&mut sample);
        // the processor's own graphics only matter when there is no real card
        if sample.gpus.iter().any(|g| !g.is_integrated()) {
            sample.gpus.retain(|g| !g.is_integrated());
        }
        sample.gpus.sort_by_key(|g| std::cmp::Reverse(g.total));
        sample
    }
}

/// Measures in the background, but only while someone needs it.
pub struct Monitor {
    wanted: Arc<AtomicBool>,
    thread: Thread,
}

impl Monitor {
    /// `report` gets `None` when measuring starts anew after a pause.
    pub fn new(report: impl Fn(Option<Sample>) + Send + 'static) -> Self {
        let wanted = Arc::new(AtomicBool::new(false));
        let flag = wanted.clone();
        let worker = thread::spawn(move || {
            loop {
                while !flag.load(Ordering::Acquire) {
                    thread::park();
                }
                report(None);
                let Some(mut sampler) = Sampler::new() else { return };
                let mut next = Instant::now();
                loop {
                    // after sleep mode the missed seconds are not made up for
                    next = (next + PERIOD).max(Instant::now());
                    while let Some(rest) = next.checked_duration_since(Instant::now()).filter(|_| flag.load(Ordering::Acquire)) {
                        thread::park_timeout(rest);
                    }
                    if !flag.load(Ordering::Acquire) {
                        break;
                    }
                    report(Some(sampler.sample()));
                }
            }
        });
        Monitor { wanted, thread: worker.thread().clone() }
    }

    pub fn set_wanted(&self, wanted: bool) {
        if self.wanted.swap(wanted, Ordering::AcqRel) != wanted {
            self.thread.unpark();
        }
    }
}

/// The last minute of measurements.
#[derive(Default)]
pub struct History(VecDeque<Sample>);

impl History {
    pub fn push(&mut self, sample: Option<Sample>) {
        let Some(sample) = sample else { return self.0.clear() };
        // a card or disk that came or went would shift the graphs
        if self.0.back().is_some_and(|old| old.gpus.len() != sample.gpus.len() || old.disks.len() != sample.disks.len()) {
            self.0.clear();
        }
        self.0.push_back(sample);
        if self.0.len() > HISTORY + 1 {
            self.0.pop_front();
        }
    }

    /// What to draw, the graphics card first.
    pub fn meters(&self) -> Vec<Meter> {
        let Some(now) = self.0.back() else { return vec![] };
        let line = |f: &dyn Fn(&Sample) -> f64, top: f64| -> Vec<f32> {
            self.0.iter().map(|s| (f(s) / top.max(1e-9)).clamp(0.0, 1.0) as f32).collect()
        };
        let mut meters = Vec::new();
        for (i, gpu) in now.gpus.iter().enumerate() {
            meters.push(Meter {
                title: "Видеокарта".into(),
                value: gpu.load.map_or("нет данных".into(), percent),
                detail: gpu.name.clone(),
                note: gpu.celsius.map_or(String::new(), |c| format!("{c:.0} °C")),
                line: line(&|s| s.gpus[i].load.unwrap_or(0.0), 100.0),
                ..Default::default()
            });
            meters.push(Meter {
                title: "Видеопамять".into(),
                value: format!("{} из {} ГБ", gib(gpu.used), gib(gpu.total)),
                detail: gpu.shared.map_or(String::new(), |b| format!("Ещё в RAM: {} ГБ", gib(b))),
                note: percent(share(gpu.used, gpu.total)),
                line: line(&|s| s.gpus[i].used as f64, gpu.total as f64),
                ..Default::default()
            });
        }
        meters.push(Meter {
            title: "Процессор".into(),
            value: percent(now.cpu),
            detail: now.cpu_name.clone(),
            note: if now.mhz > 0 { format!("{:.2} ГГц", now.mhz as f64 / 1000.0) } else { String::new() },
            line: line(&|s| s.cpu, 100.0),
            ..Default::default()
        });
        meters.push(Meter {
            title: "Оперативная память".into(),
            value: format!("{} из {} ГБ", gib(now.ram_used), gib(now.ram_total)),
            note: percent(share(now.ram_used, now.ram_total)),
            line: line(&|s| s.ram_used as f64, now.ram_total as f64),
            ..Default::default()
        });
        for (i, disk) in now.disks.iter().enumerate() {
            let peak = self.0.iter().map(|s| s.disks[i].read.max(s.disks[i].write)).fold(0.0, f64::max);
            let top = round_scale(peak);
            meters.push(Meter {
                title: format!("Диск {}", disk.name),
                value: percent(disk.active),
                detail: "Активное время".into(),
                line: line(&|s| s.disks[i].active, 100.0),
                ..Default::default()
            });
            meters.push(Meter {
                title: "Скорость диска".into(),
                value: format!("чтение {}", speed(disk.read)),
                detail: format!("запись {}", speed(disk.write)),
                note: format!("шкала {}", speed(top)),
                line: line(&|s| s.disks[i].read, top),
                second: line(&|s| s.disks[i].write, top),
            });
        }
        meters
    }
}

/// One graph. The lines go from 0 to 1, the newest point is the last one.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Meter {
    pub title: String,
    pub value: String,
    pub detail: String,
    pub note: String,
    pub line: Vec<f32>,
    pub second: Vec<f32>,
}

fn share(part: u64, whole: u64) -> f64 {
    part as f64 * 100.0 / whole.max(1) as f64
}

fn percent(x: f64) -> String {
    format!("{x:.0} %")
}

fn gib(bytes: u64) -> String {
    format!("{:.1}", bytes as f64 / f64::from(1 << 30))
}

pub fn speed(bytes: f64) -> String {
    const MIB: f64 = 1024.0 * 1024.0;
    match bytes {
        b if b >= 1024.0 * MIB => format!("{:.1} ГБ/с", b / MIB / 1024.0),
        b if b >= 10.0 * MIB => format!("{:.0} МБ/с", b / MIB),
        b if b >= 0.1 * MIB => format!("{:.1} МБ/с", b / MIB),
        b => format!("{:.0} КБ/с", b / 1024.0),
    }
}

/// The top of the disk graph: 1, 2 or 5 times a power of ten, at least 1 MB/s.
pub fn round_scale(peak: f64) -> f64 {
    let mut unit = 1024.0 * 1024.0;
    loop {
        for step in [1.0, 2.0, 5.0] {
            if peak <= unit * step {
                return unit * step;
            }
        }
        unit *= 10.0;
    }
}

/// SVG path of a graph line in a box of the given size. The newest point touches the right edge.
pub fn trace(points: &[f32], width: f32, height: f32, filled: bool) -> String {
    use std::fmt::Write;
    if points.len() < 2 || width <= 0.0 || height <= 0.0 {
        return String::new();
    }
    let x = |i: usize| width - (points.len() - 1 - i) as f32 * width / HISTORY as f32;
    // half a line's width stays inside at the top and at the bottom
    let y = |v: f32| (height - 1.0) - v * (height - 2.0);
    let mut path = String::new();
    for (i, v) in points.iter().enumerate() {
        let _ = write!(path, "{} {:.1} {:.1} ", if i == 0 { 'M' } else { 'L' }, x(i), y(*v));
    }
    if filled {
        let _ = write!(path, "L {width:.1} {height:.1} L {:.1} {height:.1} Z", x(0));
    }
    path
}

/// Load per adapter from the "GPU Engine" counters. Every process has its own entry for every engine:
/// "pid_1_luid_0x00000000_0x00013D93_phys_0_eng_3_engtype_3D". Like in Task Manager, the busiest engine counts.
pub fn busiest_engine<'a>(items: impl Iterator<Item = (&'a str, f64)>, luid: &str) -> Option<f64> {
    let mut engines: std::collections::HashMap<&str, f64> = Default::default();
    for (name, load) in items {
        let Some(engine) = after_luid(name, luid) else { continue };
        *engines.entry(engine).or_default() += load;
    }
    engines.into_values().reduce(f64::max).map(|x| x.clamp(0.0, 100.0))
}

/// What follows the adapter's id in a counter name. Windows is not consistent about upper and lower case.
fn after_luid<'a>(name: &'a str, luid: &str) -> Option<&'a str> {
    let start = name.find("luid_")?;
    let end = start + luid.len();
    name.get(start..end).filter(|part| part.eq_ignore_ascii_case(luid))?;
    name.get(end..)
}

/// Sectors read, sectors written and busy milliseconds of each disk in /proc/diskstats.
pub fn parse_diskstats(text: &str) -> Vec<(&str, [u64; 3])> {
    text.lines()
        .filter_map(|line| {
            let parts: Vec<&str> = line.split_whitespace().collect();
            let number = |i: usize| parts.get(i)?.parse().ok();
            Some((*parts.get(2)?, [number(5)?, number(9)?, number(12)?]))
        })
        .collect()
}

#[cfg(windows)]
mod platform {
    use windows::Wdk::Graphics::Direct3D::{
        D3DKMT_ADAPTER_PERFDATA, D3DKMT_CLOSEADAPTER, D3DKMT_OPENADAPTERFROMLUID, D3DKMT_QUERYADAPTERINFO, D3DKMTCloseAdapter,
        D3DKMTOpenAdapterFromLuid, D3DKMTQueryAdapterInfo, KMTQAITYPE_ADAPTERPERFDATA,
    };
    use windows::Win32::Foundation::LUID;
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE, IDXGIFactory1};
    use windows::Win32::System::Performance::{
        PDH_CSTATUS_NEW_DATA, PDH_CSTATUS_VALID_DATA, PDH_FMT_COUNTERVALUE_ITEM_W, PDH_FMT_DOUBLE, PDH_HCOUNTER, PDH_HQUERY,
        PdhAddEnglishCounterW, PdhCloseQuery, PdhCollectQueryData, PdhGetFormattedCounterArrayW, PdhOpenQueryW,
    };
    use windows::core::{HSTRING, PCWSTR};

    use super::{Disk, Gpu, Sample, busiest_engine};

    struct Adapter {
        luid: LUID,
        /// As the counters spell it.
        id: String,
        name: String,
        total: u64,
    }

    pub struct Platform {
        query: PDH_HQUERY,
        engines: Counter,
        dedicated: Counter,
        shared: Counter,
        frequency: Counter,
        idle: Counter,
        read: Counter,
        write: Counter,
        adapters: Vec<Adapter>,
    }

    struct Counter(Option<PDH_HCOUNTER>);

    impl Counter {
        /// English names work on every language of Windows.
        fn add(query: PDH_HQUERY, path: &str) -> Self {
            let mut handle = PDH_HCOUNTER::default();
            // SAFETY: the query is open, and the string lives until the call returns.
            let status = unsafe { PdhAddEnglishCounterW(query, &HSTRING::from(path), 0, &mut handle) };
            Counter((status == 0).then_some(handle))
        }

        /// The value of every instance.
        fn read(&self) -> Vec<(String, f64)> {
            let Some(handle) = self.0 else { return vec![] };
            let (mut bytes, mut count) = (0, 0);
            // SAFETY: without a buffer the call only reports the size it needs.
            unsafe { PdhGetFormattedCounterArrayW(handle, PDH_FMT_DOUBLE, &mut bytes, &mut count, None) };
            if bytes == 0 {
                return vec![];
            }
            // the names are stored behind the items in the same buffer
            let len = (bytes as usize).div_ceil(size_of::<PDH_FMT_COUNTERVALUE_ITEM_W>());
            let mut buffer = vec![PDH_FMT_COUNTERVALUE_ITEM_W::default(); len];
            // SAFETY: the buffer is aligned for the items and at least `bytes` long.
            let status =
                unsafe { PdhGetFormattedCounterArrayW(handle, PDH_FMT_DOUBLE, &mut bytes, &mut count, Some(buffer.as_mut_ptr())) };
            if status != 0 {
                return vec![];
            }
            let valid = |status| status == PDH_CSTATUS_VALID_DATA || status == PDH_CSTATUS_NEW_DATA;
            buffer[..count as usize]
                .iter()
                .filter(|item| valid(item.FmtValue.CStatus))
                // SAFETY: the names point into the buffer, and PDH_FMT_DOUBLE fills doubleValue.
                .map(|item| unsafe { (item.szName.to_string().unwrap_or_default(), item.FmtValue.Anonymous.doubleValue) })
                .collect()
        }
    }

    impl Platform {
        pub fn new() -> Self {
            let mut query = PDH_HQUERY::default();
            // SAFETY: plain calls; if opening fails, adding the counters fails too and they stay empty.
            unsafe { PdhOpenQueryW(PCWSTR::null(), 0, &mut query) };
            let add = |path| Counter::add(query, path);
            let platform = Platform {
                query,
                engines: add(r"\GPU Engine(*)\Utilization Percentage"),
                dedicated: add(r"\GPU Adapter Memory(*)\Dedicated Usage"),
                shared: add(r"\GPU Adapter Memory(*)\Shared Usage"),
                frequency: add(r"\Processor Information(_Total)\% Processor Performance"),
                idle: add(r"\PhysicalDisk(*)\% Idle Time"),
                read: add(r"\PhysicalDisk(*)\Disk Read Bytes/sec"),
                write: add(r"\PhysicalDisk(*)\Disk Write Bytes/sec"),
                adapters: adapters(),
            };
            unsafe { PdhCollectQueryData(query) };
            platform
        }

        pub fn measure(&mut self, sample: &mut Sample) {
            // SAFETY: the query stays open as long as self lives.
            unsafe { PdhCollectQueryData(self.query) };
            // sysinfo reports the nominal frequency; this counter is the current one in percent of it
            if let Some((_, performance)) = self.frequency.read().first() {
                sample.mhz = (sample.mhz as f64 * performance / 100.0) as u64;
            }

            let (engines, dedicated, shared) = (self.engines.read(), self.dedicated.read(), self.shared.read());
            let memory = |list: &[(String, f64)], id: &str| -> Option<u64> {
                let parts: Vec<f64> = list.iter().filter(|(name, _)| super::after_luid(name, id).is_some()).map(|(_, x)| *x).collect();
                (!parts.is_empty()).then(|| parts.iter().sum::<f64>() as u64)
            };
            sample.gpus = self
                .adapters
                .iter()
                .map(|a| Gpu {
                    name: a.name.clone(),
                    load: busiest_engine(engines.iter().map(|(name, x)| (name.as_str(), *x)), &a.id),
                    used: memory(&dedicated, &a.id).unwrap_or(0),
                    total: a.total,
                    shared: memory(&shared, &a.id),
                    celsius: temperature(a.luid),
                })
                .collect();

            let (read, write) = (self.read.read(), self.write.read());
            let of = |list: &[(String, f64)], disk: &str| list.iter().find(|(name, _)| name == disk).map_or(0.0, |(_, x)| *x);
            sample.disks = self
                .idle
                .read()
                .into_iter()
                .filter(|(name, _)| name != "_Total")
                .map(|(name, idle)| Disk {
                    active: (100.0 - idle).clamp(0.0, 100.0),
                    read: of(&read, &name),
                    write: of(&write, &name),
                    name,
                })
                .collect();
            sample.disks.sort_by(|a, b| a.name.cmp(&b.name));
        }
    }

    impl Drop for Platform {
        fn drop(&mut self) {
            // SAFETY: closes the query with all its counters; nothing uses them afterwards.
            unsafe { PdhCloseQuery(self.query) };
        }
    }

    fn adapters() -> Vec<Adapter> {
        let mut found: Vec<Adapter> = Vec::new();
        // SAFETY: ordinary COM calls, the interfaces are released by their wrappers.
        unsafe {
            let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory1>() else { return found };
            let mut index = 0;
            while let Ok(adapter) = factory.EnumAdapters1(index) {
                index += 1;
                let Ok(desc) = adapter.GetDesc1() else { continue };
                if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0 {
                    continue;
                }
                let end = desc.Description.iter().position(|c| *c == 0).unwrap_or(desc.Description.len());
                found.push(Adapter {
                    luid: desc.AdapterLuid,
                    id: format!("luid_0x{:08X}_0x{:08X}", desc.AdapterLuid.HighPart, desc.AdapterLuid.LowPart),
                    name: String::from_utf16_lossy(&desc.Description[..end]).trim().into(),
                    total: desc.DedicatedVideoMemory as u64,
                });
            }
        }
        found
    }

    /// The same source as in Task Manager. Drivers that do not report it give 0.
    fn temperature(luid: LUID) -> Option<f64> {
        let mut open = D3DKMT_OPENADAPTERFROMLUID { AdapterLuid: luid, ..Default::default() };
        let mut data = D3DKMT_ADAPTER_PERFDATA::default();
        // SAFETY: the buffer matches the requested type, and the adapter is closed right after the query.
        let status = unsafe {
            D3DKMTOpenAdapterFromLuid(&mut open).ok().ok()?;
            let mut query = D3DKMT_QUERYADAPTERINFO {
                hAdapter: open.hAdapter,
                Type: KMTQAITYPE_ADAPTERPERFDATA,
                pPrivateDriverData: (&raw mut data).cast(),
                PrivateDriverDataSize: size_of_val(&data) as u32,
            };
            let status = D3DKMTQueryAdapterInfo(&mut query);
            let _ = D3DKMTCloseAdapter(&D3DKMT_CLOSEADAPTER { hAdapter: open.hAdapter });
            status
        };
        (status.is_ok() && data.Temperature > 0).then(|| f64::from(data.Temperature) / 10.0)
    }
}

#[cfg(not(windows))]
mod platform {
    use std::collections::HashMap;
    use std::fs;
    use std::path::Path;
    use std::time::Instant;

    use sysinfo::Gpus;

    use super::{Disk, Gpu, Sample, parse_diskstats};

    pub struct Platform {
        gpus: Option<Gpus>,
        disks: HashMap<String, [u64; 3]>,
        measured: Instant,
    }

    impl Platform {
        pub fn new() -> Self {
            let mut platform = Platform { gpus: Gpus::new_with_refreshed_list().ok(), disks: HashMap::new(), measured: Instant::now() };
            platform.disks();
            platform
        }

        pub fn measure(&mut self, sample: &mut Sample) {
            if let Some(gpus) = &mut self.gpus {
                gpus.refresh(true);
                sample.gpus = gpus
                    .iter()
                    .map(|g| Gpu {
                        name: g.model().or(g.vendor()).unwrap_or("Видеокарта").into(),
                        load: g.usage().map(|x| f64::from(x).clamp(0.0, 100.0)),
                        used: g.used_memory().unwrap_or(0),
                        total: g.total_memory().unwrap_or(0),
                        shared: None,
                        celsius: temperature(&g.pci().to_string()),
                    })
                    .collect();
            }
            sample.disks = self.disks();
        }

        fn disks(&mut self) -> Vec<Disk> {
            let text = fs::read_to_string("/proc/diskstats").unwrap_or_default();
            let seconds = self.measured.elapsed().as_secs_f64().max(1e-3);
            self.measured = Instant::now();
            let mut disks = Vec::new();
            for (name, now) in parse_diskstats(&text) {
                // partitions have no folder there, virtual disks have no device
                if !Path::new("/sys/block").join(name).join("device").exists() {
                    continue;
                }
                let old = self.disks.insert(name.into(), now).unwrap_or(now);
                let rate = |i: usize| now[i].saturating_sub(old[i]) as f64 / seconds;
                disks.push(Disk {
                    name: name.into(),
                    active: (rate(2) / 10.0).clamp(0.0, 100.0), // milliseconds per second to percent
                    read: rate(0) * 512.0,
                    write: rate(1) * 512.0,
                });
            }
            disks
        }
    }

    fn temperature(pci: &str) -> Option<f64> {
        let sensors = fs::read_dir(Path::new("/sys/bus/pci/devices").join(pci).join("hwmon")).ok()?;
        let text = sensors.flatten().find_map(|s| fs::read_to_string(s.path().join("temp1_input")).ok())?;
        text.trim().parse::<f64>().ok().map(|x| x / 1000.0)
    }
}
