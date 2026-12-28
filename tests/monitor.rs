use std::sync::mpsc;
use std::thread;
use std::time::Duration;

use llm_server_launcher::monitor::*;

#[test]
fn the_busiest_engine_counts_over_all_processes() {
    let items = [
        ("pid_1_luid_0x00000000_0x00013D93_phys_0_eng_0_engtype_3D", 20.0),
        ("pid_2_luid_0x00000000_0x00013d93_phys_0_eng_0_engtype_3D", 30.0),
        ("pid_2_luid_0x00000000_0x00013D93_phys_0_eng_5_engtype_Compute 1", 45.0),
        ("pid_2_luid_0x00000000_0x000160F3_phys_0_eng_0_engtype_3D", 99.0),
        ("odd name", 77.0),
    ];
    let load = |luid| busiest_engine(items.into_iter(), luid);
    assert_eq!(load("luid_0x00000000_0x00013D93"), Some(50.0));
    assert_eq!(load("luid_0x00000000_0x000160F3"), Some(99.0));
    assert_eq!(load("luid_0x00000000_0x00000001"), None);
}

#[test]
fn diskstats_columns() {
    let text = " 259       0 nvme0n1 100 1 2000 30 200 2 4000 50 0 60 80 0 0 0 0\n   7 0 short 1 2\n";
    assert_eq!(parse_diskstats(text), [("nvme0n1", [2000, 4000, 60])]);
}

#[test]
fn scale_and_units() {
    let mib = 1024.0 * 1024.0;
    assert_eq!(round_scale(0.0), mib);
    assert_eq!(round_scale(3.0 * mib), 5.0 * mib);
    assert_eq!(round_scale(5200.0 * mib), 10_000.0 * mib);
    assert_eq!([speed(2048.0), speed(2.5 * mib), speed(512.0 * mib), speed(3.5 * 1024.0 * mib)], ["2 КБ/с", "2.5 МБ/с", "512 МБ/с", "3.5 ГБ/с"]);
}

#[test]
fn a_line_ends_at_the_right_edge() {
    assert_eq!(trace(&[0.5], 60.0, 102.0, false), "");
    assert_eq!(trace(&[0.0, 1.0], 60.0, 102.0, false), "M 59.0 101.0 L 60.0 1.0 ");
    assert_eq!(trace(&[0.0, 1.0], 60.0, 102.0, true), "M 59.0 101.0 L 60.0 1.0 L 60.0 102.0 L 59.0 102.0 Z");
}

fn sample() -> Sample {
    let gpu = Gpu { name: "Radeon RX 9070 XT".into(), load: Some(40.0), used: 8 << 30, total: 16 << 30, shared: Some(1 << 29), celsius: Some(61.6) };
    let disk = Disk { name: "0 C:".into(), active: 12.0, read: 3e6, write: 0.0 };
    Sample { cpu_name: "Ryzen".into(), cpu: 25.0, mhz: 5210, ram_used: 32 << 30, ram_total: 128 << 30, gpus: vec![gpu], disks: vec![disk] }
}

#[test]
fn history_becomes_graphs() {
    let mut history = History::default();
    assert!(history.meters().is_empty());
    for _ in 0..100 {
        history.push(Some(sample()));
    }
    let meters = history.meters();
    assert_eq!(meters.len(), 6); // always pairs: the window shows them side by side
    assert_eq!(meters[0].line.len(), HISTORY + 1);
    let texts: Vec<_> = meters.iter().map(|m| (m.value.as_str(), m.note.as_str())).collect();
    assert_eq!(texts[..4], [("40 %", "62 °C"), ("8.0 из 16.0 ГБ", "50 %"), ("25 %", "5.21 ГГц"), ("32.0 из 128.0 ГБ", "25 %")]);
    assert_eq!(meters[1].line.last(), Some(&0.5));
    assert_eq!(meters[5].line.len(), meters[5].second.len());

    history.push(Some(Sample { disks: vec![], ..sample() })); // a disk was unplugged
    assert_eq!((history.meters().len(), history.meters()[0].line.len()), (4, 1));
    history.push(None);
    assert!(history.meters().is_empty());
}

#[test]
fn this_computer_is_measured_only_on_demand() {
    let (tx, rx) = mpsc::channel();
    let monitor = Monitor::new(move |s| drop(tx.send(s)));
    assert!(rx.recv_timeout(Duration::from_millis(300)).is_err());

    monitor.set_wanted(true);
    let next = || rx.recv_timeout(Duration::from_secs(10)).unwrap();
    assert_eq!(next(), None);
    let s = next().unwrap();
    println!("{s:#?}");
    assert!((0.0..=100.0).contains(&s.cpu));
    assert!(s.ram_used > 0 && s.ram_used < s.ram_total);
    assert!(s.gpus.iter().all(|g| g.used <= g.total));
    assert!(next().is_some());

    monitor.set_wanted(false);
    thread::sleep(Duration::from_millis(200));
    while rx.try_recv().is_ok() {}
    assert!(rx.recv_timeout(Duration::from_millis(1500)).is_err());
}
