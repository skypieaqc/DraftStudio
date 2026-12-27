#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod assets;
mod commentary;
mod decisions;
mod drafter;
mod draftai;
mod icons;
mod lab;
mod lab_drafter;
mod lcu;
#[allow(dead_code)]
mod models;
mod registry;

use serde_json::{json, Value};

use crate::registry::Registry;

fn run_selftest(input: &str, output: &str) -> Result<(), String> {
    let raw = std::fs::read_to_string(input).map_err(|e| e.to_string())?;
    let cases: Vec<Value> = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
    let mut reg = Registry::new();
    let mut outs = Vec::new();
    for (i, c) in cases.iter().enumerate() {
        let case = &c["case"];
        let kind = case["kind"].as_str().unwrap();
        let model = case["model"].as_str().unwrap();
        let t0 = std::time::Instant::now();
        let res = match kind {
            "evaluate" => reg.evaluate(model, &case["blue"], &case["red"], &case["bans"]),
            "complete" => reg.complete(model, &case["blue"], &case["red"], &case["bans"], case["side"].as_str().unwrap_or("blue")),
            "suggest_picks" => reg.suggest_picks(
                model,
                &case["blue"],
                &case["red"],
                &case["bans"],
                case["side"].as_str().unwrap_or("blue"),
                None,
                case["top_k"].as_u64().unwrap_or(5) as usize,
            ),
            "suggest_bans" => reg.suggest_bans(model, &case["blue"], &case["red"], &case["bans"], case["side"].as_str().unwrap_or("blue"), case["top_k"].as_u64().unwrap_or(5) as usize),
            _ => Err("bilinmeyen tür".to_string()),
        };
        let sec = t0.elapsed().as_secs_f64();
        match res {
            Ok(v) => {
                if kind == "evaluate" {
                    let mut v = v;
                    if let Some(o) = v.as_object_mut() {
                        for s in ["blue", "red"] {
                            if let Some(so) = o.get_mut(s).and_then(|x| x.as_object_mut()) {
                                so.remove("picks_ordered");
                            }
                        }
                    }
                    outs.push(json!({"case": case, "out": v, "sec": sec}));
                } else {
                    outs.push(json!({"case": case, "out": v, "sec": sec}));
                }
            }
            Err(e) => {
                eprintln!("HATA {i} {kind} {model}: {e}");
                outs.push(json!({"case": case, "error": e}));
            }
        }
        eprintln!("[{i}] {kind} {model} {sec:.3}s");
    }
    std::fs::write(output, serde_json::to_string(&outs).unwrap()).map_err(|e| e.to_string())?;
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--lcu-probe") {
        // Başsız LCU test modu: istemci keşfi + oyun akışı + oturum + otomatik kabul
        let secs: u64 = args.get(args.iter().position(|a| a == "--lcu-probe").unwrap() + 1).and_then(|s| s.parse().ok()).unwrap_or(5);
        let shared = lcu::LcuShared::new();
        if std::env::var("LCU_AUTO_ACCEPT").ok().as_deref() == Some("1") {
            shared.set_auto_accept(true);
        }
        lcu::spawn_lcu_thread(shared.clone(), || {});
        let t0 = std::time::Instant::now();
        let mut last_print = String::new();
        while t0.elapsed().as_secs() < secs {
            std::thread::sleep(std::time::Duration::from_millis(150));
            let st = shared.state.lock().unwrap();
            let mut sig = format!("connected={} phase={} accepted={} session_seq={}", st.connected, st.phase, st.accepted_count, st.session_seq);
            if let Some(s) = &st.session {
                sig.push_str(&format!(
                    " | my={:?} enemy={:?} bans={:?} turn={} local={}",
                    s.my_team.iter().map(|p| p.champion_id).collect::<Vec<_>>(),
                    s.enemy_team.iter().map(|p| if p.champion_id > 0 { p.champion_id } else { -p.hover_id }).collect::<Vec<_>>(),
                    s.bans,
                    s.my_turn,
                    s.local_cell
                ));
            }
            if sig != last_print {
                println!("[probe {:>4}ms] {}", t0.elapsed().as_millis(), sig);
                last_print = sig;
            }
        }
        let st = shared.state.lock().unwrap();
        println!("--- LOGLAR ---");
        for l in &st.logs {
            println!("  {} {}", l.time, l.text);
        }
        return;
    }
    if args.iter().any(|a| a == "--labdebug") {
        let a = assets::Assets::load();
        let lab = lab::DraftLab::new(std::sync::Arc::new(a));
        let mut b = [0i64; 5];
        let mut r = [0i64; 5];
        for (i, n) in ["Garen", "Lee Sin", "Ahri", "Jinx", "Thresh"].iter().enumerate() { b[i] = lab.assets.champ_index_name(n).unwrap() as i64; }
        for (i, n) in ["Camille", "Vi", "Zed", "Kai'Sa", "Nautilus"].iter().enumerate() { r[i] = lab.assets.champ_index_name(n).unwrap() as i64; }
        for (label, team) in [("blue", b), ("red", r)] {
            let st = lab.team_structure(&team);
            let pair = lab.pair_synergy(&team);
            let syn = lab.synergy_score(&team);
            println!("{label} struct cc={} front={} peel={} vision={} dmg={} fc={} ec={}", st.cc, st.frontline, st.peel, st.vision, st.dmg, st.front_count, st.engage_champs);
            println!("  pair sum={} obs={}", pair.sum, pair.obs);
            println!("  pct front={} cc={} peel={} vision={} dmg={}", syn.percentiles.frontline, syn.percentiles.cc, syn.percentiles.peel, syn.percentiles.vision, syn.percentiles.dmg);
            println!("  harm={} pair_pct={} score={} gaps={:?} arch={}", syn.harmony, syn.pair_pct, syn.score, syn.gaps, syn.archetype);
        }
        return;
    }
    if args.iter().any(|a| a == "--selftest") {
        let input = args.get(args.iter().position(|a| a == "--selftest").unwrap() + 1).cloned().unwrap_or_else(|| "tools/reference.json".to_string());
        let output = args.get(args.iter().position(|a| a == "--selftest").unwrap() + 2).cloned().unwrap_or_else(|| "tools/rust_output.json".to_string());
        if let Err(e) = run_selftest(&input, &output) {
            eprintln!("selftest hatası: {e}");
            std::process::exit(1);
        }
        println!("selftest tamam: {output}");
        return;
    }
    // Masaüstü arayüzünü başlat
    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_inner_size([1380.0, 900.0])
            .with_min_inner_size([1024.0, 700.0])
            .with_title("LoL Draft AI Masaüstü"),
        ..Default::default()
    };
    if let Err(e) = eframe::run_native(
        "LoL Draft AI Masaüstü",
        options,
        Box::new(|cc| Ok(Box::new(app::DraftApp::new(cc)))),
    ) {
        eprintln!("Arayüz başlatılamadı: {e}");
    }
}
