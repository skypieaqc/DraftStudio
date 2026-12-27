//! DraftLab v2 Türkçe yorum üretici (commentary.py portu).
#![allow(dead_code)]

use serde_json::Value;

use crate::assets::ROLES;
use crate::lab::{DraftLab, Evaluation, SideBlock};

fn pct(x: f64, nd: usize) -> String {
    format!("%{:.*}", nd, 100.0 * x)
}

fn bar(score: f64, width: usize) -> String {
    let n = ((score.clamp(0.0, 100.0) / 100.0) * width as f64).round() as usize;
    let n = n.min(width);
    format!("{}{}", "█".repeat(n), "·".repeat(width - n))
}

fn thousands(n: i64) -> String {
    let s = n.abs().to_string();
    let mut out = String::new();
    for (i, ch) in s.chars().enumerate() {
        if i > 0 && (s.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    if n < 0 {
        format!("-{out}")
    } else {
        out
    }
}

fn grade_line(b: &SideBlock) -> Vec<String> {
    let s = &b.subscores;
    vec![
        format!("  Genel: {:.1}/100  →  {}", b.overall, b.grade),
        String::new(),
        format!("  Eşleşme  {:5.1}  {}", s.matchup, bar(s.matchup, 20)),
        format!("  Sinerji  {:5.1}  {}", s.synergy, bar(s.synergy, 20)),
        format!("  Hasar    {:5.1}  {}", s.damage, bar(s.damage, 20)),
        format!("  Meta     {:5.1}  {}", s.meta, bar(s.meta, 20)),
    ]
}

fn matchup_section(b: &SideBlock) -> Vec<String> {
    let mt = &b.matchup;
    let mut lines = vec![String::new(), "1) EŞLEŞME (lane matchup)".to_string()];
    for d in &mt.roles {
        if d.known {
            lines.push(format!(
                "   {:<8} {:<14} vs {:<14} ≈ {:+5.0} altın @10  |  kazanma {} / berabere {} / kayıp {}  (n={})",
                d.role,
                d.champion,
                d.enemy.clone().unwrap_or_default(),
                d.gold,
                pct(d.win_prob, 0),
                pct(d.even_prob, 0),
                pct(d.loss_prob, 0),
                d.n
            ));
        } else {
            lines.push(format!(
                "   {:<8} {:<14} (blind)  ≈ {:+5.0} altın  |  en kötü %20 dilim {:+5.0}  |  kazanma {}",
                d.role,
                d.champion,
                d.gold,
                d.p20,
                pct(d.win_prob, 0)
            ));
        }
    }
    if !mt.roles.is_empty() {
        let worst = mt.roles.iter().min_by(|a, b| a.gold.partial_cmp(&b.gold).unwrap()).unwrap();
        let verdict = if mt.mean_gd >= 60.0 {
            "Eşleşme tablosu genel olarak lehinize."
        } else if mt.mean_gd <= -60.0 {
            "Eşleşme tablosu genel olarak aleyhinize."
        } else {
            "Eşleşmeler büyük ölçüde dengeli."
        };
        lines.push(format!(
            "   → Ortalama beklenen lane avantajı: {:+.0} altın; en riskli rol {} ({}, {:+.0}).",
            mt.mean_gd, worst.role, worst.champion, worst.gold
        ));
        lines.push(format!("   → {verdict}"));
    } else {
        lines.push("   → Henüz pick yok.".to_string());
    }
    lines
}

fn damage_section(b: &SideBlock) -> Vec<String> {
    let d = &b.damage;
    let ds = &b.damage_score;
    let mut lines = vec![
        String::new(),
        "2) HASAR DAĞILIMI (AP/AD)".to_string(),
        format!(
            "   AD {}  |  AP {}  |  True {}   →  {}",
            pct(d.ad, 0),
            pct(d.ap, 0),
            pct(d.true_d, 0),
            ds.label
        ),
        format!(
            "   Denge (mix): {:.2}   |   azınlık hasar payı: {}   |   etkin kaynak: AD {:.1} / AP {:.1}",
            d.mix,
            pct(d.minority, 0),
            d.eff_ad,
            d.eff_ap
        ),
    ];
    let mut champs: Vec<_> = d.champions.iter().collect();
    champs.sort_by(|a, b| b.share.partial_cmp(&a.share).unwrap_or(std::cmp::Ordering::Equal));
    for c in champs {
        let typ = if c.ad >= c.ap { "AD" } else { "AP" };
        lines.push(format!(
            "   {:<8} {:<14} {} ağırlıklı (AD {} / AP {} / True {}, tahmini takım hasar payı {})",
            c.role,
            c.champion,
            typ,
            pct(c.ad, 0),
            pct(c.ap, 0),
            pct(c.true_d, 0),
            pct(c.share, 0)
        ));
    }
    if d.minority < 0.18 {
        let dom = ds.dominant;
        let other = if dom == "AD" { "AP" } else { "AD" };
        let res = if dom == "AD" { "armor" } else { "MR" };
        lines.push(format!(
            "   ⚠ Takım belirgin biçimde {dom} ağırlıklı. Rakip tek bir direnç yığarak (ör. {res}) hasarınızın büyük kısmını verimsizleştirebilir. En az bir güvenilir {other} tehdidi eklemek draft kalitesini belirgin artırır."
        ));
        lines.push("   → Pro arena'da bu, 'counter-itemization' ile cezalandırılır; hasar skoru bu yüzden düşük.".to_string());
    } else if d.minority < 0.30 {
        lines.push(format!(
            "   → Kısmen {} ağırlıklı. Karışık ama ideal değil; rakip direnç yatırımını büyük ölçüde tek tipe yöneltebilir.",
            ds.dominant
        ));
    } else {
        lines.push("   → Hasar iki tipe de yayılıyor; rakip tek dirençle durduramaz. Bu, itemization açısından sağlıklı bir dağılım.".to_string());
    }
    if d.true_d >= 0.10 {
        lines.push(format!(
            "   → True damage payı {}: dirençleri büyük ölçüde bypass ettiği için olumlu.",
            pct(d.true_d, 0)
        ));
    }
    lines
}

fn synergy_section(b: &SideBlock) -> Vec<String> {
    let syn = &b.synergy;
    let p = &syn.percentiles;
    let st = &syn.structure;
    let mut lines = vec![
        String::new(),
        "3) TAKIM UYUMU / SİNERJİ".to_string(),
        format!("   Arketip: {}", syn.archetype),
        format!("   Ön saf      {:>4}  {}", pct(p.frontline, 0), bar(p.frontline * 100.0, 12)),
        format!("   Engage/CC   {:>4}  {}", pct(p.cc, 0), bar(p.cc * 100.0, 12)),
        format!("   Peel        {:>4}  {}", pct(p.peel, 0), bar(p.peel * 100.0, 12)),
        format!("   Görüş       {:>4}  {}", pct(p.vision, 0), bar(p.vision * 100.0, 12)),
        format!("   Hasar tehdidi {:>4}  {}", pct(p.dmg, 0), bar(p.dmg * 100.0, 12)),
        format!(
            "   → Ön saf sayısı: {} (TOP/JGL/SUP içinde tank profili); engage profili: {} şampiyon.",
            st.front_count, st.engage_champs
        ),
    ];
    if !syn.gaps.is_empty() {
        let tr = |g: &str| -> &'static str {
            match g {
                "frontline" => "ön saf",
                "cc" => "engage/CC",
                "peel" => "peel/koruma",
                "dmg" => "hasar tehdidi",
                _ => "?",
            }
        };
        let joined: Vec<&str> = syn.gaps.iter().map(|g| tr(g)).collect();
        lines.push(format!("   ⚠ Eksik kapsama: {}.", joined.join(", ")));
    } else {
        lines.push("   → Temel kapsamalar (ön saf, engage, peel, hasar) mevcut.".to_string());
    }
    if !syn.pair.top.is_empty() {
        lines.push("   Bilinen ikili sinerjiler:".to_string());
        for t in syn.pair.top.iter().take(4) {
            let sign = if t.score >= 0.03 {
                "güçlü"
            } else if t.score > 0.0 {
                "hafif olumlu"
            } else if t.score <= -0.03 {
                "zayıf"
            } else {
                "hafif olumsuz"
            };
            lines.push(format!(
                "     • {} + {}: {:+.3} ({}, {} gözlem)",
                t.a,
                t.b,
                t.score,
                sign,
                thousands(t.n)
            ));
        }
    } else {
        lines.push("   → Yeterli gözleme sahip belirgin ikili sinerji yok.".to_string());
    }
    lines
}

fn meta_section(b: &SideBlock) -> Vec<String> {
    let m = &b.meta;
    let mut champs: Vec<_> = m.champions.iter().collect();
    champs.sort_by(|a, b| b.meta.partial_cmp(&a.meta).unwrap_or(std::cmp::Ordering::Equal));
    let txt: Vec<String> = champs.iter().take(3).map(|c| format!("{} ({})", c.champion, c.role)).collect();
    vec![
        String::new(),
        "4) META / UYGUNLUK (hafif ağırlık)".to_string(),
        format!("   Meta skoru: {:.1}/100", m.score),
        format!("   Öne çıkanlar: {}", txt.join(", ")),
        "   → Meta yalnızca %12 ağırlık taşır; draft kimliği eşleşme, hasar ve sinerji üzerinden kurulur.".to_string(),
    ]
}

fn risk_section(b: &SideBlock) -> Vec<String> {
    let d = &b.damage;
    let ds = &b.damage_score;
    let syn = &b.synergy;
    let mt = &b.matchup;
    let mut risks: Vec<String> = Vec::new();
    let mut plans: Vec<String> = Vec::new();
    if d.minority < 0.20 {
        risks.push(format!("Tek tip {} hasar → rakip direnç yığabilir.", ds.dominant));
        plans.push("Azınlık hasar tipinde ikinci bir tehdit ekleyin veya penetrasyon itemizasyonuna yatırım yapın.".to_string());
    }
    if syn.gaps.contains(&"frontline") {
        risks.push("Ön saf zayıf → rakip dive/assassin baskısına açık.".to_string());
        plans.push("TOP/JGL/SUP içinden en az bir tank/engage kaynağı ekleyin.".to_string());
    }
    if syn.gaps.contains(&"cc") {
        risks.push("Engage/CC eksik → pick-off ve teamfight başlatma zor.".to_string());
        plans.push("Hard CC'li bir engage şampiyonu ekleyin.".to_string());
    }
    if syn.gaps.contains(&"peel") {
        risks.push("Peel/koruma zayıf → taşıyıcı (carry) korunamaz.".to_string());
        plans.push("Kalkan/iyileştirme veya peel yeteneği olan destek ekleyin.".to_string());
    }
    if !mt.roles.is_empty() {
        let worst = mt.roles.iter().min_by(|a, b| a.gold.partial_cmp(&b.gold).unwrap()).unwrap();
        if worst.gold < -150.0 {
            risks.push(format!("{} lane'i riskli ({} {:+.0} altın).", worst.role, worst.champion, worst.gold));
            plans.push(format!("{} için daha güvenli bir blind/eşleşme seçeneği düşünün.", worst.role));
        }
    }
    if risks.is_empty() {
        risks.push("Belirgin yapısal risk yok; draft dengeli.".to_string());
    }
    let mut lines = vec![String::new(), "RİSKLER / KAZANMA KOŞULU".to_string()];
    for r in &risks {
        lines.push(format!("   • Risk: {r}"));
    }
    for p in &plans {
        lines.push(format!("   • Plan: {p}"));
    }
    lines
}

pub fn render(
    _lab: &DraftLab,
    ev: &Evaluation,
    side: usize,
    title: Option<&str>,
    alternatives: Option<&Value>,
    advice: Option<&Value>,
) -> String {
    let block = if side == 0 { &ev.blue } else { &ev.red };
    let enemy = if side == 0 { &ev.red } else { &ev.blue };
    let mut lines: Vec<String> = Vec::new();
    if let Some(t) = title {
        lines.push(t.to_string());
    }
    lines.push("=".repeat(72));
    let picks_txt: Vec<String> = (0..5)
        .map(|r| format!("{} {}", ROLES[r], block.picks[r].clone().unwrap_or_else(|| "None".to_string())))
        .collect();
    lines.push(format!("TAKIM: {}", picks_txt.join(" | ")));
    if enemy.complete {
        let e_txt: Vec<String> = (0..5)
            .map(|r| format!("{} {}", ROLES[r], enemy.picks[r].clone().unwrap_or_else(|| "None".to_string())))
            .collect();
        lines.push(format!("RAKİP: {}", e_txt.join(" | ")));
    }
    lines.push(String::new());
    lines.extend(grade_line(block));
    lines.extend(matchup_section(block));
    lines.extend(damage_section(block));
    lines.extend(synergy_section(block));
    lines.extend(meta_section(block));
    lines.extend(risk_section(block));
    if let Some(adv) = advice {
        if let Some(arr) = adv.as_array() {
            if !arr.is_empty() {
                lines.push(String::new());
                lines.push("DENGE ÖNERİSİ (sabit pick değişikliği)".to_string());
                for a in arr {
                    let s = |k: &str| a[k].as_str().unwrap_or("").to_string();
                    let f = |k: &str| a[k].as_f64().unwrap_or(0.0);
                    lines.push(format!(
                        "   {:<8} {} → {}: azınlık hasar {} → {}, genel {:.1} → {:.1}. (Sabit pickler dengeyi kilitliyorsa bu değişiklik gerekir.)",
                        s("role"),
                        s("current"),
                        s("suggested"),
                        pct(f("current_minority"), 0),
                        pct(f("new_minority"), 0),
                        f("current_overall"),
                        f("new_overall")
                    ));
                }
            }
        }
    }
    if let Some(alts) = alternatives {
        if let Some(obj) = alts.as_object() {
            if obj.values().any(|v| v.as_array().map(|a| !a.is_empty()).unwrap_or(false)) {
                lines.push(String::new());
                lines.push("ALTERNATİFLER (aynı bağlamda)".to_string());
                for &role in ROLES.iter() {
                    let arr = match obj.get(role).and_then(|v| v.as_array()) {
                        Some(a) if !a.is_empty() => a,
                        _ => continue,
                    };
                    let parts: Vec<String> = arr
                        .iter()
                        .take(3)
                        .map(|a| {
                            format!(
                                "{} ({:.1}, {}, azınlık {})",
                                a["champion"].as_str().unwrap_or(""),
                                a["overall"].as_f64().unwrap_or(0.0),
                                a["grade"].as_str().unwrap_or(""),
                                pct(a.get("minority").and_then(|v| v.as_f64()).unwrap_or(0.0), 0)
                            )
                        })
                        .collect();
                    lines.push(format!("   {:<8} → {}", role, parts.join(", ")));
                }
            }
        }
    }
    lines.push(String::new());
    lines.push("—".repeat(36));
    lines.push("Not: Skor bir draft kalite endeksidir; mutlak kazanma olasılığı değildir.".to_string());
    lines.push("Eşleşme lane sonucu, hasar itemization riski, sinerji kompozisyon kapsaması üzerinden okunur.".to_string());
    lines.join("\n")
}
