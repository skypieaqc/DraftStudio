//! Gömülü veri varlıkları: şampiyonlar, profiller, öncelikler, eşleşme
//! matrisleri ve yeni nesil modellerin 38 sayısal özelliği (features.py portu).
#![allow(dead_code)]

use std::collections::HashMap;

use serde::Deserialize;
use serde_json::Value;

pub const ROLES: [&str; 5] = ["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"];
pub const ROLE_TR: [&str; 5] = ["ÜST", "ORMAN", "ORTA", "ALT", "DESTEK"];
pub const ROLE_LONG_TR: [&str; 5] =
    ["Üst Koridor", "Orman", "Orta Koridor", "Alt Koridor", "Destek"];
pub const R: usize = 5;
pub const N_FEATURES: usize = 38;
pub const TAG_NAMES: [&str; 6] = ["Assassin", "Fighter", "Mage", "Marksman", "Support", "Tank"];
pub const ROLE_TAGS: [&[&str]; 5] = [
    &["Fighter", "Tank"],
    &["Fighter", "Tank", "Assassin"],
    &["Mage", "Assassin"],
    &["Marksman"],
    &["Support", "Tank"],
];

pub const META_JSON: &str = include_str!("../data/meta.json");
pub const MODELS_JSON: &str = include_str!("../data/models.json");
pub const GBDT_JSON: &str = include_str!("../data/gbdt.json");
pub const PROFILES_BIN: &[u8] = include_bytes!("../data/profiles.bin");
pub const ASSETS_BIN: &[u8] = include_bytes!("../data/assets.bin");
pub const MLP_BIN: &[u8] = include_bytes!("../data/mlp.bin");
pub const FM_BIN: &[u8] = include_bytes!("../data/fm.bin");
pub const KNN_PICKS_BIN: &[u8] = include_bytes!("../data/knn_picks.bin");
pub const KNN_Y_BIN: &[u8] = include_bytes!("../data/knn_y.bin");

#[derive(Debug, Clone, Deserialize)]
pub struct Champion {
    pub index: usize,
    pub champion_id: i64,
    pub key: String,
    pub name: String,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub base_hp: f64,
    #[serde(default)]
    pub base_ad: f64,
    #[serde(default)]
    pub base_armor: f64,
    #[serde(default)]
    pub base_mr: f64,
    #[serde(default)]
    pub attack_range: f64,
}

pub fn norm(s: &str) -> String {
    s.to_lowercase().chars().filter(|c| c.is_alphanumeric()).collect()
}

pub fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x.clamp(-30.0, 30.0)).exp())
}

pub fn clip01(x: f64) -> f64 {
    x.clamp(0.0, 1.0)
}

pub fn role_index(role: &str) -> Option<usize> {
    match role.trim().to_lowercase().as_str() {
        "top" | "t" | "üst" | "ust" => Some(0),
        "jungle" | "jgl" | "jg" | "ormancı" | "ormanci" => Some(1),
        "middle" | "mid" | "orta" => Some(2),
        "bottom" | "bot" | "adc" | "marksman" => Some(3),
        "utility" | "support" | "sup" | "destek" => Some(4),
        _ => None,
    }
}

pub fn side_index(side: &str) -> Option<usize> {
    match side.trim().to_lowercase().as_str() {
        "blue" | "mavi" | "b" => Some(0),
        "red" | "kırmızı" | "kirmizi" | "r" => Some(1),
        _ => None,
    }
}

pub fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

pub fn u16s(bytes: &[u8]) -> Vec<u16> {
    bytes
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect()
}

pub fn i16s(bytes: &[u8]) -> Vec<i16> {
    bytes
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]))
        .collect()
}

#[derive(Clone)]
pub struct SideProf {
    pub ad: f64,
    pub ap: f64,
    pub true_d: f64,
    pub minority: f64,
    pub max_share: f64,
    pub mix: f64,
    pub entropy: f64,
    pub eff_ad: f64,
    pub eff_ap: f64,
    pub hybrid: f64,
    pub cc: f64,
    pub frontline: f64,
    pub peel: f64,
    pub vision: f64,
    pub dmgz: f64,
    pub front_count: f64,
    pub engage_count: f64,
    pub pair: f64,
    pub meta: f64,
    pub strength: f64,
    pub base: [f64; 5],
    pub pick_z: f64,
    pub ban_z: f64,
    pub tags: [f64; 6],
}

pub struct Assets {
    pub meta: Value,
    pub models_defs: Value,
    pub champions: Vec<Champion>,
    pub by_index: HashMap<usize, usize>, // index -> vec pos
    pub by_name: HashMap<String, usize>,
    pub by_id: HashMap<i64, usize>,
    pub n_champ: usize, // 173
    pub n_matches: i64,

    // profiller (C+1 = 174)
    pub damage: Vec<f32>,     // (C+1,5,4)
    pub structural: Vec<f32>, // (C+1,5,5)
    pub meta_prof: Vec<f32>,  // (C+1,5)
    pub strength: Vec<f32>,   // (C+1)
    pub ban_z_prof: Vec<f32>, // (C+1)
    pub pick_z_prof: Vec<f32>, // (C+1,5)

    // assets
    pub role_counts: Vec<f64>, // (C+1,5)
    pub ban_counts: Vec<f64>,  // (C+1)
    pub rating: Vec<f64>,      // (5,C+1)
    pub intercept: Vec<f64>,   // (5,)
    pub counter: Vec<f64>,     // (5,C+1,C+1)
    pub lane_ma: Vec<f64>,     // (3,)
    pub lane_mb: Vec<f64>,     // (3,)
    pub matchup_counts: Vec<u16>, // (5,C+1,C+1)
    pub pair_score: Vec<f64>,  // (C+1,C+1)
    pub pair_counts: Vec<u16>, // (C+1,C+1)

    pub role_prob: Vec<f64>, // (C+1,5)
    pub base_stats: Vec<f64>, // (C+1,5)
    pub pick_z: Vec<f64>,    // (C+1,5)
    pub ban_z: Vec<f64>,     // (C+1)
    pub tag_matrix: Vec<f64>, // (C+1,6)
    pub champ_tag_sets: Vec<Vec<String>>, // per index
}

impl Assets {
    pub fn load() -> Assets {
        let meta: Value = serde_json::from_str(META_JSON).expect("meta.json");
        let models_defs: Value = serde_json::from_str(MODELS_JSON).expect("models.json");
        let champions: Vec<Champion> =
            serde_json::from_value(meta["champions"].clone()).expect("champions");
        let n_champ = meta["n_champions"].as_u64().unwrap() as usize;
        let c1 = n_champ + 1;
        let n_matches = meta["n_matches"].as_i64().unwrap_or(0);

        let mut by_index = HashMap::new();
        let mut by_name = HashMap::new();
        let mut by_id = HashMap::new();
        for (pos, ch) in champions.iter().enumerate() {
            by_index.insert(ch.index, pos);
            by_name.insert(norm(&ch.name), ch.index);
            by_name.insert(norm(&ch.key), ch.index);
            by_id.insert(ch.champion_id, ch.index);
        }

        let p = f32s(PROFILES_BIN);
        let mut off = 0usize;
        let take = |off: &mut usize, n: usize| -> Vec<f32> {
            let v = p[*off..*off + n].to_vec();
            *off += n;
            v
        };
        let damage = take(&mut off, c1 * 5 * 4);
        let structural = take(&mut off, c1 * 5 * 5);
        let meta_prof = take(&mut off, c1 * 5);
        let strength = take(&mut off, c1);
        let ban_z_prof = take(&mut off, c1);
        let pick_z_prof = take(&mut off, c1 * 5);
        debug_assert_eq!(off, p.len());

        let a = f32s(ASSETS_BIN);
        // f32 bölümü: role_counts, ban_counts, rating, intercept, counter, lane_ma, lane_mb
        let mut o = 0usize;
        let mut takef = |n: usize| -> Vec<f64> {
            let v: Vec<f64> = a[o..o + n].iter().map(|&x| x as f64).collect();
            o += n;
            v
        };
        let role_counts = takef(c1 * 5);
        let ban_counts = takef(c1);
        let rating = takef(5 * c1);
        let intercept = takef(5);
        let counter = takef(5 * c1 * c1);
        let lane_ma = takef(3);
        let lane_mb = takef(3);
        // Dışa aktarma sırası: f32 bölümü, matchup_counts (u16), pair_score (f32), pair_counts (u16)
        let u16_start = o * 4;
        let n_mc = 5 * c1 * c1;
        let matchup_counts: Vec<u16> = ASSETS_BIN[u16_start..u16_start + n_mc * 2]
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        let ps_start = u16_start + n_mc * 2;
        let pair_score: Vec<f64> = f32s(&ASSETS_BIN[ps_start..ps_start + c1 * c1 * 4]).iter().map(|&x| x as f64).collect();
        let pc_start = ps_start + c1 * c1 * 4;
        let pair_counts: Vec<u16> = ASSETS_BIN[pc_start..pc_start + c1 * c1 * 2]
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();

        // role_prob
        let mut role_prob = vec![0.0f64; c1 * 5];
        for r in 0..5 {
            let tot: f64 = (0..c1).map(|c| role_counts[c * 5 + r]).sum();
            for c in 1..c1 {
                role_prob[c * 5 + r] =
                    (role_counts[c * 5 + r] + 1.0) / (tot + 1.0 * (n_champ as f64 + 1.0));
            }
        }

        // base_stats
        let mut base_stats = vec![0.0f64; c1 * 5];
        for ch in &champions {
            let i = ch.index;
            base_stats[i * 5] = ch.base_hp;
            base_stats[i * 5 + 1] = ch.base_ad;
            base_stats[i * 5 + 2] = ch.base_armor;
            base_stats[i * 5 + 3] = ch.base_mr;
            base_stats[i * 5 + 4] = ch.attack_range;
        }

        // pick_z, ban_z (log1p z-skor)
        let zscore = |mut v: Vec<f64>| -> Vec<f64> {
            let sl = &v[1..];
            let m = sl.iter().sum::<f64>() / sl.len() as f64;
            let var = sl.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / sl.len() as f64;
            let sd = var.sqrt() + 1e-9;
            for x in v.iter_mut() {
                *x = (*x - m) / sd;
            }
            v
        };
        let mut pick_z = vec![0.0f64; c1 * 5];
        for r in 0..5 {
            let raw: Vec<f64> = (0..c1)
                .map(|c| (1.0 + role_counts[c * 5 + r]).ln())
                .collect();
            let z = zscore(raw);
            for c in 0..c1 {
                pick_z[c * 5 + r] = z[c];
            }
        }
        let raw_ban: Vec<f64> = (0..c1).map(|c| (1.0 + ban_counts[c]).ln()).collect();
        let ban_z = zscore(raw_ban);

        let mut tag_matrix = vec![0.0f64; c1 * 6];
        let mut champ_tag_sets = vec![Vec::new(); c1];
        for ch in &champions {
            for t in &ch.tags {
                if let Some(ti) = TAG_NAMES.iter().position(|x| x == t) {
                    tag_matrix[ch.index * 6 + ti] = 1.0;
                }
            }
            champ_tag_sets[ch.index] = ch.tags.clone();
        }

        Assets {
            meta,
            models_defs,
            champions,
            by_index,
            by_name,
            by_id,
            n_champ,
            n_matches,
            damage,
            structural,
            meta_prof,
            strength,
            ban_z_prof,
            pick_z_prof,
            role_counts,
            ban_counts,
            rating,
            intercept,
            counter,
            lane_ma,
            lane_mb,
            matchup_counts,
            pair_score,
            pair_counts,
            role_prob,
            base_stats,
            pick_z,
            ban_z,
            tag_matrix,
            champ_tag_sets,
        }
    }

    // ------------------------------------------------------------- kimlik
    /// Metin (isim/key), sayısal indeks (1..=C) ya da Riot champion_id -> model indeksi
    pub fn champ_index_ref(&self, refv: &Value) -> Result<usize, String> {
        if let Some(v) = refv.as_i64() {
            return self.champ_index_int(v);
        }
        let s = refv.as_str().ok_or_else(|| format!("Geçersiz şampiyon: {refv}"))?;
        let key = norm(s);
        if key.chars().all(|c| c.is_ascii_digit()) && !key.is_empty() {
            if let Ok(v) = key.parse::<i64>() {
                if v >= 1 && v <= self.n_champ as i64 {
                    return Ok(v as usize);
                }
                if let Some(&i) = self.by_id.get(&v) {
                    return Ok(i);
                }
            }
        }
        self.by_name
            .get(&key)
            .copied()
            .ok_or_else(|| format!("Bilinmeyen şampiyon: {s}"))
    }

    pub fn champ_index_int(&self, v: i64) -> Result<usize, String> {
        if v >= 1 && v <= self.n_champ as i64 {
            return Ok(v as usize);
        }
        if let Some(&i) = self.by_id.get(&v) {
            return Ok(i);
        }
        Err(format!("Bilinmeyen şampiyon id/indeks: {v}"))
    }

    /// Yalnızca Riot champion_id eşlemesiyle arar (LCU oturumları için; 1..=173
    /// arası kimlikler model indeksiyle karıştırılmaz).
    pub fn champ_index_riot(&self, id: i64) -> Option<usize> {
        self.by_id.get(&id).copied()
    }

    pub fn champ_index_name(&self, name: &str) -> Result<usize, String> {
        let key = norm(name);
        if let Ok(v) = key.parse::<i64>() {
            return self.champ_index_int(v);
        }
        self.by_name
            .get(&key)
            .copied()
            .ok_or_else(|| format!("Bilinmeyen şampiyon: {name}"))
    }

    pub fn champ_name(&self, idx: usize) -> String {
        self.by_index
            .get(&idx)
            .map(|&p| self.champions[p].name.clone())
            .unwrap_or_default()
    }

    pub fn champ_id(&self, idx: usize) -> i64 {
        self.by_index
            .get(&idx)
            .map(|&p| self.champions[p].champion_id)
            .unwrap_or(0)
    }

    pub fn champ_ref(&self, idx: usize) -> &Champion {
        &self.champions[self.by_index[&idx]]
    }

    pub fn role_affinity(&self, idx: usize, role_i: usize) -> bool {
        if idx == 0 || idx > self.n_champ {
            return false;
        }
        let tags = &self.champ_tag_sets[idx];
        ROLE_TAGS[role_i].iter().any(|t| tags.iter().any(|x| x == t))
    }

    pub fn role_pool(&self, role_i: usize, min_share: f64, limit: usize) -> Vec<usize> {
        let counts: Vec<f64> = (0..=self.n_champ).map(|c| self.role_counts[c * 5 + role_i]).collect();
        let tot: f64 = counts.iter().sum();
        let th = (min_share * tot).max(10.0);
        let mut order: Vec<usize> = (0..=self.n_champ).collect();
        order.sort_by(|&a, &b| counts[b].partial_cmp(&counts[a]).unwrap_or(std::cmp::Ordering::Equal));
        order.into_iter().filter(|&c| c > 0 && counts[c] >= th).take(limit).collect()
    }

    /// Ham (string) takım sözlüğünü diziye çevirir: {"TOP": "Garen", ...}
    pub fn team_from_value(&self, v: &Value, label: &str) -> Result<[i64; 5], String> {
        let mut arr = [0i64; 5];
        if v.is_null() {
            return Ok(arr);
        }
        if let Some(obj) = v.as_object() {
            for (k, val) in obj {
                if val.is_null() || val.as_str() == Some("") {
                    continue;
                }
                let ri = role_index(k).ok_or_else(|| format!("Bilinmeyen rol: {k}"))?;
                arr[ri] = self.champ_index_ref(val)? as i64;
            }
            return Ok(arr);
        }
        if let Some(list) = v.as_array() {
            if list.len() > 5 {
                return Err(format!("{label}: en fazla 5 şampiyon"));
            }
            for (r, val) in list.iter().enumerate() {
                if val.is_null() || val.as_str() == Some("") {
                    continue;
                }
                arr[r] = self.champ_index_ref(val)? as i64;
            }
            return Ok(arr);
        }
        if let Some(s) = v.as_str() {
            if s.is_empty() {
                return Ok(arr);
            }
        }
        Err(format!("{label}: dict veya liste bekleniyor"))
    }

    pub fn bans_from_value(&self, v: &Value) -> Result<Vec<usize>, String> {
        let mut out: Vec<usize> = Vec::new();
        if v.is_null() {
            return Ok(out);
        }
        if let Some(s) = v.as_str() {
            for part in s.split(',') {
                let p = part.trim();
                if !p.is_empty() {
                    let c = self.champ_index_name(p)?;
                    if !out.contains(&c) {
                        out.push(c);
                    }
                }
            }
            return Ok(out);
        }
        if let Some(list) = v.as_array() {
            for it in list {
                if it.is_null() || it.as_str() == Some("") {
                    continue;
                }
                let c = self.champ_index_ref(it)?;
                if !out.contains(&c) {
                    out.push(c);
                }
            }
        }
        out.sort_unstable();
        Ok(out)
    }

    pub fn check_unique(&self, blue: &[i64; 5], red: &[i64; 5], bans: &[usize]) -> Result<(), String> {
        let mut seen: HashMap<i64, String> = HashMap::new();
        for (si, arr) in [("blue", blue), ("red", red)] {
            for (r, &c) in arr.iter().enumerate() {
                if c != 0 {
                    if let Some(prev) = seen.get(&c) {
                        return Err(format!(
                            "Şampiyon iki kez: {} ({} / {}-{})",
                            self.champ_name(c as usize), prev, si, ROLES[r]
                        ));
                    }
                    seen.insert(c, format!("{}-{}", si, ROLES[r]));
                }
            }
        }
        for &c in bans {
            if seen.contains_key(&(c as i64)) {
                return Err(format!("{} hem ban hem pick", self.champ_name(c)));
            }
        }
        Ok(())
    }

    // ------------------------------------------------------------ v3 özellikler
    pub fn side_profiles(&self, team: &[i64; 5]) -> SideProf {
        let c1 = self.n_champ + 1;
        let mut wn = 0.0f64;
        let mut ad_sum = 0.0;
        let mut ap_sum = 0.0;
        let mut tr_sum = 0.0;
        let mut adc_sum = 0.0;
        let mut apc_sum = 0.0;
        let mut adc_sq = 0.0;
        let mut apc_sq = 0.0;
        let mut hybrid = 0.0;
        let mut cc = 0.0;
        let mut front_acc = 0.0;
        let mut peel = 0.0;
        let mut vision = 0.0;
        let mut dvals = [0.0f64; 5];
        let mut front_count = 0.0;
        let mut engage_count = 0.0;
        let mut meta_sum = 0.0;
        let mut strength = 0.0;
        let mut base = [0.0f64; 5];
        let mut pick_z = 0.0;
        let mut ban_z = 0.0;
        let mut tags = [0.0f64; 6];
        let mut filled: f64 = 0.0;
        let mut pair = 0.0;
        for r in 0..5 {
            let c = team[r];
            if c <= 0 {
                continue;
            }
            let c = c as usize;
            filled += 1.0;
            let d = &self.damage[(c * 5 + r) * 4..(c * 5 + r) * 4 + 4];
            let w = d[3] as f64;
            wn += w;
            ad_sum += w * d[0] as f64;
            ap_sum += w * d[1] as f64;
            tr_sum += w * d[2] as f64;
            let adc = w * d[0] as f64;
            let apc = w * d[1] as f64;
            adc_sum += adc;
            apc_sum += apc;
            adc_sq += adc * adc;
            apc_sq += apc * apc;
            if d[0] as f64 > 0.25 && d[1] as f64 > 0.25 {
                hybrid += 1.0;
            }
            let s = &self.structural[(c * 5 + r) * 5..(c * 5 + r) * 5 + 5];
            cc += s[0] as f64;
            if r == 0 || r == 1 || r == 4 {
                front_acc += s[1] as f64;
                if s[1] as f64 > 0.18 {
                    front_count += 1.0;
                }
            }
            if s[0] as f64 > 0.5 {
                engage_count += 1.0;
            }
            peel += s[2] as f64;
            vision += s[3] as f64;
            dvals[r] = s[4] as f64;
            meta_sum += self.meta_prof[c * 5 + r] as f64;
            strength += self.strength[c] as f64;
            for j in 0..5 {
                base[j] += self.base_stats[c * 5 + j];
            }
            pick_z += self.pick_z[c * 5 + r];
            ban_z += self.ban_z[c];
            for j in 0..6 {
                tags[j] += self.tag_matrix[c * 6 + j];
            }
        }
        for a in 0..5 {
            for b in (a + 1)..5 {
                let x = team[a];
                let y = team[b];
                if x > 0 && y > 0 {
                    let lo = x.min(y) as usize;
                    let hi = x.max(y) as usize;
                    pair += self.pair_score[lo * c1 + hi];
                }
            }
        }
        let wn_c = wn.max(1e-9);
        let mut ad = ad_sum / wn_c;
        let mut ap = ap_sum / wn_c;
        let mut tr = tr_sum / wn_c;
        let ssum = (ad + ap + tr).max(1e-9);
        ad /= ssum;
        ap /= ssum;
        tr /= ssum;
        let minority = ad.min(ap);
        let max_share = ad.max(ap);
        let mix = 1.0 - (ad - ap).abs();
        let ent = -(ad * ad.clamp(1e-9, 1.0).ln() + ap * ap.clamp(1e-9, 1.0).ln()) / std::f64::consts::LN_2;
        let eff_ad = adc_sum * adc_sum / adc_sq.max(1e-9);
        let eff_ap = apc_sum * apc_sum / apc_sq.max(1e-9);
        let frontline = front_acc / 3.0;
        let mut dv = dvals;
        dv.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let dmgz = dv[2] + dv[3] + dv[4];
        let cnt: f64 = filled.max(1.0f64);
        let mut base_avg = [0.0f64; 5];
        for j in 0..5 {
            base_avg[j] = base[j] / cnt;
        }
        let mut tag_out = [0.0f64; 6];
        tag_out.copy_from_slice(&tags);
        SideProf {
            ad,
            ap,
            true_d: tr,
            minority,
            max_share,
            mix,
            entropy: ent,
            eff_ad,
            eff_ap,
            hybrid,
            cc,
            frontline,
            peel,
            vision,
            dmgz,
            front_count,
            engage_count,
            pair,
            meta: meta_sum / cnt,
            strength,
            base: base_avg,
            pick_z,
            ban_z,
            tags: tag_out,
        }
    }

    pub fn lane_probs(&self, gd: f64) -> [f64; 3] {
        let mut z = [0.0f64; 3];
        for j in 0..3 {
            z[j] = gd * self.lane_ma[j] + self.lane_mb[j];
        }
        let m = z.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let mut e = [0.0f64; 3];
        let mut s = 0.0;
        for j in 0..3 {
            e[j] = (z[j] - m).exp();
            s += e[j];
        }
        [e[0] / s, e[1] / s, e[2] / s]
    }

    /// (blue5, red5) -> 38 sayısal özellik (mavi-kırmızı fark)
    pub fn numeric_features(&self, blue: &[i64; 5], red: &[i64; 5]) -> [f32; N_FEATURES] {
        let pb = self.side_profiles(blue);
        let pr = self.side_profiles(red);
        let c1 = self.n_champ + 1;
        let mut gd = [0.0f64; 5];
        let mut lp = [[0.0f64; 3]; 5];
        let mut filled_roles = [false; 5];
        for r in 0..5 {
            let b = blue[r];
            let rr = red[r];
            let val = if b > 0 && rr > 0 {
                self.intercept[r]
                    + self.rating[r * c1 + b as usize]
                    - self.rating[r * c1 + rr as usize]
                    + self.counter[(r * c1 + b as usize) * c1 + rr as usize]
            } else if b > 0 {
                self.intercept[r] + self.rating[r * c1 + b as usize]
            } else if rr > 0 {
                self.intercept[r] - self.rating[r * c1 + rr as usize]
            } else {
                0.0
            };
            let filled = b > 0 || rr > 0;
            filled_roles[r] = filled;
            gd[r] = if filled { val } else { 0.0 };
            lp[r] = self.lane_probs(gd[r]);
        }
        let cnt = (filled_roles.iter().filter(|&&x| x).count() as f64).max(1.0);
        let gd_mean = (0..5).map(|r| if filled_roles[r] { gd[r] } else { 0.0 }).sum::<f64>() / cnt;
        let mut gd_min = 0.0f64;
        let mut gd_max = 0.0f64;
        for r in 0..5 {
            if filled_roles[r] {
                gd_min = gd_min.min(gd[r]);
                gd_max = gd_max.max(gd[r]);
            }
        }
        let gd_var = (0..5)
            .map(|r| if filled_roles[r] { (gd[r] - gd_mean).powi(2) } else { 0.0 })
            .sum::<f64>()
            / cnt;
        let gd_std = gd_var.max(0.0).sqrt();
        let win_mean = (0..5).map(|r| if filled_roles[r] { lp[r][0] } else { 0.0 }).sum::<f64>() / cnt;
        let win_min = (0..5)
            .map(|r| if filled_roles[r] { lp[r][0] } else { 1.0 })
            .fold(f64::INFINITY, f64::min);
        let even_mean = (0..5).map(|r| if filled_roles[r] { lp[r][1] } else { 0.0 }).sum::<f64>() / cnt;

        let mut f = [0.0f64; N_FEATURES];
        f[0] = pb.ad - pr.ad;
        f[1] = pb.ap - pr.ap;
        f[2] = pb.true_d - pr.true_d;
        f[3] = pb.minority - pr.minority;
        f[4] = pb.max_share - pr.max_share;
        f[5] = pb.mix - pr.mix;
        f[6] = pb.entropy - pr.entropy;
        f[7] = pb.eff_ad - pr.eff_ad;
        f[8] = pb.eff_ap - pr.eff_ap;
        f[9] = pb.hybrid - pr.hybrid;
        f[10] = pb.cc - pr.cc;
        f[11] = pb.frontline - pr.frontline;
        f[12] = pb.peel - pr.peel;
        f[13] = pb.vision - pr.vision;
        f[14] = pb.dmgz - pr.dmgz;
        f[15] = pb.front_count - pr.front_count;
        f[16] = pb.engage_count - pr.engage_count;
        f[17] = gd_mean;
        f[18] = gd_min;
        f[19] = gd_max;
        f[20] = gd_std;
        f[21] = win_mean;
        f[22] = win_min;
        f[23] = even_mean;
        f[24] = pb.pick_z - pr.pick_z;
        f[25] = pb.ban_z - pr.ban_z;
        let mut bmean_b = 0.0;
        let mut bmean_r = 0.0;
        for j in 0..5 {
            f[26 + j] = pb.base[j] - pr.base[j];
            bmean_b += pb.base[j];
            bmean_r += pr.base[j];
        }
        f[31] = bmean_b / 5.0 - bmean_r / 5.0;
        for j in 0..6 {
            f[32 + j] = pb.tags[j] - pr.tags[j];
        }
        let mut out = [0.0f32; N_FEATURES];
        for i in 0..N_FEATURES {
            out[i] = f[i] as f32;
        }
        out
    }

    // ------------------------------------------------------------ DraftLab v2
    pub fn pct_interp(pts: &[f64], value: f64) -> f64 {
        let q = [0.05, 0.25, 0.50, 0.75, 0.95];
        // np.interp
        if pts.len() < 2 {
            return q[0];
        }
        if value <= pts[0] {
            return q[0];
        }
        if value >= pts[pts.len() - 1] {
            return q[q.len() - 1];
        }
        for i in 0..pts.len() - 1 {
            if value >= pts[i] && value <= pts[i + 1] {
                let t = (value - pts[i]) / (pts[i + 1] - pts[i]);
                return q[i] + t * (q[i + 1] - q[i]);
            }
        }
        q[0]
    }
}
