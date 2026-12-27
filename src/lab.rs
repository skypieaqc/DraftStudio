//! DraftLab v2 çekirdeği (draft_v2/draftlab/core.py portu): draft kalite
//! değerlendirmesi — eşleşme, hasar, sinerji, meta bileşenleri ve alt skorlar.
#![allow(dead_code)]

use std::sync::Arc;

use serde_json::{json, Value};

use crate::assets::{clip01, Assets, ROLES, R};

pub const GRADES: [(f64, &str); 9] = [
    (88.0, "S"),
    (81.0, "A+"),
    (74.0, "A"),
    (67.0, "B+"),
    (60.0, "B"),
    (53.0, "C+"),
    (46.0, "C"),
    (38.0, "D"),
    (0.0, "F"),
];

#[derive(Clone, Default, Debug)]
pub struct Weights {
    pub matchup: f64,
    pub synergy: f64,
    pub damage: f64,
    pub meta: f64,
}

#[derive(Clone)]
pub struct LabCalib {
    pub weights: Weights,
    pub matchup_mean: Vec<f64>,
    pub matchup_min: Vec<f64>,
    pub structural: Vec<Vec<f64>>, // cc, frontline, peel, vision, dmg
    pub pair_percentiles: Vec<f64>,
}

impl LabCalib {
    pub fn from_meta(meta: &Value) -> LabCalib {
        let c = &meta["calibration"];
        let w = &c["weights"];
        let weights = Weights {
            matchup: w["matchup"].as_f64().unwrap_or(0.3),
            synergy: w["synergy"].as_f64().unwrap_or(0.28),
            damage: w["damage"].as_f64().unwrap_or(0.3),
            meta: w["meta"].as_f64().unwrap_or(0.12),
        };
        let farr = |v: &Value| -> Vec<f64> {
            v.as_array().map(|a| a.iter().map(|x| x.as_f64().unwrap_or(0.0)).collect()).unwrap_or_default()
        };
        let sp = &c["structural_percentiles"];
        LabCalib {
            weights,
            matchup_mean: farr(&c["matchup_percentiles"]["mean"]),
            matchup_min: farr(&c["matchup_percentiles"]["min"]),
            structural: vec![
                farr(&sp["cc"]),
                farr(&sp["frontline"]),
                farr(&sp["peel"]),
                farr(&sp["vision"]),
                farr(&sp["dmg"]),
            ],
            pair_percentiles: farr(&c["pair_percentiles"]),
        }
    }
}

#[derive(Clone, Debug)]
pub struct DamageChamp {
    pub role: &'static str,
    pub champion: String,
    pub index: usize,
    pub ad: f64,
    pub ap: f64,
    pub true_d: f64,
    pub share: f64,
}

#[derive(Clone, Debug)]
pub struct Damage {
    pub ad: f64,
    pub ap: f64,
    pub true_d: f64,
    pub mix: f64,
    pub max_share: f64,
    pub minority: f64,
    pub entropy: f64,
    pub eff_ad: f64,
    pub eff_ap: f64,
    pub hybrid: i64,
    pub champions: Vec<DamageChamp>,
    pub weight_sum: f64,
}

#[derive(Clone, Debug)]
pub struct DamageScore {
    pub score: f64,
    pub minority_score: f64,
    pub extreme_penalty: f64,
    pub diversity: f64,
    pub true_bonus: f64,
    pub label: &'static str,
    pub dominant: &'static str,
}

#[derive(Clone, Debug, Default)]
pub struct Percentiles {
    pub frontline: f64,
    pub cc: f64,
    pub peel: f64,
    pub vision: f64,
    pub dmg: f64,
}

impl Percentiles {
    pub fn get(&self, k: &str) -> f64 {
        match k {
            "frontline" => self.frontline,
            "cc" => self.cc,
            "peel" => self.peel,
            "vision" => self.vision,
            "dmg" => self.dmg,
            _ => 0.0,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct StructChamp {
    pub role: &'static str,
    pub champion: String,
    pub index: usize,
    pub cc_z: f64,
    pub tank_z: f64,
    pub peel_z: f64,
    pub vision_z: f64,
    pub dmg_z: f64,
}

#[derive(Clone, Debug, Default)]
pub struct Structure {
    pub cc: f64,
    pub frontline: f64,
    pub peel: f64,
    pub vision: f64,
    pub dmg: f64,
    pub front_count: i64,
    pub engage_champs: i64,
    pub champions: Vec<StructChamp>,
}

#[derive(Clone, Debug, Default)]
pub struct PairTop {
    pub a: String,
    pub b: String,
    pub score: f64,
    pub n: i64,
}

#[derive(Clone, Debug, Default)]
pub struct PairSyn {
    pub sum: f64,
    pub n_pairs: i64,
    pub obs: i64,
    pub top: Vec<PairTop>,
}

#[derive(Clone, Debug, Default)]
pub struct Synergy {
    pub score: f64,
    pub harmony: f64,
    pub pair_pct: f64,
    pub percentiles: Percentiles,
    pub gaps: Vec<&'static str>,
    pub structure: Structure,
    pub pair: PairSyn,
    pub archetype: String,
}

#[derive(Clone, Debug, Default)]
pub struct MatchupRole {
    pub role: &'static str,
    pub a: usize,
    pub b: usize,
    pub gold: f64,
    pub probs: [f64; 3],
    pub n: i64,
    pub known: bool,
    pub enemy: Option<String>,
    pub champion: String,
    pub win_prob: f64,
    pub even_prob: f64,
    pub loss_prob: f64,
    pub p20: f64,
}

#[derive(Clone, Debug, Default)]
pub struct Matchup {
    pub score: f64,
    pub mean_gd: f64,
    pub min_gd: f64,
    pub mean_pct: f64,
    pub min_pct: f64,
    pub raw_pct: f64,
    pub roles: Vec<MatchupRole>,
}

#[derive(Clone, Debug, Default)]
pub struct MetaChamp {
    pub role: &'static str,
    pub champion: String,
    pub meta: f64,
}

#[derive(Clone, Debug, Default)]
pub struct MetaBlk {
    pub score: f64,
    pub mean: f64,
    pub champions: Vec<MetaChamp>,
}

#[derive(Clone, Debug, Default)]
pub struct Subscores {
    pub matchup: f64,
    pub synergy: f64,
    pub damage: f64,
    pub meta: f64,
}

#[derive(Clone, Debug)]
pub struct SideBlock {
    pub picks: [Option<String>; 5],
    pub picks_ordered: Vec<Option<String>>,
    pub damage: Damage,
    pub damage_score: DamageScore,
    pub synergy: Synergy,
    pub matchup: Matchup,
    pub meta: MetaBlk,
    pub subscores: Subscores,
    pub overall: f64,
    pub grade: String,
    pub complete: bool,
}

#[derive(Clone, Debug)]
pub struct Evaluation {
    pub blue: SideBlock,
    pub red: SideBlock,
    pub weights: Weights,
    pub bans: Vec<String>,
    pub complete: bool,
}

pub fn grade_for(overall: f64) -> String {
    for (th, g) in GRADES {
        if overall >= th {
            return g.to_string();
        }
    }
    "F".to_string()
}

pub struct DraftLab {
    pub assets: Arc<Assets>,
    pub calib: LabCalib,
}

impl DraftLab {
    pub fn new(assets: Arc<Assets>) -> DraftLab {
        let calib = LabCalib::from_meta(&assets.meta);
        DraftLab { assets, calib }
    }

    pub fn weights(&self) -> &Weights {
        &self.calib.weights
    }

    // ------------------------------------------------------------ hasar
    pub fn team_damage(&self, team: &[i64; 5]) -> Damage {
        let a = &self.assets;
        let mut w = [0.0f64; 5];
        let mut d = [[0.0f64; 4]; 5];
        for r in 0..5 {
            let c = team[r];
            if c > 0 {
                let c = c as usize;
                for j in 0..4 {
                    d[r][j] = a.damage[(c * 5 + r) * 4 + j] as f64;
                }
                w[r] = d[r][3];
            }
        }
        let wsum: f64 = w.iter().sum();
        let wn = wsum.max(1e-9);
        let mut ad: f64 = (0..5).map(|r| w[r] * d[r][0]).sum::<f64>() / wn;
        let mut ap: f64 = (0..5).map(|r| w[r] * d[r][1]).sum::<f64>() / wn;
        let mut tr: f64 = (0..5).map(|r| w[r] * d[r][2]).sum::<f64>() / wn;
        let s = (ad + ap + tr).max(1e-9);
        ad /= s;
        ap /= s;
        tr /= s;
        let mix = 1.0 - (ad - ap).abs();
        let max_share = ad.max(ap);
        let minority = ad.min(ap);
        let mut ent = 0.0f64;
        for p in [ad, ap] {
            if p > 0.0 {
                ent -= p * p.ln();
            }
        }
        let ent = if ent != 0.0 { ent / std::f64::consts::LN_2 } else { 0.0 };
        let adc: Vec<f64> = (0..5).map(|r| if team[r] > 0 { w[r] * d[r][0] } else { 0.0 }).collect();
        let apc: Vec<f64> = (0..5).map(|r| if team[r] > 0 { w[r] * d[r][1] } else { 0.0 }).collect();
        let eff_ad = adc.iter().sum::<f64>().powi(2) / adc.iter().map(|x| x * x).sum::<f64>().max(1e-9);
        let eff_ap = apc.iter().sum::<f64>().powi(2) / apc.iter().map(|x| x * x).sum::<f64>().max(1e-9);
        let mut hybrid = 0i64;
        let mut champions = Vec::new();
        for r in 0..5 {
            let c = team[r];
            if c <= 0 {
                continue;
            }
            if d[r][0] > 0.25 && d[r][1] > 0.25 {
                hybrid += 1;
            }
            champions.push(DamageChamp {
                role: ROLES[r],
                champion: a.champ_name(c as usize),
                index: c as usize,
                ad: d[r][0],
                ap: d[r][1],
                true_d: d[r][2],
                share: d[r][3],
            });
        }
        Damage { ad, ap, true_d: tr, mix, max_share, minority, entropy: ent, eff_ad, eff_ap, hybrid, champions, weight_sum: wsum }
    }

    pub fn damage_score_stats(&self, ad: f64, ap: f64, tr: f64, max_share: f64, minority: f64, eff_ad: f64, eff_ap: f64) -> DamageScore {
        let minority_score = clip01((minority - 0.12) / (0.38 - 0.12));
        let extreme = clip01((max_share - 0.65) / (0.90 - 0.65));
        let eff_minority = eff_ad.min(eff_ap);
        let diversity = clip01((eff_minority - 1.0) / 1.0);
        let true_bonus = clip01(tr / 0.12);
        let s01 = 0.50 * minority_score + 0.20 * (1.0 - extreme) + 0.20 * diversity + 0.10 * true_bonus;
        let label = if minority >= 0.36 {
            "dengeli"
        } else if minority >= 0.22 {
            "hafif dengesiz"
        } else if minority >= 0.14 {
            "belirgin tek yönlü"
        } else {
            "tek tip (riskli)"
        };
        let dominant = if ad >= ap { "AD" } else { "AP" };
        DamageScore {
            score: 100.0 * s01,
            minority_score,
            extreme_penalty: extreme,
            diversity,
            true_bonus,
            label,
            dominant,
        }
    }

    pub fn damage_score(&self, dmg: &Damage) -> DamageScore {
        self.damage_score_stats(dmg.ad, dmg.ap, dmg.true_d, dmg.max_share, dmg.minority, dmg.eff_ad, dmg.eff_ap)
    }

    // ------------------------------------------------------------ yapısal
    pub fn team_structure(&self, team: &[i64; 5]) -> Structure {
        let a = &self.assets;
        let mut v = [[0.0f64; 5]; 5];
        let mut filled = [false; 5];
        for r in 0..5 {
            let c = team[r];
            filled[r] = c > 0;
            let c = c.max(0) as usize;
            for j in 0..5 {
                v[r][j] = a.structural[(c * 5 + r) * 5 + j] as f64;
            }
        }
        let cc: f64 = (0..5).filter(|&r| filled[r]).map(|r| v[r][0]).sum();
        let any_front_role = filled[0] || filled[1] || filled[4];
        let frontline = if any_front_role { (v[0][1] + v[1][1] + v[4][1]) / 3.0 } else { 0.0 };
        let peel: f64 = (0..5).filter(|&r| filled[r]).map(|r| v[r][2]).sum();
        let vision: f64 = (0..5).filter(|&r| filled[r]).map(|r| v[r][3]).sum();
        let mut dmg_vals: Vec<f64> = (0..5).filter(|&r| filled[r]).map(|r| v[r][4]).collect();
        let dmg = if dmg_vals.is_empty() {
            0.0
        } else {
            dmg_vals.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
            let start = dmg_vals.len().saturating_sub(3);
            dmg_vals[start..].iter().sum()
        };
        let front_count = [0usize, 1, 4].iter().filter(|&&r| v[r][1] > 0.18).count() as i64;
        let engage_champs = (0..5).filter(|&r| filled[r] && v[r][0] > 0.5).count() as i64;
        let mut champions = Vec::new();
        for r in 0..5 {
            let c = team[r];
            if c <= 0 {
                continue;
            }
            champions.push(StructChamp {
                role: ROLES[r],
                champion: a.champ_name(c as usize),
                index: c as usize,
                cc_z: v[r][0],
                tank_z: v[r][1],
                peel_z: v[r][2],
                vision_z: v[r][3],
                dmg_z: v[r][4],
            });
        }
        Structure { cc, frontline, peel, vision, dmg, front_count, engage_champs, champions }
    }

    pub fn pct_attr(&self, attr: &str, value: f64) -> f64 {
        let idx = match attr {
            "cc" => 0,
            "frontline" => 1,
            "peel" => 2,
            "vision" => 3,
            "dmg" => 4,
            _ => 0,
        };
        Assets::pct_interp(&self.calib.structural[idx], value).clamp(0.0, 1.0)
    }

    pub fn structure_percentiles_stats(&self, cc: f64, frontline: f64, peel: f64, vision: f64, dmg: f64) -> Percentiles {
        Percentiles {
            frontline: self.pct_attr("frontline", frontline),
            cc: self.pct_attr("cc", cc),
            peel: self.pct_attr("peel", peel),
            vision: self.pct_attr("vision", vision),
            dmg: self.pct_attr("dmg", dmg),
        }
    }

    pub fn synergy_stats_score(&self, cc: f64, frontline: f64, peel: f64, vision: f64, dmg_sum: f64, pair_sum: f64, pair_obs: f64) -> Synergy {
        let sp = self.structure_percentiles_stats(cc, frontline, peel, vision, dmg_sum);
        let base = 0.30 * sp.frontline + 0.25 * sp.cc + 0.20 * sp.peel + 0.15 * sp.dmg + 0.10 * sp.vision;
        let mut gaps = 0.0;
        for (k, w) in [("frontline", 0.45), ("cc", 0.40), ("peel", 0.30), ("dmg", 0.30)] {
            let v = sp.get(k);
            if v < 0.25 {
                gaps += (0.25 - v) * w;
            }
        }
        let harmony01 = clip01(base - gaps);
        let mut pair_pct = Assets::pct_interp(&self.calib.pair_percentiles, pair_sum).clamp(0.0, 1.0);
        let conf = (pair_obs / 500.0).min(1.0);
        pair_pct = 0.5 + (pair_pct - 0.5) * conf;
        let s01 = 0.65 * harmony01 + 0.35 * pair_pct;
        let gaps_list: Vec<&'static str> = ["frontline", "cc", "peel", "dmg"]
            .iter()
            .filter(|&&k| sp.get(k) < 0.25)
            .copied()
            .collect();
        Synergy {
            score: 100.0 * s01,
            harmony: harmony01,
            pair_pct,
            percentiles: sp,
            gaps: gaps_list,
            ..Default::default()
        }
    }

    pub fn pair_synergy(&self, team: &[i64; 5]) -> PairSyn {
        let a = &self.assets;
        let c1 = a.n_champ + 1;
        let ids: Vec<usize> = team.iter().filter(|&&c| c > 0).map(|&c| c as usize).collect();
        let mut pairs = Vec::new();
        let mut total = 0.0;
        let mut n_obs = 0i64;
        for i in 0..ids.len() {
            for j in (i + 1)..ids.len() {
                let (lo, hi) = if ids[i] < ids[j] { (ids[i], ids[j]) } else { (ids[j], ids[i]) };
                let s = a.pair_score[lo * c1 + hi];
                let n = a.pair_counts[lo * c1 + hi] as i64;
                total += s;
                n_obs += n;
                pairs.push((lo, hi, s, n));
            }
        }
        pairs.sort_by(|p, q| {
            let ka = if p.3 >= 30 { -p.2.abs() } else { 0.0 };
            let kb = if q.3 >= 30 { -q.2.abs() } else { 0.0 };
            ka.partial_cmp(&kb).unwrap_or(std::cmp::Ordering::Equal)
        });
        let mut top = Vec::new();
        for (lo, hi, s, n) in pairs {
            if n < 30 {
                continue;
            }
            top.push(PairTop { a: a.champ_name(lo), b: a.champ_name(hi), score: s, n });
            if top.len() >= 4 {
                break;
            }
        }
        let n_ids = ids.len() as i64;
        PairSyn { sum: total, n_pairs: n_ids * (n_ids - 1) / 2, obs: n_obs, top }
    }

    pub fn archetype(&self, team: &[i64; 5], sp: &Percentiles) -> String {
        let a = &self.assets;
        let mut assassins = 0;
        let mut tanks = 0;
        for &c in team {
            if c <= 0 {
                continue;
            }
            for t in &a.champ_tag_sets[c as usize] {
                if t == "Assassin" {
                    assassins += 1;
                }
                if t == "Tank" {
                    tanks += 1;
                }
            }
        }
        if sp.frontline > 0.6 && sp.cc > 0.55 {
            "engage / teamfight".to_string()
        } else if sp.peel > 0.6 && sp.frontline < 0.5 {
            "protect the carry".to_string()
        } else if assassins >= 2 && sp.cc > 0.5 {
            "dive / burst".to_string()
        } else if sp.frontline < 0.2 {
            "poke / kırılgan".to_string()
        } else if tanks >= 2 {
            "front-to-back".to_string()
        } else {
            "dengeli / standart".to_string()
        }
    }

    pub fn synergy_score(&self, team: &[i64; 5]) -> Synergy {
        let st = self.team_structure(team);
        let pair = self.pair_synergy(team);
        let mut out = self.synergy_stats_score(st.cc, st.frontline, st.peel, st.vision, st.dmg, pair.sum, pair.obs as f64);
        out.archetype = self.archetype(team, &out.percentiles);
        if st.front_count == 0 && !out.gaps.contains(&"frontline") {
            out.gaps.push("frontline");
        }
        if st.engage_champs == 0 && !out.gaps.contains(&"cc") {
            out.gaps.push("cc");
        }
        out.structure = st;
        out.pair = pair;
        out
    }

    // ------------------------------------------------------------ eşleşme
    pub fn lane_probs(&self, gd: f64) -> [f64; 3] {
        self.assets.lane_probs(gd)
    }

    pub fn matchup_role(&self, role_i: usize, a_i: usize, b_i: usize) -> MatchupRole {
        let a = &self.assets;
        let c1 = a.n_champ + 1;
        let gd = a.intercept[role_i] + a.rating[role_i * c1 + a_i] - a.rating[role_i * c1 + b_i]
            + a.counter[(role_i * c1 + a_i) * c1 + b_i];
        let p = self.lane_probs(gd);
        MatchupRole {
            role: ROLES[role_i],
            a: a_i,
            b: b_i,
            gold: gd,
            probs: p,
            n: a.matchup_counts[(role_i * c1 + a_i) * c1 + b_i] as i64,
            known: true,
            enemy: None,
            champion: String::new(),
            win_prob: p[0],
            even_prob: p[1],
            loss_prob: p[2],
            p20: 0.0,
        }
    }

    pub fn lab_role_pool(&self, role_i: usize) -> Vec<usize> {
        self.assets.role_pool(role_i, 0.012, 28)
    }

    pub fn blind_matchup(&self, role_i: usize, a_i: usize) -> MatchupRole {
        let pool = self.lab_role_pool(role_i);
        if pool.is_empty() {
            let p = self.lane_probs(0.0);
            return MatchupRole {
                role: ROLES[role_i],
                a: a_i,
                b: 0,
                gold: 0.0,
                probs: p,
                n: 0,
                known: false,
                enemy: None,
                champion: String::new(),
                win_prob: p[0],
                even_prob: p[1],
                loss_prob: p[2],
                p20: 0.0,
            };
        }
        let as_ = &self.assets;
        let c1 = as_.n_champ + 1;
        let gds: Vec<f64> = pool
            .iter()
            .map(|&b| {
                as_.intercept[role_i] + as_.rating[role_i * c1 + a_i] - as_.rating[role_i * c1 + b]
                    + as_.counter[(role_i * c1 + a_i) * c1 + b]
            })
            .collect();
        let wraw: Vec<f64> = pool.iter().map(|&c| as_.role_prob[c * 5 + role_i].max(1e-9)).collect();
        let wsum: f64 = wraw.iter().sum();
        let mean_gd: f64 = gds.iter().zip(wraw.iter()).map(|(g, w)| g * w).sum::<f64>() / wsum;
        let p20 = percentile20(&gds);
        let p = self.lane_probs(mean_gd);
        MatchupRole {
            role: ROLES[role_i],
            a: a_i,
            b: 0,
            gold: mean_gd,
            probs: p,
            n: pool.len() as i64,
            known: false,
            enemy: None,
            champion: String::new(),
            win_prob: p[0],
            even_prob: p[1],
            loss_prob: p[2],
            p20,
        }
    }

    pub fn meta_score(&self, team: &[i64; 5]) -> MetaBlk {
        let a = &self.assets;
        let mut vals = Vec::new();
        let mut champions = Vec::new();
        for r in 0..5 {
            let c = team[r];
            if c > 0 {
                let v = a.meta_prof[c as usize * 5 + r] as f64;
                vals.push(v);
                champions.push(MetaChamp { role: ROLES[r], champion: a.champ_name(c as usize), meta: v });
            }
        }
        let mean = if vals.is_empty() { 0.0 } else { vals.iter().sum::<f64>() / vals.len() as f64 };
        MetaBlk { score: (50.0 + 20.0 * mean).clamp(0.0, 100.0), mean, champions }
    }

    pub fn matchup_block(&self, own: &[i64; 5], opp: &[i64; 5]) -> Matchup {
        let a = &self.assets;
        let mut details = Vec::new();
        let mut gds = Vec::new();
        for r in 0..R {
            let ca = own[r];
            if ca <= 0 {
                continue;
            }
            let cb = opp[r];
            let mut m = if cb > 0 {
                let mut m = self.matchup_role(r, ca as usize, cb as usize);
                m.known = true;
                m.enemy = Some(a.champ_name(cb as usize));
                m
            } else {
                let mut m = self.blind_matchup(r, ca as usize);
                m.known = false;
                m.enemy = None;
                m
            };
            m.champion = a.champ_name(ca as usize);
            gds.push(m.gold);
            details.push(m);
        }
        if gds.is_empty() {
            return Matchup { score: 50.0, mean_gd: 0.0, min_gd: 0.0, mean_pct: 0.5, min_pct: 0.5, raw_pct: 0.5, roles: details };
        }
        let mean_gd = gds.iter().sum::<f64>() / gds.len() as f64;
        let min_gd = gds.iter().cloned().fold(f64::INFINITY, f64::min);
        let mean_pct = Assets::pct_interp(&self.calib.matchup_mean, mean_gd).clamp(0.0, 1.0);
        let min_pct = Assets::pct_interp(&self.calib.matchup_min, min_gd).clamp(0.0, 1.0);
        let raw = 0.8 * mean_pct + 0.2 * min_pct;
        let score = 100.0 * (0.5 + 0.6 * (raw - 0.5));
        Matchup { score, mean_gd, min_gd, mean_pct, min_pct, raw_pct: raw, roles: details }
    }

    pub fn side_block(&self, arr: &[i64; 5], opp: &[i64; 5]) -> SideBlock {
        let a = &self.assets;
        let dmg = self.team_damage(arr);
        let dsc = self.damage_score(&dmg);
        let syn = self.synergy_score(arr);
        let mt = self.matchup_block(arr, opp);
        let meta = self.meta_score(arr);
        let w = &self.calib.weights;
        let overall = w.matchup * mt.score + w.synergy * syn.score + w.damage * dsc.score + w.meta * meta.score;
        let grade = grade_for(overall);
        let mut picks: [Option<String>; 5] = Default::default();
        for r in 0..5 {
            picks[r] = if arr[r] > 0 { Some(a.champ_name(arr[r] as usize)) } else { None };
        }
        let picks_ordered = picks.to_vec();
        let complete = arr.iter().all(|&c| c > 0);
        let subscores = Subscores { matchup: mt.score, synergy: syn.score, damage: dsc.score, meta: meta.score };
        SideBlock { picks, picks_ordered, damage: dmg, damage_score: dsc, synergy: syn, matchup: mt, meta, subscores, overall, grade, complete }
    }

    pub fn evaluate(&self, blue: &[i64; 5], red: &[i64; 5], bans: &[usize]) -> Result<Evaluation, String> {
        self.assets.check_unique(blue, red, bans)?;
        let bb = self.side_block(blue, red);
        let rb = self.side_block(red, blue);
        let mut ban_names: Vec<String> = bans.iter().map(|&c| self.assets.champ_name(c)).collect();
        ban_names.sort();
        let complete = bb.complete && rb.complete;
        Ok(Evaluation { blue: bb, red: rb, weights: self.calib.weights.clone(), bans: ban_names, complete })
    }

    // ------------------------------------------------------------ JSON
    pub fn side_json(&self, b: &SideBlock) -> Value {
        let a = &self.assets;
        let picks: serde_json::Map<String, Value> = ROLES
            .iter()
            .enumerate()
            .map(|(r, &rn)| (rn.to_string(), json!(b.picks[r])))
            .collect();
        let subs = &b.subscores;
        json!({
            "picks": picks,
            "picks_ordered": b.picks_ordered,
            "overall": b.overall,
            "grade": b.grade,
            "subscores": {"matchup": subs.matchup, "synergy": subs.synergy, "damage": subs.damage, "meta": subs.meta},
            "damage": {"ad": b.damage.ad, "ap": b.damage.ap, "true": b.damage.true_d,
                        "minority": b.damage.minority, "label": b.damage_score.label},
            "archetype": b.synergy.archetype,
            "gaps": b.synergy.gaps,
            "complete": b.complete,
        })
    }

    pub fn quality_side_json(&self, b: &SideBlock) -> Value {
        let mut v = self.side_json(b);
        // quality_for_side ek alanları: damage label vs. zaten var
        v.as_object_mut().unwrap().remove("complete");
        v
    }

    pub fn evaluation_json(&self, ev: &Evaluation) -> Value {
        let blue = self.side_block_full_json(&ev.blue, ev);
        let red = self.side_block_full_json(&ev.red, ev);
        json!({
            "blue": blue, "red": red,
            "blue_grade": ev.blue.grade, "red_grade": ev.red.grade,
            "blue_overall": ev.blue.overall, "red_overall": ev.red.overall,
            "weights": {"matchup": ev.weights.matchup, "synergy": ev.weights.synergy,
                         "damage": ev.weights.damage, "meta": ev.weights.meta},
            "bans": ev.bans, "complete": ev.complete,
        })
    }

    fn side_block_full_json(&self, b: &SideBlock, _ev: &Evaluation) -> Value {
        let d = &b.damage;
        let ds = &b.damage_score;
        let syn = &b.synergy;
        let st = &syn.structure;
        let mt = &b.matchup;
        let mut v = self.side_json(b);
        let o = v.as_object_mut().unwrap();
        o.insert(
            "damage".into(),
            json!({
                "ad": d.ad, "ap": d.ap, "true": d.true_d, "mix": d.mix, "max_share": d.max_share,
                "minority": d.minority, "entropy": d.entropy, "eff_ad": d.eff_ad, "eff_ap": d.eff_ap,
                "hybrid": d.hybrid, "weight_sum": d.weight_sum,
                "champions": d.champions.iter().map(|c| json!({
                    "role": c.role, "champion": c.champion, "index": c.index,
                    "ad": c.ad, "ap": c.ap, "true": c.true_d, "share": c.share})).collect::<Vec<_>>(),
            }),
        );
        o.insert(
            "damage_score".into(),
            json!({"score": ds.score, "minority_score": ds.minority_score,
                    "extreme_penalty": ds.extreme_penalty, "diversity": ds.diversity,
                    "true_bonus": ds.true_bonus, "label": ds.label, "dominant": ds.dominant}),
        );
        o.insert(
            "synergy".into(),
            json!({
                "score": syn.score, "harmony": syn.harmony, "pair_pct": syn.pair_pct,
                "percentiles": {"frontline": syn.percentiles.frontline, "cc": syn.percentiles.cc,
                                 "peel": syn.percentiles.peel, "vision": syn.percentiles.vision,
                                 "dmg": syn.percentiles.dmg},
                "gaps": syn.gaps, "archetype": syn.archetype,
                "structure": {"cc": st.cc, "frontline": st.frontline, "peel": st.peel,
                               "vision": st.vision, "dmg": st.dmg, "front_count": st.front_count,
                               "engage_champs": st.engage_champs},
                "pair": {"sum": syn.pair.sum, "n_pairs": syn.pair.n_pairs, "obs": syn.pair.obs,
                          "top": syn.pair.top.iter().map(|t| json!({"a": t.a, "b": t.b, "score": t.score, "n": t.n})).collect::<Vec<_>>()},
            }),
        );
        o.insert(
            "matchup".into(),
            json!({
                "score": mt.score, "mean_gd": mt.mean_gd, "min_gd": mt.min_gd,
                "mean_pct": mt.mean_pct, "min_pct": mt.min_pct, "raw_pct": mt.raw_pct,
                "roles": mt.roles.iter().map(|r| json!({
                    "role": r.role, "a": r.a, "b": r.b, "gold": r.gold,
                    "probs": {"blue": r.probs[0], "even": r.probs[1], "red": r.probs[2]},
                    "n": r.n, "known": r.known, "enemy": r.enemy, "champion": r.champion,
                    "win_prob": r.win_prob, "even_prob": r.even_prob, "loss_prob": r.loss_prob, "p20": r.p20
                })).collect::<Vec<_>>(),
            }),
        );
        o.insert(
            "meta".into(),
            json!({"score": b.meta.score, "mean": b.meta.mean,
                    "champions": b.meta.champions.iter().map(|c| json!({"role": c.role, "champion": c.champion, "meta": c.meta})).collect::<Vec<_>>()}),
        );
        v
    }
}

fn percentile20(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut v = values.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = v.len();
    let pos = 0.2 * (n as f64 - 1.0);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    if lo == hi {
        v[lo]
    } else {
        v[lo] + (pos - lo as f64) * (v[hi] - v[lo])
    }
}
