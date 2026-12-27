//! DraftLab v2 motoru (draft_v2/draftlab/drafter.py + adapter DraftV2Adapter portu):
//! hasar dengesi kısıtlı beam-search drafter + çok kriterli kalite değerlendiricisi.
#![allow(dead_code)]

use std::collections::HashSet;
use std::sync::Arc;

use serde_json::{json, Map, Value};

use crate::assets::{Assets, ROLES, R};
use crate::lab::{DraftLab, Evaluation, SideBlock};

struct Ctx {
    gd: Vec<f64>,    // 5 x (C+1)
    p20: Vec<f64>,   // 5 x (C+1)
    probs: Vec<[f64; 3]>, // 5 x (C+1)
    role_mean_gd: [f64; 5],
}

struct Surrogate {
    total: f64,
    matchup: f64,
    synergy: f64,
    damage: f64,
    meta: f64,
    minority: f64,
    ad: f64,
    ap: f64,
    true_d: f64,
    frontline_pct: f64,
    cc_pct: f64,
    mean_gd: f64,
    min_gd: f64,
}

pub struct DraftV2Engine {
    pub lab: DraftLab,
    pub pools: [Vec<usize>; 5],
    pub pool_w: [Vec<f64>; 5],
    pub pool_dmg: [[f64; 4]; 5],
    pub pool_struct: [[f64; 5]; 5],
    pub pool_meta: [f64; 5],
    pub role_mean_gd: [f64; 5],
    pub pair_pool: Vec<f64>,      // (C+1) x 5
    pub pair_pool_pool: [[f64; 5]; 5],
}

impl DraftV2Engine {
    pub fn new(assets: Arc<Assets>) -> DraftV2Engine {
        let lab = DraftLab::new(assets);
        let c1 = lab.assets.n_champ + 1;
        let mut pools: [Vec<usize>; 5] = Default::default();
        let mut pool_w: [Vec<f64>; 5] = Default::default();
        let mut pool_dmg = [[0.0f64; 4]; 5];
        let mut pool_struct = [[0.0f64; 5]; 5];
        let mut pool_meta = [0.0f64; 5];
        let mut role_mean_gd = [0.0f64; 5];
        let mut pair_pool = vec![0.0f64; c1 * 5];
        let mut pair_pool_pool = [[0.0f64; 5]; 5];
        for ri in 0..5 {
            pools[ri] = lab.assets.role_pool(ri, 0.012, 28);
            if pools[ri].is_empty() {
                pools[ri] = (1..=lab.assets.n_champ).collect();
            }
            let raw: Vec<f64> = pools[ri].iter().map(|&c| lab.assets.role_prob[c * 5 + ri]).collect();
            let sum: f64 = raw.iter().sum();
            let w: Vec<f64> = raw.iter().map(|x| x / sum).collect();
            for (k, &c) in pools[ri].iter().enumerate() {
                for j in 0..4 {
                    pool_dmg[ri][j] += w[k] * lab.assets.damage[(c * 5 + ri) * 4 + j] as f64;
                }
                for j in 0..5 {
                    pool_struct[ri][j] += w[k] * lab.assets.structural[(c * 5 + ri) * 5 + j] as f64;
                }
                pool_meta[ri] += w[k] * lab.assets.meta_prof[c * 5 + ri] as f64;
            }
            let mut gsum = 0.0;
            for &c in &pools[ri] {
                gsum += lab.blind_matchup(ri, c).gold;
            }
            role_mean_gd[ri] = gsum / pools[ri].len() as f64;
            // pair_pool[c, ri] = Σ_b pair_score[c][b] * w_b
            for c in 0..c1 {
                let mut acc = 0.0;
                for (k, &b) in pools[ri].iter().enumerate() {
                    acc += lab.assets.pair_score[c * c1 + b] * w[k];
                }
                pair_pool[c * 5 + ri] = acc;
            }
            pool_w[ri] = w;
        }
        for ri in 0..5 {
            for rj in 0..5 {
                let mut acc = 0.0;
                for (ka, &a) in pools[ri].iter().enumerate() {
                    for (kb, &b) in pools[rj].iter().enumerate() {
                        acc += pool_w[ri][ka] * lab.assets.pair_score[a * c1 + b] * pool_w[rj][kb];
                    }
                }
                pair_pool_pool[ri][rj] = acc;
            }
        }
        DraftV2Engine { lab, pools, pool_w, pool_dmg, pool_struct, pool_meta, role_mean_gd, pair_pool, pair_pool_pool }
    }

    fn context(&self, enemy: &[i64; 5]) -> Ctx {
        let c1 = self.lab.assets.n_champ + 1;
        let mut gd = vec![0.0f64; 5 * c1];
        let mut p20 = vec![0.0f64; 5 * c1];
        let mut probs = vec![[0.0f64; 3]; 5 * c1];
        let mut role_mean = [0.0f64; 5];
        for ri in 0..5 {
            let b = enemy[ri];
            let pool = &self.pools[ri];
            if b > 0 {
                for &c in pool {
                    let m = self.lab.matchup_role(ri, c, b as usize);
                    gd[ri * c1 + c] = m.gold;
                    p20[ri * c1 + c] = m.gold;
                    probs[ri * c1 + c] = m.probs;
                }
                let mut acc = 0.0;
                for (k, &c) in pool.iter().enumerate() {
                    acc += self.pool_w[ri][k] * gd[ri * c1 + c];
                }
                role_mean[ri] = acc;
            } else {
                for &c in pool {
                    let m = self.lab.blind_matchup(ri, c);
                    gd[ri * c1 + c] = m.gold;
                    p20[ri * c1 + c] = m.p20;
                    probs[ri * c1 + c] = m.probs;
                }
                role_mean[ri] = self.role_mean_gd[ri];
            }
        }
        Ctx { gd, p20, probs, role_mean_gd: role_mean }
    }

    fn fit_penalty(&self, assign: &[i64; 5]) -> f64 {
        let a = &self.lab.assets;
        let mut pen = 0.0;
        for ri in 0..5 {
            let c = assign[ri];
            if c <= 0 {
                continue;
            }
            let share = a.role_prob[c as usize * 5 + ri];
            if share < 0.025 {
                pen += ((0.025 - share) / 0.025 * 8.0).min(8.0);
            }
            if !a.role_affinity(c as usize, ri) {
                pen += 6.0;
            }
        }
        pen
    }

    fn balance_penalty(&self, minority: f64, front_pct: f64, cc_pct: f64) -> f64 {
        let mut pen = 0.0;
        if minority < 0.10 {
            pen += 32.0;
        } else if minority < 0.16 {
            pen += 14.0;
        } else if minority < 0.20 {
            pen += 5.0;
        }
        if front_pct < 0.10 {
            pen += 5.0;
        }
        if cc_pct < 0.10 {
            pen += 3.0;
        }
        pen
    }

    fn surrogate(&self, assign: &[i64; 5], ctx: &Ctx, empty: &[usize]) -> Surrogate {
        let lab = &self.lab;
        let a = &lab.assets;
        let c1 = a.n_champ + 1;
        let mut dmg_rows = [[0.0f64; 4]; 5];
        let mut st_rows = [[0.0f64; 5]; 5];
        let mut meta_vals = Vec::new();
        let mut gds = Vec::new();
        let mut ids: Vec<usize> = Vec::new();
        for ri in 0..5 {
            let c = assign[ri];
            if c > 0 {
                let c = c as usize;
                for j in 0..4 {
                    dmg_rows[ri][j] = a.damage[(c * 5 + ri) * 4 + j] as f64;
                }
                for j in 0..5 {
                    st_rows[ri][j] = a.structural[(c * 5 + ri) * 5 + j] as f64;
                }
                meta_vals.push(a.meta_prof[c * 5 + ri] as f64);
                gds.push(ctx.gd[ri * c1 + c]);
                ids.push(c);
            } else {
                dmg_rows[ri] = self.pool_dmg[ri];
                st_rows[ri] = self.pool_struct[ri];
                meta_vals.push(self.pool_meta[ri]);
                gds.push(ctx.role_mean_gd[ri]);
            }
        }
        // hasar
        let w = [dmg_rows[0][3], dmg_rows[1][3], dmg_rows[2][3], dmg_rows[3][3], dmg_rows[4][3]];
        let wn = w.iter().sum::<f64>().max(1e-9);
        let mut ad: f64 = (0..5).map(|r| w[r] * dmg_rows[r][0]).sum::<f64>() / wn;
        let mut ap: f64 = (0..5).map(|r| w[r] * dmg_rows[r][1]).sum::<f64>() / wn;
        let mut tr: f64 = (0..5).map(|r| w[r] * dmg_rows[r][2]).sum::<f64>() / wn;
        let s = (ad + ap + tr).max(1e-9);
        ad /= s;
        ap /= s;
        tr /= s;
        let adc: Vec<f64> = (0..5).map(|r| w[r] * dmg_rows[r][0]).collect();
        let apc: Vec<f64> = (0..5).map(|r| w[r] * dmg_rows[r][1]).collect();
        let eff_ad = adc.iter().sum::<f64>().powi(2) / adc.iter().map(|x| x * x).sum::<f64>().max(1e-9);
        let eff_ap = apc.iter().sum::<f64>().powi(2) / apc.iter().map(|x| x * x).sum::<f64>().max(1e-9);
        let max_share = ad.max(ap);
        let minority = ad.min(ap);
        let dsc = lab.damage_score_stats(ad, ap, tr, max_share, minority, eff_ad, eff_ap);
        // yapısal
        let cc: f64 = (0..5).map(|r| st_rows[r][0]).sum();
        let front = (st_rows[0][1] + st_rows[1][1] + st_rows[4][1]) / 3.0;
        let peel: f64 = (0..5).map(|r| st_rows[r][2]).sum();
        let vision: f64 = (0..5).map(|r| st_rows[r][3]).sum();
        let mut dvals = [st_rows[0][4], st_rows[1][4], st_rows[2][4], st_rows[3][4], st_rows[4][4]];
        dvals.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
        let dmg_z = dvals[2] + dvals[3] + dvals[4];
        // pair sinerjisi
        let mut pair_sum = 0.0;
        for i in 0..ids.len() {
            for j in (i + 1)..ids.len() {
                let (lo, hi) = if ids[i] < ids[j] { (ids[i], ids[j]) } else { (ids[j], ids[i]) };
                pair_sum += a.pair_score[lo * c1 + hi];
            }
        }
        for &c in &ids {
            for &ru in empty {
                pair_sum += self.pair_pool[c * 5 + ru];
            }
        }
        for i in 0..empty.len() {
            for j in (i + 1)..empty.len() {
                pair_sum += self.pair_pool_pool[empty[i]][empty[j]];
            }
        }
        let syn = lab.synergy_stats_score(cc, front, peel, vision, dmg_z, pair_sum, 500.0);
        // matchup
        let mean_gd = gds.iter().sum::<f64>() / gds.len().max(1) as f64;
        let min_gd = gds.iter().cloned().fold(f64::INFINITY, f64::min);
        let mean_pct = Assets::pct_interp(&lab.calib.matchup_mean, mean_gd).clamp(0.0, 1.0);
        let min_pct = Assets::pct_interp(&lab.calib.matchup_min, min_gd).clamp(0.0, 1.0);
        let mt = 100.0 * (0.7 * mean_pct + 0.3 * min_pct);
        let meta = (50.0 + 20.0 * (meta_vals.iter().sum::<f64>() / meta_vals.len().max(1) as f64)).clamp(0.0, 100.0);
        let wts = &lab.calib.weights;
        let mut total = wts.matchup * mt + wts.synergy * syn.score + wts.damage * dsc.score + wts.meta * meta;
        total -= self.fit_penalty(assign);
        if minority < 0.10 {
            total -= 32.0;
        } else if minority < 0.16 {
            total -= 14.0;
        } else if minority < 0.20 {
            total -= 5.0;
        }
        if syn.percentiles.frontline < 0.10 {
            total -= 5.0;
        }
        if syn.percentiles.cc < 0.10 {
            total -= 3.0;
        }
        Surrogate {
            total,
            matchup: mt,
            synergy: syn.score,
            damage: dsc.score,
            meta,
            minority,
            ad,
            ap,
            true_d: tr,
            frontline_pct: syn.percentiles.frontline,
            cc_pct: syn.percentiles.cc,
            mean_gd,
            min_gd,
        }
    }

    pub fn evaluate(&self, blue: &[i64; 5], red: &[i64; 5], bans: &[usize]) -> Result<Value, String> {
        let lab = &self.lab;
        let ev = lab.evaluate(blue, red, bans)?;
        let w = &ev.weights;
        let mut out = json!({
            "blue": {}, "red": {},
            "estimated": !ev.complete,
            "details": {"engine": "draft_v2", "weights": {"matchup": w.matchup, "synergy": w.synergy, "damage": w.damage, "meta": w.meta}},
        });
        for (side, b) in [("blue", &ev.blue), ("red", &ev.red)] {
            let mut blk = lab.side_json(b);
            let o = blk.as_object_mut().unwrap();
            o.insert("win_prob".into(), Value::Null);
            o.insert("primary".into(), json!(b.overall));
            o.insert("notes".into(), json!(["Puan bir draft kalite endeksidir (0-100); mutlak kazanma olasılığı değildir."]));
            o.insert("details".into(), json!({"matchup_mean_gd": b.matchup.mean_gd, "archetype": b.synergy.archetype, "damage_minority": b.damage.minority}));
            out[side] = blk;
        }
        Ok(out)
    }

    fn unique_champs(st: &[i64; 5]) -> usize {
        let mut s: HashSet<i64> = HashSet::new();
        for &c in st {
            if c > 0 {
                s.insert(c);
            }
        }
        s.len()
    }

    pub fn complete(&self, blue: &[i64; 5], red: &[i64; 5], bans: &[usize], side: usize, alt_top: usize) -> Result<Value, String> {
        let lab = &self.lab;
        let a = &lab.assets;
        a.check_unique(blue, red, bans)?;
        let mut bn: Vec<usize> = bans.to_vec();
        bn.sort_unstable();
        bn.dedup();
        let (own, enemy) = if side == 0 { (*blue, *red) } else { (*red, *blue) };
        let ctx = self.context(&enemy);
        let empty: Vec<usize> = (0..5).filter(|&r| own[r] == 0).collect();
        let fixed_roles: Vec<usize> = (0..5).filter(|&r| own[r] > 0).collect();
        let beam_n = 140usize;
        let cand_n = 28usize;

        let mut beam: Vec<[i64; 5]> = vec![own];
        for (k, &r) in empty.iter().enumerate() {
            let remaining_after: Vec<usize> = empty[k + 1..].to_vec();
            let mut nxt: Vec<(f64, [i64; 5])> = Vec::new();
            for st in &beam {
                let mut used_st: HashSet<i64> = HashSet::new();
                for &c in st.iter().chain(enemy.iter()) {
                    if c > 0 {
                        used_st.insert(c);
                    }
                }
                for &b in &bn {
                    used_st.insert(b as i64);
                }
                let mut pool: Vec<usize> = self.pools[r].iter().copied().filter(|c| !used_st.contains(&(*c as i64))).take(cand_n).collect();
                if pool.is_empty() {
                    let mut order: Vec<usize> = (1..=a.n_champ).collect();
                    order.sort_by(|&x, &y| a.role_counts[y * 5 + r].partial_cmp(&a.role_counts[x * 5 + r]).unwrap_or(std::cmp::Ordering::Equal));
                    pool = order.into_iter().filter(|c| !used_st.contains(&(*c as i64))).take(cand_n.max(40)).collect();
                }
                if pool.is_empty() {
                    pool = (1..=a.n_champ).filter(|c| !used_st.contains(&(*c as i64))).take(cand_n.max(40)).collect();
                }
                for c in pool {
                    let mut st2 = *st;
                    st2[r] = c as i64;
                    let sc = self.surrogate(&st2, &ctx, &remaining_after);
                    nxt.push((sc.total, st2));
                }
            }
            nxt.sort_by(|x, y| y.0.partial_cmp(&x.0).unwrap_or(std::cmp::Ordering::Equal));
            beam = nxt.into_iter().take(beam_n).map(|(_, st)| st).collect();
        }

        let mut scored: Vec<(f64, [i64; 5], Evaluation)> = Vec::new();
        for st in &beam {
            if Self::unique_champs(st) < 5 {
                continue;
            }
            let (b, rd) = if side == 0 { (*st, enemy) } else { (enemy, *st) };
            let ev = match lab.evaluate(&b, &rd, &bn) {
                Ok(e) => e,
                Err(_) => continue,
            };
            let block = if side == 0 { &ev.blue } else { &ev.red };
            let syn = &block.synergy.percentiles;
            let sc = block.overall - self.fit_penalty(st) - self.balance_penalty(block.damage.minority, syn.frontline, syn.cc);
            scored.push((sc, *st, ev));
        }
        if scored.is_empty() {
            return Err("Uygun takım bulunamadı (aday havuzu çok dar).".to_string());
        }
        scored.sort_by(|x, y| y.0.partial_cmp(&x.0).unwrap_or(std::cmp::Ordering::Equal));
        let (_best_sc, best, ev) = scored[0].clone();

        // rol bazlı alternatifler (adapter biçimi)
        let mut alternatives = Map::new();
        for &r in &empty {
            let cur = best[r];
            let mut used_now: HashSet<i64> = HashSet::new();
            for &c in best.iter().chain(enemy.iter()) {
                if c > 0 {
                    used_now.insert(c);
                }
            }
            for &b in &bn {
                used_now.insert(b as i64);
            }
            let mut alts: Vec<(f64, Value)> = Vec::new();
            for &c in &self.pools[r] {
                if c as i64 == cur || used_now.contains(&(c as i64)) {
                    continue;
                }
                let mut st = best;
                st[r] = c as i64;
                let (b, rd) = if side == 0 { (st, enemy) } else { (enemy, st) };
                let ev2 = match lab.evaluate(&b, &rd, &bn) {
                    Ok(e) => e,
                    Err(_) => continue,
                };
                let bl = if side == 0 { &ev2.blue } else { &ev2.red };
                let sp = &bl.synergy.percentiles;
                let rank = bl.overall - self.fit_penalty(&st) - self.balance_penalty(bl.damage.minority, sp.frontline, sp.cc);
                alts.push((rank, json!({
                    "champion": a.champ_name(c), "index": c, "role": ROLES[r],
                    "score": bl.overall, "overall": bl.overall, "grade": bl.grade,
                    "win_prob": null, "delta": bl.overall - ev.blue.overall.max(ev.red.overall) * 0.0,
                    "minority": bl.damage.minority, "subscores": lab.side_json(bl)["subscores"], "role_affinity": true,
                })));
            }
            alts.sort_by(|x, y| y.0.partial_cmp(&x.0).unwrap_or(std::cmp::Ordering::Equal));
            let rows: Vec<Value> = alts.into_iter().take(alt_top).map(|(_, v)| v).collect();
            alternatives.insert(ROLES[r].to_string(), Value::Array(rows));
        }
        // delta'yı final overall'a göre düzelt
        let final_overall = if side == 0 { ev.blue.overall } else { ev.red.overall };
        for (_role, arr) in alternatives.iter_mut() {
            if let Some(list) = arr.as_array_mut() {
                for v in list.iter_mut() {
                    let ov = v["overall"].as_f64().unwrap_or(0.0);
                    v["delta"] = json!(ov - final_overall);
                }
            }
        }

        let block = if side == 0 { &ev.blue } else { &ev.red };
        // sabit pick'ler hasar dengesini kilitliyorsa denge önerisi
        let mut advice: Vec<(f64, Value)> = Vec::new();
        let cur_min = block.damage.minority;
        if !fixed_roles.is_empty() && cur_min < 0.26 {
            let sp0 = &block.synergy.percentiles;
            let cur_rank = block.overall - self.fit_penalty(&best) - self.balance_penalty(cur_min, sp0.frontline, sp0.cc);
            for &r in &fixed_roles {
                let cur = best[r];
                let mut used_now: HashSet<i64> = HashSet::new();
                for &c in best.iter().chain(enemy.iter()) {
                    if c > 0 {
                        used_now.insert(c);
                    }
                }
                for &b in &bn {
                    used_now.insert(b as i64);
                }
                used_now.remove(&cur);
                let mut cand_best: Option<(f64, Value)> = None;
                for &c in &self.pools[r] {
                    if c as i64 == cur || used_now.contains(&(c as i64)) {
                        continue;
                    }
                    if !a.role_affinity(c, r) {
                        continue;
                    }
                    let mut st = best;
                    st[r] = c as i64;
                    let (b, rd) = if side == 0 { (st, enemy) } else { (enemy, st) };
                    let ev3 = match lab.evaluate(&b, &rd, &bn) {
                        Ok(e) => e,
                        Err(_) => continue,
                    };
                    let bl = if side == 0 { &ev3.blue } else { &ev3.red };
                    let m3 = bl.damage.minority;
                    if m3 < cur_min + 0.03 {
                        continue;
                    }
                    let sp = &bl.synergy.percentiles;
                    let rank = bl.overall - self.fit_penalty(&st) - self.balance_penalty(m3, sp.frontline, sp.cc);
                    if rank < cur_rank - 3.5 {
                        continue;
                    }
                    let rec = json!({
                        "role": ROLES[r], "current": a.champ_name(cur as usize), "suggested": a.champ_name(c), "index": c,
                        "current_minority": cur_min, "new_minority": m3, "current_overall": block.overall,
                        "new_overall": bl.overall, "new_damage_score": bl.subscores.damage,
                    });
                    if cand_best.as_ref().map(|(bm, _)| m3 > *bm).unwrap_or(true) {
                        cand_best = Some((m3, rec));
                    }
                }
                if let Some((bm, rec)) = cand_best {
                    advice.push((bm - cur_min, rec));
                }
            }
            advice.sort_by(|x, y| y.0.partial_cmp(&x.0).unwrap_or(std::cmp::Ordering::Equal));
            advice.truncate(2);
        }
        let advice_json: Vec<Value> = advice.into_iter().map(|(_, v)| v).collect();

        let mut picks = Map::new();
        let mut picks_ordered = Vec::new();
        for r in 0..5 {
            let nm = a.champ_name(best[r] as usize);
            picks.insert(ROLES[r].to_string(), json!(nm));
            picks_ordered.push(json!(nm));
        }
        let mut side_block_json = lab.side_json(block);
        let subscores = side_block_json["subscores"].clone();
        side_block_json["picks"] = Value::Object(picks.clone());
        Ok(json!({
            "side": if side == 0 { "blue" } else { "red" },
            "picks": picks,
            "picks_ordered": picks_ordered,
            "overall": block.overall,
            "grade": block.grade,
            "subscores": subscores,
            "alternatives": alternatives,
            "advice": advice_json,
            "notes": ["DraftLab v2 beam search: hasar dengesi kısıtı ve kompozisyon kapsaması aranarak tamamlandı."],
            "details": {"engine": "draft_v2", "balance_advice": advice_json},
        }))
    }

    pub fn suggest_picks(&self, blue: &[i64; 5], red: &[i64; 5], bans: &[usize], side: usize, roles: Option<&[usize]>, top_k: usize) -> Result<Value, String> {
        let lab = &self.lab;
        let a = &lab.assets;
        a.check_unique(blue, red, bans)?;
        let mut bn: Vec<usize> = bans.to_vec();
        bn.sort_unstable();
        let (own, enemy) = if side == 0 { (*blue, *red) } else { (*red, *blue) };
        let ctx = self.context(&enemy);
        let mut used: HashSet<i64> = HashSet::new();
        for &c in blue.iter().chain(red.iter()) {
            if c > 0 {
                used.insert(c);
            }
        }
        for &b in &bn {
            used.insert(b as i64);
        }
        let empty: Vec<usize> = (0..5).filter(|&r| own[r] == 0).collect();
        let cand_n = 28usize;
        let role_list: Vec<usize> = roles.map(|r| r.to_vec()).unwrap_or_else(|| empty.clone());
        let mut out = Map::new();
        let base = if empty.is_empty() { 0.0 } else { self.surrogate(&own, &ctx, &empty).total };
        for &ri in &role_list {
            let rn = ROLES[ri];
            if own[ri] > 0 {
                out.insert(rn.to_string(), json!({"current": a.champ_name(own[ri] as usize), "candidates": []}));
                continue;
            }
            let mut cands: Vec<Value> = Vec::new();
            for &c in &self.pools[ri] {
                if used.contains(&(c as i64)) {
                    continue;
                }
                if cands.len() >= cand_n {
                    break;
                }
                let mut st = own;
                st[ri] = c as i64;
                let rest: Vec<usize> = empty.iter().copied().filter(|&r| r != ri).collect();
                let sc = self.surrogate(&st, &ctx, &rest);
                let m = if enemy[ri] > 0 { lab.matchup_role(ri, c, enemy[ri] as usize) } else { lab.blind_matchup(ri, c) };
                let overall_est = sc.total;
                let damage_type = if a.damage[(c * 5 + ri) * 4] >= a.damage[(c * 5 + ri) * 4 + 1] { "AD" } else { "AP" };
                cands.push(json!({
                    "champion": a.champ_name(c), "index": c, "champion_id": a.champ_id(c), "role": rn,
                    "score": overall_est, "overall": overall_est, "win_prob": m.probs[0],
                    "delta": overall_est - base,
                    "subscores": {"matchup": sc.matchup, "synergy": sc.synergy, "damage": sc.damage, "meta": sc.meta},
                    "damage_type": damage_type, "role_affinity": a.role_affinity(c, ri),
                    "reason": format!("Draft kalite tahmini {:.1}; lane kazanma olasılığı %{:.0}; {} ağırlıklı.", overall_est, 100.0 * m.probs[0], damage_type),
                }));
            }
            cands.sort_by(|x, y| y["overall"].as_f64().unwrap().partial_cmp(&x["overall"].as_f64().unwrap()).unwrap());
            cands.truncate(top_k);
            out.insert(rn.to_string(), json!({"current": null, "candidates": cands}));
        }
        Ok(Value::Object(out))
    }

    pub fn suggest_bans(&self, blue: &[i64; 5], red: &[i64; 5], bans: &[usize], side: usize, top_k: usize) -> Result<Vec<Value>, String> {
        let opp_side = 1 - side;
        let sug = self.suggest_picks(blue, red, bans, opp_side, None, 6)?;
        let mut best: Vec<(i64, Value)> = Vec::new();
        for (role, data) in sug.as_object().unwrap() {
            let cs = data["candidates"].as_array().unwrap();
            if cs.len() < 2 {
                continue;
            }
            let a = &cs[0];
            let b = &cs[1];
            let val = a["overall"].as_f64().unwrap() - b["overall"].as_f64().unwrap();
            let idx = a["index"].as_i64().unwrap();
            let rec = json!({
                "champion": a["champion"], "index": idx, "champion_id": a["champion_id"], "role": role,
                "ban_value": val, "opponent_gain": a["overall"], "replacement": b["champion"], "replacement_score": b["overall"],
                "reason": "DraftLab v2: rakibin en iyi seçeneği ile alternatifi arasındaki kalite farkı.",
            });
            if let Some(existing) = best.iter_mut().find(|(i, _)| *i == idx) {
                if val > existing.1["ban_value"].as_f64().unwrap() {
                    existing.1 = rec;
                }
            } else {
                best.push((idx, rec));
            }
        }
        best.sort_by(|x, y| y.1["ban_value"].as_f64().unwrap().partial_cmp(&x.1["ban_value"].as_f64().unwrap()).unwrap());
        Ok(best.into_iter().take(top_k).map(|(_, v)| v).collect())
    }
}

fn _unused(_: &SideBlock) {}
fn _unused_roles() -> &'static [&'static str; 5] { &ROLES }
const _R: usize = R;
