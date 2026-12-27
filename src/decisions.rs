//! Beş karar sistemi (draft_v3/draftkit/decisions.py portu):
//! Greedy, Minimax, MCTS, Uzman Sistem, TOPSIS + Pareto.
#![allow(dead_code)]

use std::sync::Arc;

use serde_json::{json, Map, Value};

use crate::assets::{Assets, ROLES};
use crate::drafter::{DraftBase, WinProbEngine};
use crate::lab::{Evaluation, SideBlock, Subscores};
use crate::models::concat;

// ---------------------------------------------------------------- ortak
pub fn decision_method_note(id: &str) -> String {
    match id {
        "ds_greedy" => "Açgözlü karar: her boş rol için marjinal kazanma olasılığı en yüksek aday, ardından koordinat tırmanışı.".to_string(),
        "ds_minimax" => "Minimaks karar: her aday için rakibin en iyi cevabı simüle edilir; en kötü durumdaki kazancı en yüksek aday seçilir.".to_string(),
        "ds_mcts" => "MCTS karar: adaylar UCB1 ile bütçelenir; her rollout kalan pick'leri rol popülerliğine göre rastgele tamamlar.".to_string(),
        "ds_expert" => "Uzman sistem karar: veri kalibreli eşiklerle sembolik kurallar ve rol uygunluğu vetosu uygulanır.".to_string(),
        "ds_topsis" => "TOPSIS karar: adaylar 6 kriterde normalize edilip ideal en iyi/en kötü çözüme uzaklıkla sıralanır; Pareto optimal adaylar işaretlenir.".to_string(),
        _ => String::new(),
    }
}

pub fn decision_name(id: &str) -> String {
    match id {
        "ds_greedy" => "Açgözlü Marjinal Değer".to_string(),
        "ds_minimax" => "Rakip Tepkili Minimaks".to_string(),
        "ds_mcts" => "MCTS — Monte Carlo Ağaç Araması".to_string(),
        "ds_expert" => "Kural Tabanlı Uzman Sistem".to_string(),
        "ds_topsis" => "TOPSIS — Çok Kriterli Karar".to_string(),
        _ => id.to_string(),
    }
}

type ExplainFn<'a> = dyn Fn(&Option<Evaluation>) -> [(Vec<String>, Value); 2] + 'a;

pub fn decision_evaluate(
    base: &DraftBase,
    id: &str,
    method_note: Option<&str>,
    explain: Option<&ExplainFn>,
    blue: &[i64; 5],
    red: &[i64; 5],
    bans: &[usize],
) -> Result<Value, String> {
    let a = &base.assets;
    let (ba, ra, bn) = base.parse(blue, red, bans)?;
    let est = ba.iter().any(|&c| c == 0) || ra.iter().any(|&c| c == 0);
    let (pb, pr) = if est { base.complete_pair(&ba, &ra, &bn)? } else { (ba, ra) };
    let picks = [concat(&pb, &pr)];
    let p_blue = base.oracle.as_ref().unwrap().predict_proba(a, &picks)[0];
    let lab = base.lab();
    let ev = lab.evaluate(&pb, &pr, &bn).ok();
    let extra: [(Vec<String>, Value); 2] = match explain {
        Some(f) => f(&ev),
        None => [(vec![], json!({})), (vec![], json!({}))],
    };
    let mut sides = Map::new();
    for (side_i, p) in [(0usize, p_blue), (1usize, 1.0 - p_blue)] {
        let side = if side_i == 0 { "blue" } else { "red" };
        let mut q = match &ev {
            Some(e) => lab.side_json(if side_i == 0 { &e.blue } else { &e.red }),
            None => json!({"picks": {}, "overall": null, "grade": null, "subscores": {}, "damage": null, "archetype": null, "gaps": [], "complete": false}),
        };
        let mut notes: Vec<String> = Vec::new();
        if est {
            notes.push("Kısmi draft: eksik roller rol havuzu varsayılanıyla dolduruldu.".to_string());
        }
        notes.extend(extra[side_i].0.clone());
        if let Some(mn) = method_note {
            if !mn.is_empty() {
                notes.push(mn.to_string());
            }
        }
        let o = q.as_object_mut().unwrap();
        o.insert("win_prob".into(), json!(p));
        o.insert("primary".into(), json!(100.0 * p));
        o.insert("notes".into(), json!(notes));
        o.insert("details".into(), extra[side_i].1.clone());
        sides.insert(side.to_string(), q);
    }
    for (side, arr) in [("blue", &ba), ("red", &ra)] {
        let mut picks = Map::new();
        for r in 0..5 {
            let nm = if arr[r] > 0 { json!(a.champ_name(arr[r] as usize)) } else { Value::Null };
            picks.insert(ROLES[r].to_string(), nm);
        }
        sides.get_mut(side).unwrap().as_object_mut().unwrap().insert("picks".into(), Value::Object(picks));
    }
    Ok(json!({
        "blue": sides["blue"], "red": sides["red"], "estimated": est,
        "details": {"engine": id},
    }))
}

/// Karar sistemleri için ortak ban önerisi: rakibin en iyi ve ikinci seçeneği arasındaki fark.
pub fn decision_suggest_bans(
    _base: &DraftBase,
    id: &str,
    name: &str,
    blue: &[i64; 5],
    red: &[i64; 5],
    bans: &[usize],
    side: usize,
    top_k: usize,
    suggest_picks: &dyn Fn(&[i64; 5], &[i64; 5], &[usize], usize, Option<&[usize]>, usize) -> Result<Value, String>,
) -> Vec<Value> {
    let opp = 1 - side;
    let sug = match suggest_picks(blue, red, bans, opp, None, 4) {
        Ok(v) => v,
        Err(_) => return vec![],
    };
    let mut best: Vec<(usize, Value)> = Vec::new();
    for (role, data) in sug.as_object().unwrap() {
        let cs = data["candidates"].as_array().unwrap();
        if cs.len() < 2 {
            continue;
        }
        let a = &cs[0];
        let b = &cs[1];
        let val = a["score"].as_f64().unwrap() - b["score"].as_f64().unwrap();
        let idx = a["index"].as_u64().unwrap() as usize;
        let rec = json!({
            "champion": a["champion"], "index": idx, "champion_id": a["champion_id"].clone(), "role": role,
            "ban_value": val, "opponent_gain": a["score"],
            "replacement": b["champion"], "replacement_score": b["score"],
            "reason": format!("{}: rakip {} için en değerli seçenek {} ({:.1}); banlanınca yerine {} ({:.1}) geçer.",
                name, role, a["champion"].as_str().unwrap_or(""), a["score"].as_f64().unwrap(),
                b["champion"].as_str().unwrap_or(""), b["score"].as_f64().unwrap()),
        });
        let _ = id;
        if let Some(existing) = best.iter_mut().find(|(i, _)| *i == idx) {
            if val > existing.1["ban_value"].as_f64().unwrap() {
                existing.1 = rec;
            }
        } else {
            best.push((idx, rec));
        }
    }
    best.sort_by(|a, b| b.1["ban_value"].as_f64().unwrap().partial_cmp(&a.1["ban_value"].as_f64().unwrap()).unwrap());
    best.into_iter().take(top_k).map(|(_, v)| v).collect()
}

fn argmax(v: &[f64]) -> usize {
    let mut bi = 0usize;
    for i in 1..v.len() {
        if v[i] > v[bi] {
            bi = i;
        }
    }
    bi
}

fn mean(v: &[f64]) -> f64 {
    if v.is_empty() {
        0.0
    } else {
        v.iter().sum::<f64>() / v.len() as f64
    }
}

// ============================================================ 1) Greedy
pub struct GreedyDecision {
    pub inner: WinProbEngine,
}

impl GreedyDecision {
    pub fn new(assets: Arc<Assets>, oracle: crate::models::ProbModel, meta: Value) -> GreedyDecision {
        let note = decision_method_note("ds_greedy");
        GreedyDecision { inner: WinProbEngine::from_base(DraftBase::new(assets, Some(oracle)), "ds_greedy", meta, Some(note)) }
    }

    pub fn evaluate(&self, blue: &[i64; 5], red: &[i64; 5], bans: &[usize]) -> Result<Value, String> {
        let mut e = self.inner.evaluate(blue, red, bans)?;
        let note = self.inner.method_note.clone().unwrap_or_default();
        for s in ["blue", "red"] {
            if let Some(arr) = e[s]["notes"].as_array_mut() {
                arr.push(json!(note));
            }
        }
        e["details"]["engine"] = json!("ds_greedy");
        Ok(e)
    }

    pub fn complete(&self, blue: &[i64; 5], red: &[i64; 5], bans: &[usize], side: usize, alt_top: usize) -> Result<Value, String> {
        let mut r = self.inner.complete(blue, red, bans, side, alt_top)?;
        let note = self.inner.method_note.clone().unwrap_or_default();
        r["notes"] = json!([note]);
        r["details"]["engine"] = json!("ds_greedy");
        r["details"]["decision"] = json!("greedy");
        Ok(r)
    }

    pub fn suggest_picks(&self, blue: &[i64; 5], red: &[i64; 5], bans: &[usize], side: usize, roles: Option<&[usize]>, top_k: usize) -> Result<Value, String> {
        let mut out = self.inner.suggest_picks(blue, red, bans, side, roles, top_k)?;
        for (_role, data) in out.as_object_mut().unwrap().iter_mut() {
            if let Some(cands) = data["candidates"].as_array_mut() {
                for c in cands.iter_mut() {
                    let delta = c["delta"].as_f64().unwrap_or(0.0);
                    c["reason"] = json!(format!("Marjinal kazanma olasılığı en yüksek aday (Δ {:+.2}%).", delta * 100.0));
                }
            }
        }
        Ok(out)
    }

    pub fn suggest_bans(&self, blue: &[i64; 5], red: &[i64; 5], bans: &[usize], side: usize, top_k: usize) -> Vec<Value> {
        self.inner.suggest_bans(blue, red, bans, side, top_k).unwrap_or_default()
    }
}

// ============================================================ 2) Minimax
pub struct MinimaxDecision {
    pub base: DraftBase,
    pub name: String,
    pub method_note: String,
    pub cand_limit: usize,
    pub response_limit: usize,
}

impl MinimaxDecision {
    pub fn new(assets: Arc<Assets>, oracle: crate::models::ProbModel, _meta: Value) -> MinimaxDecision {
        MinimaxDecision {
            base: DraftBase::new(assets, Some(oracle)),
            name: decision_name("ds_minimax"),
            method_note: decision_method_note("ds_minimax"),
            cand_limit: 6,
            response_limit: 5,
        }
    }

    pub fn evaluate(&self, blue: &[i64; 5], red: &[i64; 5], bans: &[usize]) -> Result<Value, String> {
        decision_evaluate(&self.base, "ds_minimax", Some(&self.method_note), None, blue, red, bans)
    }

    fn greedy_fill_side(&self, target: &[i64; 5], other: &[i64; 5], bn: &[usize], agent_side: usize, roles: &[usize], limit: usize) -> Result<[i64; 5], String> {
        let mut target = *target;
        for &r in roles {
            if target[r] != 0 {
                continue;
            }
            let used = DraftBase::used(&target, other, bn, &[]);
            let cands: Vec<usize> = self.base.candidates_for(r, &used, limit, false).into_iter().filter(|c| !used.contains(&(*c as i64))).collect();
            if cands.is_empty() {
                continue;
            }
            let tmp = self.base.default_fill(&target, other, bn, None)?;
            let variants: Vec<[i64; 5]> = cands
                .iter()
                .map(|&c| {
                    let mut v = tmp;
                    v[r] = c as i64;
                    v
                })
                .collect();
            let ps = self.base.predict_side(&variants, other, agent_side);
            target[r] = cands[argmax(&ps)] as i64;
        }
        Ok(target)
    }

    fn minimax_value(&self, own_cand: &[i64; 5], enemy: &[i64; 5], bn: &[usize], si: usize, remaining_own: &[usize]) -> Result<f64, String> {
        let tmp_own = self.base.default_fill(own_cand, enemy, bn, None)?;
        let enemy_roles: Vec<usize> = (0..5).filter(|&r| enemy[r] == 0).collect();
        let enemy_br = if !enemy_roles.is_empty() {
            self.greedy_fill_side(enemy, &tmp_own, bn, 1 - si, &enemy_roles, self.response_limit)?
        } else {
            *enemy
        };
        let own_fu = if !remaining_own.is_empty() {
            self.greedy_fill_side(own_cand, &enemy_br, bn, si, remaining_own, self.response_limit)?
        } else {
            self.base.default_fill(own_cand, &enemy_br, bn, None)?
        };
        Ok(self.base.predict_one(&own_fu, &enemy_br, si))
    }

    pub fn complete(&self, blue: &[i64; 5], red: &[i64; 5], bans: &[usize], side: usize, alt_top: usize) -> Result<Value, String> {
        let a = &self.base.assets;
        let (ba, ra, bn) = self.base.parse(blue, red, bans)?;
        let (own, enemy) = if side == 0 { (ba, ra) } else { (ra, ba) };
        let empty: Vec<usize> = (0..5).filter(|&r| own[r] == 0).collect();
        let mut cur = own;
        let mut role_vals: Vec<(usize, Vec<usize>, Vec<f64>)> = Vec::new();
        for &r in &empty {
            let used = DraftBase::used(&cur, &enemy, &bn, &[]);
            let cands = self.base.candidates_for(r, &used, self.cand_limit, false);
            let remaining: Vec<usize> = empty.iter().copied().filter(|&x| x != r && cur[x] == 0).collect();
            let mut vals = Vec::new();
            for &c in &cands {
                let mut oc = cur;
                oc[r] = c as i64;
                vals.push(self.minimax_value(&oc, &enemy, &bn, side, &remaining)?);
            }
            if !cands.is_empty() {
                cur[r] = cands[argmax(&vals)] as i64;
            }
            role_vals.push((r, cands, vals));
        }
        let mut alternatives = Map::new();
        for &r in &empty {
            let used_other = DraftBase::used(&cur, &enemy, &bn, &[cur[r]]);
            let cands = self.base.candidates_for(r, &used_other, self.cand_limit, false);
            let mut vals = Vec::new();
            for &c in &cands {
                let mut oc = cur;
                oc[r] = c as i64;
                vals.push(self.minimax_value(&oc, &enemy, &bn, side, &[])?);
            }
            let mut order: Vec<usize> = (0..cands.len()).collect();
            order.sort_by(|&x, &y| vals[y].partial_cmp(&vals[x]).unwrap_or(std::cmp::Ordering::Equal));
            let vmax = vals.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let mut alts = Vec::new();
            for j in order {
                if cands[j] as i64 == cur[r] {
                    continue;
                }
                alts.push(json!({
                    "champion": a.champ_name(cands[j]), "index": cands[j],
                    "champion_id": a.champ_id(cands[j]), "role": ROLES[r],
                    "win_prob": vals[j], "score": 100.0 * vals[j],
                    "worst_case": true, "delta": vals[j] - vmax,
                }));
                if alts.len() >= alt_top {
                    break;
                }
            }
            alternatives.insert(ROLES[r].to_string(), Value::Array(alts));
        }
        let worst_case: Vec<Value> = role_vals
            .iter()
            .map(|(r, cands, vals)| {
                let cc = cur[*r] as usize;
                let wp = cands.iter().position(|&c| c == cc).map(|i| vals[i]);
                json!({"role": ROLES[*r], "champion": a.champ_name(cc), "worst_case_win_prob": wp})
            })
            .collect();
        Ok(self.base.finalize_complete(
            &cur,
            &enemy,
            &bn,
            side,
            Value::Object(alternatives),
            vec![self.method_note.clone()],
            json!({"engine": "ds_minimax", "decision": "minimax", "worst_case": worst_case}),
        ))
    }

    pub fn suggest_picks(&self, blue: &[i64; 5], red: &[i64; 5], bans: &[usize], side: usize, roles: Option<&[usize]>, top_k: usize) -> Result<Value, String> {
        let a = &self.base.assets;
        let (ba, ra, bn) = self.base.parse(blue, red, bans)?;
        let (own, enemy) = if side == 0 { (ba, ra) } else { (ra, ba) };
        let empty: Vec<usize> = (0..5).filter(|&r| own[r] == 0).collect();
        let role_list: Vec<usize> = match roles {
            Some(r) => r.to_vec(),
            None => empty.clone(),
        };
        let mut out = Map::new();
        let base_own = self.base.default_fill(&own, &enemy, &bn, None)?;
        for r in role_list {
            let rn = ROLES[r];
            if own[r] > 0 {
                out.insert(rn.to_string(), json!({"current": a.champ_name(own[r] as usize), "candidates": []}));
                continue;
            }
            let used = DraftBase::used(&own, &enemy, &bn, &[]);
            let cands = self.base.candidates_for(r, &used, self.cand_limit, false);
            let remaining: Vec<usize> = empty.iter().copied().filter(|&x| x != r).collect();
            let mut vals = Vec::new();
            for &c in &cands {
                let mut oc = own;
                oc[r] = c as i64;
                vals.push(self.minimax_value(&oc, &enemy, &bn, side, &remaining)?);
            }
            let base_val = match cands.iter().position(|&c| c as i64 == base_own[r]) {
                Some(i) => vals[i],
                None => mean(&vals),
            };
            let mut rows: Vec<Value> = cands
                .iter()
                .enumerate()
                .map(|(k, &c)| {
                    let v = vals[k];
                    json!({
                        "champion": a.champ_name(c), "index": c, "champion_id": a.champ_id(c), "role": rn,
                        "score": 100.0 * v, "win_prob": v, "worst_case_win_prob": v,
                        "delta": v - base_val, "role_affinity": a.role_affinity(c, r),
                        "reason": format!("Rakibin en iyi cevabına karşı en kötü durum kazancı %{:.1}.", 100.0 * v),
                    })
                })
                .collect();
            rows.sort_by(|x, y| y["worst_case_win_prob"].as_f64().unwrap().partial_cmp(&x["worst_case_win_prob"].as_f64().unwrap()).unwrap());
            rows.truncate(top_k);
            out.insert(rn.to_string(), json!({"current": null, "candidates": rows}));
        }
        Ok(Value::Object(out))
    }

    pub fn suggest_bans(&self, blue: &[i64; 5], red: &[i64; 5], bans: &[usize], side: usize, top_k: usize) -> Vec<Value> {
        decision_suggest_bans(&self.base, "ds_minimax", &self.name, blue, red, bans, side, top_k, &|b, r, bn, s, roles, tk| self.suggest_picks(b, r, bn, s, roles, tk))
    }
}

// ============================================================ 3) MCTS
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407) | 1)
    }
    fn next_u64(&mut self) -> u64 {
        // xorshift64*
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }
    fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn choice_weighted(&mut self, weights: &[f64]) -> usize {
        let total: f64 = weights.iter().sum();
        let mut r = self.uniform() * total;
        for (i, &w) in weights.iter().enumerate() {
            r -= w;
            if r <= 0.0 {
                return i;
            }
        }
        weights.len() - 1
    }
}

pub struct MctsDecision {
    pub base: DraftBase,
    pub name: String,
    pub method_note: String,
    pub n_candidates: usize,
    pub rollouts: usize,
    pub ucb_c: f64,
    pub seed: u64,
}

impl MctsDecision {
    pub fn new(assets: Arc<Assets>, oracle: crate::models::ProbModel, _meta: Value) -> MctsDecision {
        MctsDecision {
            base: DraftBase::new(assets, Some(oracle)),
            name: decision_name("ds_mcts"),
            method_note: decision_method_note("ds_mcts"),
            n_candidates: 8,
            rollouts: 64,
            ucb_c: 1.2,
            seed: 7,
        }
    }

    pub fn evaluate(&self, blue: &[i64; 5], red: &[i64; 5], bans: &[usize]) -> Result<Value, String> {
        decision_evaluate(&self.base, "ds_mcts", Some(&self.method_note), None, blue, red, bans)
    }

    fn rollout_stats(&self, own_partial: &[i64; 5], enemy: &[i64; 5], bn: &[usize], si: usize, role: usize, cands: &[usize], n_rollouts: usize, seed_offset: u64) -> (Vec<f64>, Vec<f64>, Vec<usize>) {
        let a = &self.base.assets;
        let mut rng = Rng::new(self.seed + 97 * role as u64 + seed_offset);
        let sample = |rng: &mut Rng, arm_j: usize, m: usize| -> Vec<[i64; 10]> {
            let c = cands[arm_j] as i64;
            let mut owns = Vec::with_capacity(m);
            for _ in 0..m {
                let mut cur = *own_partial;
                cur[role] = c;
                let mut e = *enemy;
                let mut used = DraftBase::used(&cur, &e, bn, &[]);
                for target_side in 0..2 {
                    let mut arr = if target_side == 0 { cur } else { e };
                    for r in 0..5 {
                        if arr[r] != 0 {
                            continue;
                        }
                        let mut pool: Vec<usize> = self.base.pools[r].iter().copied().filter(|x| !used.contains(&(*x as i64))).collect();
                        if pool.is_empty() {
                            pool = self.base.fallback[r].iter().copied().filter(|x| !used.contains(&(*x as i64))).take(6).collect();
                        }
                        if pool.is_empty() {
                            continue;
                        }
                        let w: Vec<f64> = pool.iter().map(|&x| a.role_prob[x * 5 + r]).collect();
                        let x = pool[rng.choice_weighted(&w)];
                        arr[r] = x as i64;
                        used.insert(x as i64);
                    }
                    if target_side == 0 {
                        cur = arr;
                    } else {
                        e = arr;
                    }
                }
                owns.push(if si == 0 { concat(&cur, &e) } else { concat(&e, &cur) });
            }
            owns
        };

        let nc = cands.len();
        let mut sums = vec![0.0f64; nc];
        let mut counts = vec![0usize; nc];
        let mut lists: Vec<Vec<f64>> = vec![Vec::new(); nc];
        let mut rem = n_rollouts;
        let init_per_arm = (n_rollouts / (nc * 3).max(1)).max(4);
        for j in 0..nc {
            let m = init_per_arm.min(rem);
            if m == 0 {
                break;
            }
            let p = sample(&mut rng, j, m);
            let p_blue = self.base.oracle.as_ref().unwrap().predict_proba(a, &p);
            for (i, pb) in p_blue.iter().enumerate() {
                let v = if si == 0 { *pb } else { 1.0 - *pb };
                sums[j] += v;
                counts[j] += 1;
                lists[j].push(v);
                let _ = i;
            }
            rem -= m;
        }
        while rem > 0 {
            let total_n: usize = counts.iter().sum();
            let mut best_j = 0usize;
            let mut best_v = f64::NEG_INFINITY;
            for j in 0..nc {
                let n = counts[j].max(1) as f64;
                let v = sums[j] / n + self.ucb_c * ((total_n.max(2) as f64).ln() / n).sqrt();
                if v > best_v {
                    best_v = v;
                    best_j = j;
                }
            }
            let m = 8usize.min(rem);
            let p = sample(&mut rng, best_j, m);
            let p_blue = self.base.oracle.as_ref().unwrap().predict_proba(a, &p);
            for pb in &p_blue {
                let v = if si == 0 { *pb } else { 1.0 - *pb };
                sums[best_j] += v;
                counts[best_j] += 1;
                lists[best_j].push(v);
            }
            rem -= m;
        }
        let mut means = Vec::with_capacity(nc);
        let mut ses = Vec::with_capacity(nc);
        for j in 0..nc {
            let n = counts[j].max(1) as f64;
            let m = sums[j] / n;
            let arr = &lists[j];
            let se = if arr.len() > 1 {
                let mu = arr.iter().sum::<f64>() / arr.len() as f64;
                let var = arr.iter().map(|x| (x - mu) * (x - mu)).sum::<f64>() / (arr.len() as f64 - 1.0);
                var.sqrt() / (arr.len() as f64).sqrt()
            } else {
                0.0
            };
            means.push(m);
            ses.push(se);
        }
        (means, ses, counts)
    }

    pub fn complete(&self, blue: &[i64; 5], red: &[i64; 5], bans: &[usize], side: usize, alt_top: usize) -> Result<Value, String> {
        let a = &self.base.assets;
        let (ba, ra, bn) = self.base.parse(blue, red, bans)?;
        let (own, enemy) = if side == 0 { (ba, ra) } else { (ra, ba) };
        let empty: Vec<usize> = (0..5).filter(|&r| own[r] == 0).collect();
        let mut cur = own;
        struct Info {
            champion: String,
            mean: f64,
            candidates: Vec<(usize, f64, f64, usize)>,
        }
        let mut infos: Vec<(usize, Info)> = Vec::new();
        for &r in &empty {
            let used = DraftBase::used(&cur, &enemy, &bn, &[]);
            let cands = self.base.candidates_for(r, &used, self.n_candidates, false);
            let (means, ses, ns) = self.rollout_stats(&cur, &enemy, &bn, side, r, &cands, self.rollouts, 0);
            let bi = argmax(&means);
            if !cands.is_empty() {
                cur[r] = cands[bi] as i64;
            }
            infos.push((
                r,
                Info {
                    champion: a.champ_name(cands[bi]),
                    mean: means[bi],
                    candidates: cands.iter().enumerate().map(|(k, &c)| (c, means[k], ses[k], ns[k])).collect(),
                },
            ));
        }
        let mut alternatives = Map::new();
        let mut rollout_info = Map::new();
        for (r, info) in &infos {
            let mut cand_json = Vec::new();
            for &(c, m, se, n) in &info.candidates {
                cand_json.push(json!({"champion": a.champ_name(c), "mean": m, "se": se, "visits": n}));
            }
            rollout_info.insert(
                ROLES[*r].to_string(),
                json!({"champion": info.champion, "rollout_mean": info.mean, "visits": info.candidates.iter().find(|x| a.champ_name(x.0) == info.champion).map(|x| x.3).unwrap_or(0), "candidates": cand_json}),
            );
            let mut alts: Vec<(usize, f64, f64, usize)> = info.candidates.iter().copied().filter(|x| a.champ_name(x.0) != info.champion).collect();
            alts.sort_by(|x, y| y.1.partial_cmp(&x.1).unwrap_or(std::cmp::Ordering::Equal));
            let arr: Vec<Value> = alts
                .into_iter()
                .take(alt_top)
                .map(|(c, m, se, n)| json!({
                    "champion": a.champ_name(c), "role": ROLES[*r], "win_prob": m, "score": 100.0 * m,
                    "delta": m - info.mean, "std_error": se, "visits": n,
                }))
                .collect();
            alternatives.insert(ROLES[*r].to_string(), Value::Array(arr));
        }
        Ok(self.base.finalize_complete(
            &cur,
            &enemy,
            &bn,
            side,
            Value::Object(alternatives),
            vec![self.method_note.clone()],
            json!({"engine": "ds_mcts", "decision": "mcts", "rollouts_per_role": self.rollouts, "rollout_info": rollout_info}),
        ))
    }

    pub fn suggest_picks(&self, blue: &[i64; 5], red: &[i64; 5], bans: &[usize], side: usize, roles: Option<&[usize]>, top_k: usize) -> Result<Value, String> {
        let a = &self.base.assets;
        let (ba, ra, bn) = self.base.parse(blue, red, bans)?;
        let (own, enemy) = if side == 0 { (ba, ra) } else { (ra, ba) };
        let empty: Vec<usize> = (0..5).filter(|&r| own[r] == 0).collect();
        let role_list: Vec<usize> = match roles {
            Some(r) => r.to_vec(),
            None => empty.clone(),
        };
        let mut out = Map::new();
        for r in role_list {
            let rn = ROLES[r];
            if own[r] > 0 {
                out.insert(rn.to_string(), json!({"current": a.champ_name(own[r] as usize), "candidates": []}));
                continue;
            }
            let used = DraftBase::used(&own, &enemy, &bn, &[]);
            let cands = self.base.candidates_for(r, &used, self.n_candidates, false);
            let (means, ses, ns) = self.rollout_stats(&own, &enemy, &bn, side, r, &cands, self.rollouts, 0);
            let base_val = means.first().cloned().unwrap_or(0.0);
            let mut rows: Vec<Value> = cands
                .iter()
                .enumerate()
                .map(|(k, &c)| {
                    let (m, se, n) = (means[k], ses[k], ns[k]);
                    json!({
                        "champion": a.champ_name(c), "index": c, "champion_id": a.champ_id(c), "role": rn,
                        "score": 100.0 * m, "win_prob": m, "delta": m - base_val, "std_error": se, "visits": n,
                        "role_affinity": a.role_affinity(c, r),
                        "reason": format!("{} rollout ortalaması %{:.1} ± {:.2}.", n, 100.0 * m, 100.0 * se),
                    })
                })
                .collect();
            rows.sort_by(|x, y| y["win_prob"].as_f64().unwrap().partial_cmp(&x["win_prob"].as_f64().unwrap()).unwrap());
            rows.truncate(top_k);
            out.insert(rn.to_string(), json!({"current": null, "candidates": rows}));
        }
        Ok(Value::Object(out))
    }

    pub fn suggest_bans(&self, blue: &[i64; 5], red: &[i64; 5], bans: &[usize], side: usize, top_k: usize) -> Vec<Value> {
        decision_suggest_bans(&self.base, "ds_mcts", &self.name, blue, red, bans, side, top_k, &|b, r, bn, s, roles, tk| self.suggest_picks(b, r, bn, s, roles, tk))
    }
}

// ============================================================ 4) Expert
#[derive(Clone)]
pub struct Rule {
    pub id: &'static str,
    pub rule: &'static str,
    pub delta: f64,
    pub passed: bool,
    pub detail: String,
}

impl Rule {
    fn json(&self) -> Value {
        json!({"id": self.id, "rule": self.rule, "delta": self.delta, "passed": self.passed, "detail": self.detail})
    }
}

pub struct ExpertDecision {
    pub base: DraftBase,
    pub name: String,
    pub method_note: String,
}

impl ExpertDecision {
    pub fn new(assets: Arc<Assets>, oracle: crate::models::ProbModel, _meta: Value) -> ExpertDecision {
        let mut base = DraftBase::new(assets, Some(oracle));
        base.search_pool = 10;
        ExpertDecision { base, name: decision_name("ds_expert"), method_note: decision_method_note("ds_expert") }
    }

    pub fn team_rules(&self, blk: &SideBlock) -> (f64, Vec<Rule>) {
        let dmg = &blk.damage;
        let ds = &blk.damage_score;
        let syn = &blk.synergy;
        let pct = &syn.percentiles;
        let st = &syn.structure;
        let mt = &blk.matchup;
        let meta = &blk.meta;
        let mut rules: Vec<Rule> = Vec::new();
        let mut score = 0.0f64;
        macro_rules! add {
            ($id:expr, $label:expr, $delta:expr, $detail:expr) => {{
                let delta: f64 = $delta;
                score += delta;
                rules.push(Rule { id: $id, rule: $label, delta, passed: delta >= 0.0, detail: $detail });
            }};
        }
        // R1 hasar dengesi
        let minor = dmg.minority;
        if minor >= 0.34 {
            add!("R1", "Hasar dengesi", 20.0, format!("Azınlık hasar payı %{:.0} (dengeli).", 100.0 * minor));
        } else if minor >= 0.26 {
            add!("R1", "Hasar dengesi", 10.0, format!("Azınlık hasar payı %{:.0} (kabul edilebilir).", 100.0 * minor));
        } else if minor >= 0.18 {
            add!("R1", "Hasar dengesi", 0.0, format!("Azınlık hasar payı %{:.0} (sınırda).", 100.0 * minor));
        } else if minor >= 0.12 {
            add!("R1", "Hasar dengesi", -25.0, format!("Azınlık hasar payı %{:.0} (tek yönlü risk).", 100.0 * minor));
        } else {
            add!("R1", "Hasar dengesi (VETO)", -60.0, format!("Azınlık hasar payı %{:.0} (tek tip hasar).", 100.0 * minor));
        }
        // R2 ön saf
        let fc = st.front_count;
        let fp = pct.frontline;
        if fc >= 2 {
            add!("R2", "Ön saf", 18.0, format!("{} tank profili; frontline yüzdelik %{:.0}.", fc, 100.0 * fp));
        } else if fc >= 1 || fp >= 0.35 {
            add!("R2", "Ön saf", 12.0, format!("{} tank profili; frontline yüzdelik %{:.0}.", fc, 100.0 * fp));
        } else {
            add!("R2", "Ön saf", -15.0, "Tank profili yok, frontline zayıf.".to_string());
        }
        // R3 engage / CC
        let cp = pct.cc;
        if cp >= 0.60 {
            add!("R3", "Engage / CC", 12.0, format!("CC kapsaması %{:.0}.", 100.0 * cp));
        } else if cp >= 0.35 {
            add!("R3", "Engage / CC", 6.0, format!("CC kapsaması %{:.0}.", 100.0 * cp));
        } else if cp >= 0.15 {
            add!("R3", "Engage / CC", 0.0, format!("CC kapsaması sınırda (%{:.0}).", 100.0 * cp));
        } else {
            add!("R3", "Engage / CC", -10.0, "Engage/CC eksik.".to_string());
        }
        // R4 peel
        let pp = pct.peel;
        if pp >= 0.55 {
            add!("R4", "Peel / koruma", 10.0, format!("Peel kapsaması %{:.0}.", 100.0 * pp));
        } else if pp >= 0.30 {
            add!("R4", "Peel / koruma", 5.0, format!("Peel kapsaması %{:.0}.", 100.0 * pp));
        } else if pp >= 0.15 {
            add!("R4", "Peel / koruma", 0.0, format!("Peel sınırda (%{:.0}).", 100.0 * pp));
        } else {
            add!("R4", "Peel / koruma", -8.0, "Peel/koruma zayıf.".to_string());
        }
        // R5 lane eşleşmesi
        let mg = mt.mean_gd;
        let ming = mt.min_gd;
        if mg >= 40.0 {
            add!("R5", "Lane eşleşmesi", 10.0, format!("Ortalama lane farkı {:+.0} altın.", mg));
        } else if mg >= 0.0 {
            add!("R5", "Lane eşleşmesi", 5.0, format!("Ortalama lane farkı {:+.0} altın.", mg));
        } else if mg >= -80.0 {
            add!("R5", "Lane eşleşmesi", 0.0, format!("Ortalama lane farkı {:+.0} altın (dengeli).", mg));
        } else {
            add!("R5", "Lane eşleşmesi", -8.0, format!("Ortalama lane farkı {:+.0} altın.", mg));
        }
        if ming < -300.0 {
            add!("R5b", "En riskli lane", -10.0, format!("En kötü rol {:+.0} altın; blind'da risk.", ming));
        }
        // R6 true hasar
        if dmg.true_d >= 0.10 {
            add!("R6", "True hasar", 3.0, format!("True hasar payı %{:.0}.", 100.0 * dmg.true_d));
        }
        // R7 meta
        if meta.score >= 55.0 {
            add!("R7", "Meta", 3.0, format!("Meta skoru {:.0}.", meta.score));
        } else if meta.score < 45.0 {
            add!("R7", "Meta", -3.0, format!("Meta skoru {:.0}.", meta.score));
        }
        let _ = ds;
        ((50.0 + score).clamp(0.0, 100.0), rules)
    }

    fn cand_rules(&self, own: &[i64; 5], enemy: &[i64; 5], bn: &[usize], si: usize, r: usize, c: usize) -> Result<(f64, Vec<Rule>, f64), String> {
        let a = &self.base.assets;
        let mut cur = *own;
        cur[r] = c as i64;
        let cur = self.base.default_fill(&cur, enemy, bn, None)?;
        let (ba, ra) = if si == 0 { (cur, *enemy) } else { (*enemy, cur) };
        let lab = self.base.lab();
        let ev = match lab.evaluate(&ba, &ra, bn) {
            Ok(e) => e,
            Err(_) => return Ok((0.0, vec![], 0.0)),
        };
        let blk = if si == 0 { &ev.blue } else { &ev.red };
        let (mut score, mut rules) = self.team_rules(blk);
        let share = a.role_prob[c * 5 + r];
        let veto = !a.role_affinity(c, r) || share < 0.025;
        if veto {
            score = (score - 60.0).max(0.0);
            rules.insert(
                0,
                Rule {
                    id: "R0",
                    rule: "Rol uygunluğu (VETO)",
                    delta: -60.0,
                    passed: false,
                    detail: format!("{} {} için doğal değil (rol payı %{:.1}).", a.champ_name(c), ROLES[r], 100.0 * share),
                },
            );
        }
        let picks = [concat(&ba, &ra)];
        let mut p_side = self.base.oracle.as_ref().unwrap().predict_proba(a, &picks)[0];
        if si == 1 {
            p_side = 1.0 - p_side;
        }
        Ok((score, rules, p_side))
    }

    fn optimize(&self, cur: &[i64; 5], enemy: &[i64; 5], bn: &[usize], si: usize, empty: &[usize], passes: usize) -> Result<[i64; 5], String> {
        let mut cur = *cur;
        for _ in 0..passes {
            let mut changed = false;
            for &r in empty {
                let used = DraftBase::used(&cur, enemy, bn, &[cur[r]]);
                let cands = self.base.candidates_for(r, &used, self.base.search_pool, false);
                let mut best: Option<(f64, usize, Vec<Rule>, f64)> = None;
                for &c in &cands {
                    let (score, rules, p) = self.cand_rules(&cur, enemy, bn, si, r, c)?;
                    if best.is_none() || score > best.as_ref().unwrap().0 {
                        best = Some((score, c, rules, p));
                    }
                }
                if let Some((_, bc, rules, _)) = best {
                    if !rules.is_empty() && bc as i64 != cur[r] {
                        changed = true;
                        cur[r] = bc as i64;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        Ok(cur)
    }

    pub fn evaluate(&self, blue: &[i64; 5], red: &[i64; 5], bans: &[usize]) -> Result<Value, String> {
        let explain = |ev: &Option<Evaluation>| -> [(Vec<String>, Value); 2] {
            let mut out: [(Vec<String>, Value); 2] = [(vec![], json!({})), (vec![], json!({}))];
            if let Some(e) = ev {
                for (si, blk) in [(0usize, &e.blue), (1usize, &e.red)] {
                    let (score, rules) = self.team_rules(blk);
                    let fails: Vec<&str> = rules.iter().filter(|x| x.delta < 0.0).map(|x| x.rule).collect();
                    let n_pass = rules.iter().filter(|x| x.delta > 0.0).count();
                    let mut notes = vec![format!("Kural skoru: {:.0}/100 ({} olumlu, {} olumsuz kural).", score, n_pass, fails.len())];
                    if !fails.is_empty() {
                        notes.push(format!("Ateşlenen olumsuz kurallar: {}.", fails.join(", ")));
                    }
                    let rj: Vec<Value> = rules.iter().map(|x| x.json()).collect();
                    out[si] = (notes, json!({"rule_score": score, "rules": rj}));
                }
            }
            out
        };
        decision_evaluate(&self.base, "ds_expert", Some(&self.method_note), Some(&explain), blue, red, bans)
    }

    pub fn complete(&self, blue: &[i64; 5], red: &[i64; 5], bans: &[usize], side: usize, alt_top: usize) -> Result<Value, String> {
        let a = &self.base.assets;
        let (ba, ra, bn) = self.base.parse(blue, red, bans)?;
        let (own, enemy) = if side == 0 { (ba, ra) } else { (ra, ba) };
        let empty: Vec<usize> = (0..5).filter(|&r| own[r] == 0).collect();
        let base = self.base.default_fill(&own, &enemy, &bn, None)?;
        let cur = self.optimize(&base, &enemy, &bn, side, &empty, 2)?;
        let (new_ba, new_ra) = if side == 0 { (cur, enemy) } else { (enemy, cur) };
        let lab = self.base.lab();
        let ev = lab.evaluate(&new_ba, &new_ra, &bn)?;
        let blk = if side == 0 { &ev.blue } else { &ev.red };
        let (rule_score, rules) = self.team_rules(blk);
        let mut alternatives = Map::new();
        for &r in &empty {
            let used = DraftBase::used(&cur, &enemy, &bn, &[cur[r]]);
            let cands = self.base.candidates_for(r, &used, self.base.search_pool, false);
            let mut rows = Vec::new();
            for &c in &cands {
                if c as i64 == cur[r] {
                    continue;
                }
                let (score, crules, p) = self.cand_rules(&cur, &enemy, &bn, side, r, c)?;
                let top_rules: Vec<&str> = crules.iter().filter(|x| x.delta != 0.0).take(3).map(|x| x.rule).collect();
                rows.push(json!({
                    "champion": a.champ_name(c), "index": c, "champion_id": a.champ_id(c), "role": ROLES[r],
                    "score": score, "win_prob": p, "delta": score - rule_score, "top_rules": top_rules,
                }));
            }
            rows.sort_by(|x, y| y["score"].as_f64().unwrap().partial_cmp(&x["score"].as_f64().unwrap()).unwrap());
            rows.truncate(alt_top);
            alternatives.insert(ROLES[r].to_string(), Value::Array(rows));
        }
        let rj: Vec<Value> = rules.iter().map(|x| x.json()).collect();
        let mut res = self.base.finalize_complete(
            &cur,
            &enemy,
            &bn,
            side,
            Value::Object(alternatives),
            vec![self.method_note.clone(), format!("Kural skoru: {:.0}/100", rule_score)],
            json!({"engine": "ds_expert", "decision": "expert", "rule_score": rule_score, "rules": rj}),
        );
        res["rule_score"] = json!(rule_score);
        res["rules"] = json!(rj);
        Ok(res)
    }

    pub fn suggest_picks(&self, blue: &[i64; 5], red: &[i64; 5], bans: &[usize], side: usize, roles: Option<&[usize]>, top_k: usize) -> Result<Value, String> {
        let a = &self.base.assets;
        let (ba, ra, bn) = self.base.parse(blue, red, bans)?;
        let (own, enemy) = if side == 0 { (ba, ra) } else { (ra, ba) };
        let empty: Vec<usize> = (0..5).filter(|&r| own[r] == 0).collect();
        let role_list: Vec<usize> = match roles {
            Some(r) => r.to_vec(),
            None => empty.clone(),
        };
        let mut out = Map::new();
        let base = self.base.default_fill(&own, &enemy, &bn, None)?;
        let lab = self.base.lab();
        let (b0, r0) = if side == 0 { (base, enemy) } else { (enemy, base) };
        let base_score = match lab.evaluate(&b0, &r0, &bn) {
            Ok(e) => self.team_rules(if side == 0 { &e.blue } else { &e.red }).0,
            Err(_) => 50.0,
        };
        for r in role_list {
            let rn = ROLES[r];
            if own[r] > 0 {
                out.insert(rn.to_string(), json!({"current": a.champ_name(own[r] as usize), "candidates": []}));
                continue;
            }
            let used = DraftBase::used(&own, &enemy, &bn, &[]);
            let cands = self.base.candidates_for(r, &used, self.base.search_pool, false);
            let mut rows = Vec::new();
            for &c in &cands {
                let (score, rules, p) = self.cand_rules(&own, &enemy, &bn, side, r, c)?;
                let reason_full: String = rules
                    .iter()
                    .filter(|x| x.delta.abs() >= 5.0)
                    .map(|x| format!("{} {}{:.0}", x.rule, if x.delta >= 0.0 { "+" } else { "" }, x.delta))
                    .collect::<Vec<_>>()
                    .join("; ");
                let reason: String = reason_full.chars().take(160).collect();
                let rj: Vec<Value> = rules.iter().map(|x| x.json()).collect();
                rows.push(json!({
                    "champion": a.champ_name(c), "index": c, "champion_id": a.champ_id(c), "role": rn,
                    "score": score, "win_prob": p, "delta": score - base_score,
                    "role_affinity": a.role_affinity(c, r), "rules": rj, "reason": reason,
                }));
            }
            rows.sort_by(|x, y| {
                let sx = x["score"].as_f64().unwrap();
                let sy = y["score"].as_f64().unwrap();
                sy.partial_cmp(&sx)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| y["win_prob"].as_f64().unwrap().partial_cmp(&x["win_prob"].as_f64().unwrap()).unwrap())
            });
            rows.truncate(top_k);
            out.insert(rn.to_string(), json!({"current": null, "candidates": rows}));
        }
        Ok(Value::Object(out))
    }

    pub fn suggest_bans(&self, blue: &[i64; 5], red: &[i64; 5], bans: &[usize], side: usize, top_k: usize) -> Vec<Value> {
        decision_suggest_bans(&self.base, "ds_expert", &self.name, blue, red, bans, side, top_k, &|b, r, bn, s, roles, tk| self.suggest_picks(b, r, bn, s, roles, tk))
    }
}

// ============================================================ 5) TOPSIS
pub const TOPSIS_CRITERIA: [&str; 6] = ["win_prob", "matchup", "damage", "synergy", "meta", "role_fit"];
pub const TOPSIS_WEIGHTS: [f64; 6] = [0.25, 0.20, 0.20, 0.20, 0.05, 0.10];

pub struct TopsisDecision {
    pub base: DraftBase,
    pub name: String,
    pub method_note: String,
}

struct RankRes {
    x: Vec<[f64; 6]>,
    ps: Vec<f64>,
    c: Vec<f64>,
    dp: Vec<f64>,
    dm: Vec<f64>,
    pareto: Vec<bool>,
}

fn topsis(x: &[[f64; 6]], weights: &[f64; 6]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = x.len();
    let mut norm = [0.0f64; 6];
    for j in 0..6 {
        let mut s = 0.0;
        for row in x {
            s += row[j] * row[j];
        }
        norm[j] = s.sqrt();
        if norm[j] < 1e-12 {
            norm[j] = 1.0;
        }
    }
    let mut v: Vec<[f64; 6]> = x.iter().map(|row| {
        let mut o = [0.0f64; 6];
        for j in 0..6 {
            o[j] = row[j] / norm[j] * weights[j];
        }
        o
    }).collect();
    let mut best = [f64::NEG_INFINITY; 6];
    let mut worst = [f64::INFINITY; 6];
    for row in &v {
        for j in 0..6 {
            if row[j] > best[j] {
                best[j] = row[j];
            }
            if row[j] < worst[j] {
                worst[j] = row[j];
            }
        }
    }
    let mut c = Vec::with_capacity(n);
    let mut dp_out = Vec::with_capacity(n);
    let mut dm_out = Vec::with_capacity(n);
    for row in &v {
        let mut dp = 0.0;
        let mut dm = 0.0;
        for j in 0..6 {
            dp += (row[j] - best[j]).powi(2);
            dm += (row[j] - worst[j]).powi(2);
        }
        let dp = dp.sqrt();
        let dm = dm.sqrt();
        c.push(dm / (dp + dm).max(1e-12));
        dp_out.push(dp);
        dm_out.push(dm);
    }
    let _ = &mut v;
    (c, dp_out, dm_out)
}

fn pareto_mask(x: &[[f64; 6]]) -> Vec<bool> {
    let n = x.len();
    let mut mask = vec![true; n];
    for i in 0..n {
        for j in 0..n {
            if i == j {
                continue;
            }
            let all_ge = (0..6).all(|k| x[j][k] >= x[i][k]);
            let any_gt = (0..6).any(|k| x[j][k] > x[i][k]);
            if all_ge && any_gt {
                mask[i] = false;
                break;
            }
        }
    }
    mask
}

impl TopsisDecision {
    pub fn new(assets: Arc<Assets>, oracle: crate::models::ProbModel, _meta: Value) -> TopsisDecision {
        let mut base = DraftBase::new(assets, Some(oracle));
        base.search_pool = 10;
        TopsisDecision { base, name: decision_name("ds_topsis"), method_note: decision_method_note("ds_topsis") }
    }

    fn criteria_row(&self, own: &[i64; 5], enemy: &[i64; 5], bn: &[usize], si: usize, r: usize, c: usize) -> Result<([f64; 6], f64, Option<Subscores>), String> {
        let a = &self.base.assets;
        let mut cur = *own;
        cur[r] = c as i64;
        let cur = self.base.default_fill(&cur, enemy, bn, None)?;
        let (ba, ra) = if si == 0 { (cur, *enemy) } else { (*enemy, cur) };
        let picks = [concat(&ba, &ra)];
        let mut p_side = self.base.oracle.as_ref().unwrap().predict_proba(a, &picks)[0];
        if si == 1 {
            p_side = 1.0 - p_side;
        }
        let lab = self.base.lab();
        let ev = match lab.evaluate(&ba, &ra, bn) {
            Ok(e) => e,
            Err(_) => return Ok(([p_side, 0.5, 0.5, 0.5, 0.5, 0.5], p_side, None)),
        };
        let blk = if si == 0 { &ev.blue } else { &ev.red };
        let subs = blk.subscores.clone();
        let share = a.role_prob[c * 5 + r];
        let fit = (if a.role_affinity(c, r) { 1.0 } else { 0.0 }) * (share / 0.03).min(1.0);
        let row = [p_side, subs.matchup / 100.0, subs.damage / 100.0, subs.synergy / 100.0, subs.meta / 100.0, fit];
        Ok((row, p_side, Some(subs)))
    }

    fn rank(&self, own: &[i64; 5], enemy: &[i64; 5], bn: &[usize], si: usize, r: usize, cands: &[usize]) -> Result<RankRes, String> {
        let mut rows = Vec::with_capacity(cands.len());
        let mut ps = Vec::with_capacity(cands.len());
        for &c in cands {
            let (row, p, _) = self.criteria_row(own, enemy, bn, si, r, c)?;
            rows.push(row);
            ps.push(p);
        }
        let (c, dp, dm) = topsis(&rows, &TOPSIS_WEIGHTS);
        let pareto = pareto_mask(&rows);
        Ok(RankRes { x: rows, ps, c, dp, dm, pareto })
    }

    fn optimize(&self, cur: &[i64; 5], enemy: &[i64; 5], bn: &[usize], si: usize, empty: &[usize], passes: usize) -> Result<[i64; 5], String> {
        let mut cur = *cur;
        for _ in 0..passes {
            let mut changed = false;
            for &r in empty {
                let used = DraftBase::used(&cur, enemy, bn, &[cur[r]]);
                let cands = self.base.candidates_for(r, &used, self.base.search_pool, false);
                let rk = self.rank(&cur, enemy, bn, si, r, &cands)?;
                let bi = argmax(&rk.c);
                if !cands.is_empty() && cands[bi] as i64 != cur[r] {
                    changed = true;
                    cur[r] = cands[bi] as i64;
                }
            }
            if !changed {
                break;
            }
        }
        Ok(cur)
    }

    pub fn evaluate(&self, blue: &[i64; 5], red: &[i64; 5], bans: &[usize]) -> Result<Value, String> {
        // p_blue'yu hesaplayıp explain'i elle kur
        let a = &self.base.assets;
        let (ba, ra, bn) = self.base.parse(blue, red, bans)?;
        let est = ba.iter().any(|&c| c == 0) || ra.iter().any(|&c| c == 0);
        let (pb, pr) = if est { self.base.complete_pair(&ba, &ra, &bn)? } else { (ba, ra) };
        let p_blue = self.base.oracle.as_ref().unwrap().predict_proba(a, &[concat(&pb, &pr)])[0];
        let lab = self.base.lab();
        let ev = lab.evaluate(&pb, &pr, &bn).ok();
        let weights_str = "{'win_prob': 0.25, 'matchup': 0.2, 'damage': 0.2, 'synergy': 0.2, 'meta': 0.05, 'role_fit': 0.1}";
        let explain2 = |ev: &Option<Evaluation>| -> [(Vec<String>, Value); 2] {
            let mut out: [(Vec<String>, Value); 2] = [(vec![], json!({})), (vec![], json!({}))];
            if let Some(e) = ev {
                for (si, p) in [(0usize, p_blue), (1usize, 1.0 - p_blue)] {
                    let blk = if si == 0 { &e.blue } else { &e.red };
                    let subs = &blk.subscores;
                    let mut fits = Vec::new();
                    for r in 0..5 {
                        if let Some(nm) = &blk.picks[r] {
                            if let Ok(ci) = self.base.assets.champ_index_name(nm) {
                                let share = self.base.assets.role_prob[ci * 5 + r];
                                fits.push((if self.base.assets.role_affinity(ci, r) { 1.0 } else { 0.0 }) * (share / 0.03).min(1.0));
                            } else {
                                fits.push(0.0);
                            }
                        }
                    }
                    let fit = if fits.is_empty() { 0.0 } else { fits.iter().sum::<f64>() / fits.len() as f64 };
                    let crit = json!({"win_prob": p, "matchup": subs.matchup / 100.0, "damage": subs.damage / 100.0,
                                       "synergy": subs.synergy / 100.0, "meta": subs.meta / 100.0, "role_fit": fit});
                    let notes = vec![format!(
                        "TOPSIS kriterleri: kazanma olasılığı %{:.1}, eşleşme {:.0}, hasar {:.0}, sinerji {:.0}, meta {:.0}; ağırlıklar {}.",
                        100.0 * p, subs.matchup, subs.damage, subs.synergy, subs.meta, weights_str
                    )];
                    let wmap = json!({"win_prob": 0.25, "matchup": 0.2, "damage": 0.2, "synergy": 0.2, "meta": 0.05, "role_fit": 0.1});
                    out[si] = (notes, json!({"criteria": crit, "weights": wmap}));
                }
            }
            out
        };
        let _ = ev;
        decision_evaluate(&self.base, "ds_topsis", Some(&self.method_note), Some(&explain2), blue, red, bans)
    }

    pub fn complete(&self, blue: &[i64; 5], red: &[i64; 5], bans: &[usize], side: usize, alt_top: usize) -> Result<Value, String> {
        let a = &self.base.assets;
        let (ba, ra, bn) = self.base.parse(blue, red, bans)?;
        let (own, enemy) = if side == 0 { (ba, ra) } else { (ra, ba) };
        let empty: Vec<usize> = (0..5).filter(|&r| own[r] == 0).collect();
        let base = self.base.default_fill(&own, &enemy, &bn, None)?;
        let cur = self.optimize(&base, &enemy, &bn, side, &empty, 2)?;
        let (new_ba, new_ra) = if side == 0 { (cur, enemy) } else { (enemy, cur) };
        let lab = self.base.lab();
        let ev = lab.evaluate(&new_ba, &new_ra, &bn)?;
        let blk = if side == 0 { &ev.blue } else { &ev.red };
        let p_side = self.base.predict_one(&cur, &enemy, side);
        let subs = &blk.subscores;
        let all_filled = cur.iter().all(|&c| c > 0);
        let fit_all = if all_filled {
            (0..5)
                .map(|r| {
                    let c = cur[r] as usize;
                    (if a.role_affinity(c, r) { 1.0 } else { 0.0 }) * (a.role_prob[c * 5 + r] / 0.03).min(1.0)
                })
                .sum::<f64>()
                / 5.0
        } else {
            0.0
        };
        let final_row = [p_side, subs.matchup / 100.0, subs.damage / 100.0, subs.synergy / 100.0, subs.meta / 100.0, fit_all];
        let mut alternatives = Map::new();
        for &r in &empty {
            let used = DraftBase::used(&cur, &enemy, &bn, &[cur[r]]);
            let cands = self.base.candidates_for(r, &used, self.base.search_pool, false);
            let rk = self.rank(&cur, &enemy, &bn, side, r, &cands)?;
            let mut order: Vec<usize> = (0..cands.len()).collect();
            order.sort_by(|&x, &y| rk.c[y].partial_cmp(&rk.c[x]).unwrap_or(std::cmp::Ordering::Equal));
            let cur_i = cands.iter().position(|&c| c as i64 == cur[r]);
            let cur_c = match cur_i {
                Some(i) => rk.c[i],
                None => rk.c.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
            };
            let mut alts = Vec::new();
            for j in order {
                if cands[j] as i64 == cur[r] {
                    continue;
                }
                let mut crit = Map::new();
                for k in 0..6 {
                    crit.insert(TOPSIS_CRITERIA[k].to_string(), json!(rk.x[j][k]));
                }
                alts.push(json!({
                    "champion": a.champ_name(cands[j]), "index": cands[j], "champion_id": a.champ_id(cands[j]),
                    "role": ROLES[r], "score": 100.0 * rk.c[j], "win_prob": rk.ps[j],
                    "topsis_closeness": rk.c[j], "d_plus": rk.dp[j], "d_minus": rk.dm[j], "pareto": rk.pareto[j],
                    "delta": 100.0 * (rk.c[j] - cur_c), "criteria": crit,
                }));
                if alts.len() >= alt_top {
                    break;
                }
            }
            alternatives.insert(ROLES[r].to_string(), Value::Array(alts));
        }
        let mut fc = Map::new();
        for k in 0..6 {
            fc.insert(TOPSIS_CRITERIA[k].to_string(), json!(final_row[k]));
        }
        let wmap = json!({"win_prob": 0.25, "matchup": 0.2, "damage": 0.2, "synergy": 0.2, "meta": 0.05, "role_fit": 0.1});
        let mut res = self.base.finalize_complete(
            &cur,
            &enemy,
            &bn,
            side,
            Value::Object(alternatives),
            vec![self.method_note.clone()],
            json!({"engine": "ds_topsis", "decision": "topsis", "criteria": TOPSIS_CRITERIA, "weights": wmap, "final_criteria": fc}),
        );
        res["topsis_criteria"] = Value::Object(fc2(final_row));
        Ok(res)
    }

    pub fn suggest_picks(&self, blue: &[i64; 5], red: &[i64; 5], bans: &[usize], side: usize, roles: Option<&[usize]>, top_k: usize) -> Result<Value, String> {
        let a = &self.base.assets;
        let (ba, ra, bn) = self.base.parse(blue, red, bans)?;
        let (own, enemy) = if side == 0 { (ba, ra) } else { (ra, ba) };
        let empty: Vec<usize> = (0..5).filter(|&r| own[r] == 0).collect();
        let role_list: Vec<usize> = match roles {
            Some(r) => r.to_vec(),
            None => empty.clone(),
        };
        let mut out = Map::new();
        let base = self.base.default_fill(&own, &enemy, &bn, None)?;
        for r in role_list {
            let rn = ROLES[r];
            if own[r] > 0 {
                out.insert(rn.to_string(), json!({"current": a.champ_name(own[r] as usize), "candidates": []}));
                continue;
            }
            let used = DraftBase::used(&own, &enemy, &bn, &[]);
            let cands = self.base.candidates_for(r, &used, self.base.search_pool, false);
            let rk = self.rank(&own, &enemy, &bn, side, r, &cands)?;
            let base_i = cands.iter().position(|&c| c as i64 == base[r]).unwrap_or(0);
            let base_c = rk.c.get(base_i).cloned().unwrap_or(0.0);
            let mut rows: Vec<Value> = cands
                .iter()
                .enumerate()
                .map(|(j, &c)| {
                    let mut crit = Map::new();
                    for k in 0..6 {
                        crit.insert(TOPSIS_CRITERIA[k].to_string(), json!(rk.x[j][k]));
                    }
                    json!({
                        "champion": a.champ_name(c), "index": c, "champion_id": a.champ_id(c), "role": rn,
                        "score": 100.0 * rk.c[j], "win_prob": rk.ps[j], "topsis_closeness": rk.c[j],
                        "d_plus": rk.dp[j], "d_minus": rk.dm[j], "pareto": rk.pareto[j],
                        "delta": 100.0 * (rk.c[j] - base_c), "role_affinity": a.role_affinity(c, r), "criteria": crit,
                        "reason": format!("TOPSIS yakınlığı {:.2} (ideale {:.2}, en kötüye {:.2}){}", rk.c[j], rk.dp[j], rk.dm[j], if rk.pareto[j] { "; Pareto optimal" } else { "" }),
                    })
                })
                .collect();
            rows.sort_by(|x, y| y["topsis_closeness"].as_f64().unwrap().partial_cmp(&x["topsis_closeness"].as_f64().unwrap()).unwrap());
            rows.truncate(top_k);
            out.insert(rn.to_string(), json!({"current": null, "candidates": rows}));
        }
        Ok(Value::Object(out))
    }

    pub fn suggest_bans(&self, blue: &[i64; 5], red: &[i64; 5], bans: &[usize], side: usize, top_k: usize) -> Vec<Value> {
        decision_suggest_bans(&self.base, "ds_topsis", &self.name, blue, red, bans, side, top_k, &|b, r, bn, s, roles, tk| self.suggest_picks(b, r, bn, s, roles, tk))
    }
}

fn fc2(row: [f64; 6]) -> Map<String, Value> {
    let mut fc = Map::new();
    for k in 0..6 {
        fc.insert(TOPSIS_CRITERIA[k].to_string(), json!(row[k]));
    }
    fc
}
