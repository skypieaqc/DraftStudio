//! Ortak draft arama katmanı (draft_v3/draftkit/drafter.py portu):
//! DraftBase yardımcıları + WinProbEngine (FM/MLP/GBDT/kNN/Stack ajanı).
#![allow(dead_code)]

use std::collections::HashSet;
use std::sync::Arc;

use serde_json::{json, Map, Value};

use crate::assets::{Assets, ROLES, R};
use crate::lab::{DraftLab, Evaluation};
use crate::models::{concat, ProbModel};

#[derive(Clone)]
pub struct DraftBase {
    pub assets: Arc<Assets>,
    pub oracle: Option<ProbModel>,
    pub pool_size: usize,
    pub search_pool: usize,
    pub pools: [Vec<usize>; 5],
    pub fallback: [Vec<usize>; 5],
}

impl DraftBase {
    pub fn new(assets: Arc<Assets>, oracle: Option<ProbModel>) -> DraftBase {
        let mut pools: [Vec<usize>; 5] = Default::default();
        let mut fallback: [Vec<usize>; 5] = Default::default();
        for ri in 0..5 {
            pools[ri] = assets.role_pool(ri, 0.012, 16);
            let mut order: Vec<usize> = (1..=assets.n_champ).collect();
            order.sort_by(|&a, &b| {
                let ca = assets.role_counts[a * 5 + ri];
                let cb = assets.role_counts[b * 5 + ri];
                cb.partial_cmp(&ca).unwrap_or(std::cmp::Ordering::Equal)
            });
            fallback[ri] = order;
        }
        DraftBase { assets, oracle, pool_size: 16, search_pool: 12, pools, fallback }
    }

    pub fn lab(&self) -> DraftLab {
        DraftLab::new(self.assets.clone())
    }

    pub fn parse(&self, blue: &[i64; 5], red: &[i64; 5], bans: &[usize]) -> Result<([i64; 5], [i64; 5], Vec<usize>), String> {
        self.assets.check_unique(blue, red, bans)?;
        let mut bn = bans.to_vec();
        bn.sort_unstable();
        bn.dedup();
        Ok((*blue, *red, bn))
    }

    pub fn used(ba: &[i64; 5], ra: &[i64; 5], bn: &[usize], exclude: &[i64]) -> HashSet<i64> {
        let mut u: HashSet<i64> = HashSet::new();
        for &c in ba.iter().chain(ra.iter()) {
            if c > 0 {
                u.insert(c);
            }
        }
        for &c in bn {
            u.insert(c as i64);
        }
        for &c in exclude {
            u.remove(&c);
        }
        u
    }

    pub fn candidates_for(&self, role_i: usize, used: &HashSet<i64>, limit: usize, affinity_first: bool) -> Vec<usize> {
        let limit = if limit == 0 { self.pool_size } else { limit };
        let mut pool: Vec<usize> = self.pools[role_i].iter().copied().filter(|c| !used.contains(&(*c as i64))).take(limit).collect();
        if pool.len() < limit {
            let extra: Vec<usize> = self.fallback[role_i]
                .iter()
                .copied()
                .filter(|c| !used.contains(&(*c as i64)) && !pool.contains(c))
                .take(limit - pool.len())
                .collect();
            pool.extend(extra);
        }
        if affinity_first {
            let a = &self.assets;
            let pool_ref = self.pools[role_i].clone();
            pool.sort_by_key(|&c| {
                let aff = a.role_affinity(c, role_i);
                let rank = pool_ref.iter().position(|&x| x == c).unwrap_or(999);
                (!aff, rank)
            });
        }
        pool
    }

    pub fn default_fill(&self, arr: &[i64; 5], enemy: &[i64; 5], bn: &[usize], roles: Option<&[usize]>) -> Result<[i64; 5], String> {
        let mut out = *arr;
        let mut used = Self::used(arr, enemy, bn, &[]);
        let role_list: Vec<usize> = match roles {
            Some(r) => r.to_vec(),
            None => (0..5).filter(|&r| out[r] == 0).collect(),
        };
        for r in role_list {
            if out[r] != 0 {
                continue;
            }
            let pool = self.candidates_for(r, &used, 1, false);
            if pool.is_empty() {
                return Err(format!("{} için uygun aday bulunamadı", ROLES[r]));
            }
            out[r] = pool[0] as i64;
            used.insert(pool[0] as i64);
        }
        Ok(out)
    }

    pub fn complete_pair(&self, ba: &[i64; 5], ra: &[i64; 5], bn: &[usize]) -> Result<([i64; 5], [i64; 5]), String> {
        let mut b = *ba;
        let mut r = *ra;
        let mut used = Self::used(ba, ra, bn, &[]);
        for ri in 0..R {
            if b[ri] == 0 {
                let pool = self.candidates_for(ri, &used, 1, false);
                if pool.is_empty() {
                    return Err(format!("{} için uygun aday bulunamadı", ROLES[ri]));
                }
                b[ri] = pool[0] as i64;
                used.insert(pool[0] as i64);
            }
        }
        for ri in 0..R {
            if r[ri] == 0 {
                let pool = self.candidates_for(ri, &used, 1, false);
                if pool.is_empty() {
                    return Err(format!("{} için uygun aday bulunamadı", ROLES[ri]));
                }
                r[ri] = pool[0] as i64;
                used.insert(pool[0] as i64);
            }
        }
        Ok((b, r))
    }

    pub fn predict_side(&self, owns: &[[i64; 5]], enemy: &[i64; 5], side_i: usize) -> Vec<f64> {
        let oracle = self.oracle.as_ref().expect("oracle yok");
        let picks: Vec<_> = owns
            .iter()
            .map(|o| if side_i == 0 { concat(o, enemy) } else { concat(enemy, o) })
            .collect();
        let p_blue = oracle.predict_proba(&self.assets, &picks);
        if side_i == 0 {
            p_blue
        } else {
            p_blue.into_iter().map(|p| 1.0 - p).collect()
        }
    }

    pub fn predict_one(&self, own: &[i64; 5], enemy: &[i64; 5], side_i: usize) -> f64 {
        self.predict_side(&[ *own ], enemy, side_i)[0]
    }

    pub fn quality_eval(&self, ba: &[i64; 5], ra: &[i64; 5], bn: &[usize]) -> Option<Evaluation> {
        self.lab().evaluate(ba, ra, bn).ok()
    }

    pub fn finalize_complete(
        &self,
        cur: &[i64; 5],
        enemy: &[i64; 5],
        bn: &[usize],
        si: usize,
        alternatives: Value,
        notes: Vec<String>,
        details: Value,
    ) -> Value {
        let a = &self.assets;
        let (new_ba, new_ra) = if si == 0 { (*cur, *enemy) } else { (*enemy, *cur) };
        let p_side = self.predict_one(cur, enemy, si);
        let lab = self.lab();
        let ev = lab.evaluate(&new_ba, &new_ra, bn).ok();
        let qs = ev.as_ref().map(|e| lab.side_json(if si == 0 { &e.blue } else { &e.red })).unwrap_or_else(|| json!({}));
        let mut picks = Map::new();
        let mut picks_array = Map::new();
        let mut picks_ordered = Vec::new();
        for r in 0..5 {
            let nm = a.champ_name(cur[r] as usize);
            picks.insert(ROLES[r].to_string(), json!(nm));
            picks_array.insert(ROLES[r].to_string(), json!(cur[r]));
            picks_ordered.push(json!(nm));
        }
        let side = if si == 0 { "blue" } else { "red" };
        let overall = qs.get("overall").cloned().unwrap_or(Value::Null);
        let grade = qs.get("grade").cloned().unwrap_or(Value::Null);
        let subscores = qs.get("subscores").cloned().unwrap_or_else(|| json!({}));
        json!({
            "side": side,
            "picks": picks,
            "picks_ordered": picks_ordered,
            "picks_array": picks_array,
            "win_prob": p_side,
            "overall": overall,
            "grade": grade,
            "subscores": subscores,
            "quality": qs,
            "alternatives": alternatives,
            "advice": [],
            "notes": notes,
            "details": details,
        })
    }
}

fn design_of(meta: &Value) -> String {
    meta.get("design").and_then(|v| v.as_str()).unwrap_or("").to_string()
}

fn name_of(meta: &Value) -> String {
    meta.get("name").and_then(|v| v.as_str()).unwrap_or("").to_string()
}

// ============================================================ WinProbEngine
#[derive(Clone)]
pub struct WinProbEngine {
    pub base: DraftBase,
    pub id: String,
    pub name: String,
    pub meta: Value,
    pub method_note: Option<String>,
}

impl WinProbEngine {
    pub fn new(id: &str, model: ProbModel, assets: Arc<Assets>, meta: Value) -> WinProbEngine {
        WinProbEngine {
            base: DraftBase::new(assets, Some(model)),
            id: id.to_string(),
            name: name_of(&meta),
            meta,
            method_note: None,
        }
    }

    pub fn from_base(base: DraftBase, id: &str, meta: Value, method_note: Option<String>) -> WinProbEngine {
        WinProbEngine { base, id: id.to_string(), name: name_of(&meta), meta, method_note }
    }

    // ------------------------------------------------------------ evaluate
    pub fn evaluate(&self, blue: &[i64; 5], red: &[i64; 5], bans: &[usize]) -> Result<Value, String> {
        let a = &self.base.assets;
        let (ba, ra, bn) = self.base.parse(blue, red, bans)?;
        let est = ba.iter().any(|&c| c == 0) || ra.iter().any(|&c| c == 0);
        let (pb, pr) = if est { self.base.complete_pair(&ba, &ra, &bn)? } else { (ba, ra) };
        let picks = [concat(&pb, &pr)];
        let p_blue = self.base.oracle.as_ref().unwrap().predict_proba(a, &picks)[0];
        let lab = self.base.lab();
        let ev = lab.evaluate(&pb, &pr, &bn);
        let mut sides = Map::new();
        for (side_i, p) in [(0usize, p_blue), (1usize, 1.0 - p_blue)] {
            let side = if side_i == 0 { "blue" } else { "red" };
            let mut q = match &ev {
                Ok(e) => lab.side_json(if side_i == 0 { &e.blue } else { &e.red }),
                Err(_) => json!({"picks": {}, "overall": null, "grade": null, "subscores": {}, "damage": null, "archetype": null, "gaps": [], "complete": false}),
            };
            let notes = if est { json!(["Kısmi draft: eksik roller rol havuzu varsayılanıyla doldurularak olasılık tahmin edildi."]) } else { json!([]) };
            let o = q.as_object_mut().unwrap();
            o.insert("win_prob".into(), json!(p));
            o.insert("primary".into(), json!(100.0 * p));
            o.insert("notes".into(), notes);
            sides.insert(side.to_string(), q);
        }
        // orijinal (varsayılanla doldurulmamış) pick'ler
        for (side, arr) in [("blue", &ba), ("red", &ra)] {
            let mut picks = Map::new();
            for r in 0..5 {
                let nm = if arr[r] > 0 { json!(a.champ_name(arr[r] as usize)) } else { Value::Null };
                picks.insert(ROLES[r].to_string(), nm);
            }
            sides.get_mut(side).unwrap().as_object_mut().unwrap().insert("picks".into(), Value::Object(picks));
        }
        let p_c = p_blue.clamp(1e-7, 1.0 - 1e-7);
        let logit_blue = (p_c / (1.0 - p_c)).ln();
        Ok(json!({
            "blue": sides["blue"], "red": sides["red"], "estimated": est,
            "details": {"model": self.id, "logit_blue": logit_blue},
        }))
    }

    // ------------------------------------------------------------ optimize
    pub fn optimize(&self, cur: &[i64; 5], enemy: &[i64; 5], bn: &[usize], empty: &[usize], side_i: usize, passes: usize) -> [i64; 5] {
        let mut cur = *cur;
        if empty.is_empty() {
            return cur;
        }
        for _ in 0..passes {
            let mut changed = false;
            for &r in empty {
                let used = DraftBase::used(&cur, enemy, bn, &[cur[r]]);
                let cands = self.base.candidates_for(r, &used, self.base.search_pool, false);
                let variants: Vec<[i64; 5]> = cands
                    .iter()
                    .map(|&c| {
                        let mut v = cur;
                        v[r] = c as i64;
                        v
                    })
                    .collect();
                let ps = self.base.predict_side(&variants, enemy, side_i);
                let mut bi = 0usize;
                for i in 1..ps.len() {
                    if ps[i] > ps[bi] {
                        bi = i;
                    }
                }
                if !cands.is_empty() && cands[bi] as i64 != cur[r] {
                    changed = true;
                    cur[r] = cands[bi] as i64;
                }
            }
            if !changed {
                break;
            }
        }
        cur
    }

    // ------------------------------------------------------------ complete
    pub fn complete(&self, blue: &[i64; 5], red: &[i64; 5], bans: &[usize], side: usize, alt_top: usize) -> Result<Value, String> {
        let a = &self.base.assets;
        let (ba, ra, bn) = self.base.parse(blue, red, bans)?;
        let own = if side == 0 { ba } else { ra };
        let enemy = if side == 0 { ra } else { ba };
        let empty: Vec<usize> = (0..5).filter(|&r| own[r] == 0).collect();
        let base_own = self.base.default_fill(&own, &enemy, &bn, None)?;
        let cur = self.optimize(&base_own, &enemy, &bn, &empty, side, 3);
        let p_side = self.base.predict_one(&cur, &enemy, side);
        let lab = self.base.lab();
        let (new_ba, new_ra) = if side == 0 { (cur, enemy) } else { (enemy, cur) };
        let ev = lab.evaluate(&new_ba, &new_ra, &bn).ok();
        let qs = ev.as_ref().map(|e| lab.side_json(if side == 0 { &e.blue } else { &e.red })).unwrap_or_else(|| json!({}));

        let mut alternatives = Map::new();
        for &r in &empty {
            let used_other = DraftBase::used(&cur, &enemy, &bn, &[cur[r]]);
            let cands = self.base.candidates_for(r, &used_other, self.base.search_pool, false);
            let variants: Vec<[i64; 5]> = cands
                .iter()
                .map(|&c| {
                    let mut v = cur;
                    v[r] = c as i64;
                    v
                })
                .collect();
            let ps = self.base.predict_side(&variants, &enemy, side);
            let mut order: Vec<usize> = (0..cands.len()).collect();
            order.sort_by(|&x, &y| ps[y].partial_cmp(&ps[x]).unwrap_or(std::cmp::Ordering::Equal));
            let mut alts = Vec::new();
            for j in order {
                if cands[j] as i64 == cur[r] {
                    continue;
                }
                alts.push(json!({
                    "champion": a.champ_name(cands[j]),
                    "index": cands[j],
                    "champion_id": a.champ_id(cands[j]),
                    "role": ROLES[r],
                    "win_prob": ps[j],
                    "score": 100.0 * ps[j],
                    "delta": ps[j] - p_side,
                }));
                if alts.len() >= alt_top {
                    break;
                }
            }
            alternatives.insert(ROLES[r].to_string(), Value::Array(alts));
        }

        let mut picks = Map::new();
        let mut picks_array = Map::new();
        let mut picks_ordered = Vec::new();
        for r in 0..5 {
            let nm = a.champ_name(cur[r] as usize);
            picks.insert(ROLES[r].to_string(), json!(nm));
            picks_array.insert(ROLES[r].to_string(), json!(cur[r]));
            picks_ordered.push(json!(nm));
        }
        let fixed_roles: Vec<&str> = (0..5).filter(|&r| own[r] > 0).map(|r| ROLES[r]).collect();
        let mut res = json!({
            "side": if side == 0 { "blue" } else { "red" },
            "picks": picks,
            "picks_ordered": picks_ordered,
            "picks_array": picks_array,
            "win_prob": p_side,
            "overall": qs.get("overall").cloned().unwrap_or(Value::Null),
            "grade": qs.get("grade").cloned().unwrap_or(Value::Null),
            "subscores": qs.get("subscores").cloned().unwrap_or_else(|| json!({})),
            "quality": qs,
            "alternatives": alternatives,
            "advice": [],
            "notes": [design_of(&self.meta)],
            "details": {"model": self.id, "fixed_roles": fixed_roles},
        });
        if let Some(mn) = &self.method_note {
            res["notes"] = json!([mn]);
            res["details"]["engine"] = json!(self.id);
            res["details"]["decision"] = json!("greedy");
        }
        Ok(res)
    }

    // ------------------------------------------------------------ suggest_picks
    pub fn suggest_picks(&self, blue: &[i64; 5], red: &[i64; 5], bans: &[usize], side: usize, roles: Option<&[usize]>, top_k: usize) -> Result<Value, String> {
        let a = &self.base.assets;
        let (ba, ra, bn) = self.base.parse(blue, red, bans)?;
        let own = if side == 0 { ba } else { ra };
        let enemy = if side == 0 { ra } else { ba };
        let empty: Vec<usize> = (0..5).filter(|&r| own[r] == 0).collect();
        let role_list: Vec<usize> = match roles {
            Some(r) => r.to_vec(),
            None => empty.clone(),
        };
        let mut out = Map::new();
        if empty.is_empty() {
            for ri in role_list {
                out.insert(ROLES[ri].to_string(), json!({"current": a.champ_name(own[ri] as usize), "candidates": []}));
            }
            return Ok(Value::Object(out));
        }
        let base = self.base.default_fill(&own, &enemy, &bn, None)?;
        let p_base = self.base.predict_one(&base, &enemy, side);
        for ri in role_list {
            let rn = ROLES[ri];
            if own[ri] > 0 {
                out.insert(rn.to_string(), json!({"current": a.champ_name(own[ri] as usize), "candidates": []}));
                continue;
            }
            let used_other = DraftBase::used(&base, &enemy, &bn, &[base[ri]]);
            let cands = self.base.candidates_for(ri, &used_other, self.base.search_pool, false);
            let variants: Vec<[i64; 5]> = cands
                .iter()
                .map(|&c| {
                    let mut v = base;
                    v[ri] = c as i64;
                    v
                })
                .collect();
            let ps = self.base.predict_side(&variants, &enemy, side);
            let mut rows: Vec<Value> = Vec::new();
            for (k, &c) in cands.iter().enumerate() {
                let p = ps[k];
                rows.push(json!({
                    "champion": a.champ_name(c),
                    "index": c,
                    "champion_id": a.champ_id(c),
                    "role": rn,
                    "score": 100.0 * p,
                    "win_prob": p,
                    "delta": p - p_base,
                    "role_affinity": a.role_affinity(c, ri),
                }));
            }
            rows.sort_by(|x, y| y["win_prob"].as_f64().unwrap().partial_cmp(&x["win_prob"].as_f64().unwrap()).unwrap());
            rows.truncate(top_k);
            out.insert(rn.to_string(), json!({"current": null, "candidates": rows}));
        }
        Ok(Value::Object(out))
    }

    // ------------------------------------------------------------ suggest_bans
    pub fn suggest_bans(&self, blue: &[i64; 5], red: &[i64; 5], bans: &[usize], side: usize, top_k: usize) -> Result<Vec<Value>, String> {
        let opp = 1 - side;
        let sug = self.suggest_picks(blue, red, bans, opp, None, 4)?;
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
                "champion": a["champion"], "index": idx, "champion_id": a["champion_id"], "role": role,
                "ban_value": val, "opponent_gain": a["score"],
                "replacement": b["champion"], "replacement_score": b["score"],
                "reason": format!("Rakip için en değerli {} seçeneği; banlanınca yerine {} gelir ({:.1} → {:.1}).",
                    role, b["champion"].as_str().unwrap_or(""), a["score"].as_f64().unwrap(), b["score"].as_f64().unwrap()),
            });
            if let Some(existing) = best.iter_mut().find(|(i, _)| *i == idx) {
                if val > existing.1["ban_value"].as_f64().unwrap() {
                    existing.1 = rec;
                }
            } else {
                best.push((idx, rec));
            }
        }
        best.sort_by(|a, b| b.1["ban_value"].as_f64().unwrap().partial_cmp(&a.1["ban_value"].as_f64().unwrap()).unwrap());
        Ok(best.into_iter().take(top_k).map(|(_, v)| v).collect())
    }
}
