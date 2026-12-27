//! Eski DraftAI modeli (draft_ai/draftai/agent.py + adapter DraftAIAdapter portu):
//! hiyerarşik lojistik regresyon — şampiyon gücü + rol sapması + kompozisyon etiketleri.
#![allow(dead_code)]

use std::collections::HashSet;
use std::sync::Arc;

use serde_json::{json, Map, Value};

use crate::assets::{sigmoid, Assets, ROLES};
use crate::drafter::DraftBase;

pub struct DraftAi {
    pub assets: Arc<Assets>,
    pub n_champ: usize,
    pub strength: Vec<f64>,   // 5 x (C+1)
    pub intercept: f64,
    pub tag_names: Vec<String>,
    pub tag_diff: Vec<f64>,
    pub tag_sum: Vec<f64>,
    pub tag_matrix: Vec<f64>, // (C+1) x T
    pub n_tags: usize,
}

fn round(x: f64, nd: i32) -> f64 {
    let m = 10f64.powi(nd);
    (x * m).round() / m
}

impl DraftAi {
    pub fn new(assets: Arc<Assets>) -> DraftAi {
        let meta = assets.meta.clone();
        let da = &meta["draft_ai"]["model"];
        let c1 = assets.n_champ + 1;
        let n_tags = da["tag_names"].as_array().unwrap().len();
        let tag_names: Vec<String> = da["tag_names"].as_array().unwrap().iter().map(|v| v.as_str().unwrap().to_string()).collect();
        let tag_diff: Vec<f64> = da["tag_coef_diff"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
        let tag_sum: Vec<f64> = da["tag_coef_sum"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
        let mut strength: Vec<f64> = Vec::new();
        for row in da["champion_strength"].as_array().unwrap() {
            for v in row.as_array().unwrap() {
                strength.push(v.as_f64().unwrap());
            }
        }
        let mut tag_matrix = vec![0.0f64; c1 * n_tags];
        if let Some(obj) = da["champion_tags"].as_object() {
            for (idx_s, tags) in obj {
                if let Ok(i) = idx_s.parse::<usize>() {
                    if i < c1 {
                        for t in tags.as_array().unwrap() {
                            if let Some(ti) = tag_names.iter().position(|x| Some(x.as_str()) == t.as_str()) {
                                tag_matrix[i * n_tags + ti] = 1.0;
                            }
                        }
                    }
                }
            }
        }
        DraftAi {
            assets,
            n_champ: da["n_champions"].as_u64().unwrap() as usize,
            strength,
            intercept: da["intercept"].as_f64().unwrap(),
            tag_names,
            tag_diff,
            tag_sum,
            tag_matrix,
            n_tags,
        }
    }

    fn logit(&self, blue: &[i64; 5], red: &[i64; 5]) -> f64 {
        let c1 = self.n_champ + 1;
        let mut s = self.intercept;
        for r in 0..5 {
            if blue[r] > 0 {
                s += self.strength[r * c1 + blue[r] as usize];
            }
            if red[r] > 0 {
                s -= self.strength[r * c1 + red[r] as usize];
            }
        }
        let mut bt = vec![0.0f64; self.n_tags];
        let mut rt = vec![0.0f64; self.n_tags];
        for r in 0..5 {
            if blue[r] > 0 {
                for t in 0..self.n_tags {
                    bt[t] += self.tag_matrix[blue[r] as usize * self.n_tags + t];
                }
            }
            if red[r] > 0 {
                for t in 0..self.n_tags {
                    rt[t] += self.tag_matrix[red[r] as usize * self.n_tags + t];
                }
            }
        }
        let mut extra = 0.0;
        for t in 0..self.n_tags {
            extra += self.tag_diff[t] * (bt[t] - rt[t]) + self.tag_sum[t] * (bt[t] + rt[t]);
        }
        s + extra
    }

    fn role_candidates(&self, side_idx: usize, role_i: usize, blue: &[i64; 5], red: &[i64; 5], used: &HashSet<i64>, min_role_games: f64, meta_weight: f64, max_candidates: usize, min_role_share: f64) -> Vec<Value> {
        let a = &self.assets;
        let c1 = self.n_champ + 1;
        let counts: Vec<f64> = (0..c1).map(|c| a.role_counts[c * 5 + role_i]).collect();
        let tot: f64 = counts.iter().sum();
        let threshold = min_role_games.max(1.0).max(min_role_share * tot);
        let mut order: Vec<usize> = (0..c1).collect();
        order.sort_by(|&x, &y| counts[y].partial_cmp(&counts[x]).unwrap_or(std::cmp::Ordering::Equal));
        let valid: Vec<usize> = order
            .into_iter()
            .filter(|&c| c > 0 && counts[c] >= threshold && !used.contains(&(c as i64)))
            .take(max_candidates.max(1))
            .collect();
        if valid.is_empty() {
            return vec![];
        }
        let lp: Vec<f64> = valid.iter().map(|&c| a.role_prob[c * 5 + role_i].max(1e-12).ln()).collect();
        let lp_mean = lp.iter().sum::<f64>() / lp.len() as f64;
        let lp_std = (lp.iter().map(|x| (x - lp_mean) * (x - lp_mean)).sum::<f64>() / lp.len() as f64).sqrt();
        let z: Vec<f64> = lp.iter().map(|x| (x - lp_mean) / (lp_std + 1e-9)).collect();

        let mut base_blue = *blue;
        let mut base_red = *red;
        if side_idx == 0 {
            base_blue[role_i] = 0;
        } else {
            base_red[role_i] = 0;
        }
        let base_logit = self.logit(&base_blue, &base_red);
        let base_p_blue = sigmoid(base_logit);
        let base_p_side = if side_idx == 0 { base_p_blue } else { 1.0 - base_p_blue };

        let mut out = Vec::new();
        for (k, &c) in valid.iter().enumerate() {
            let mut nb = base_blue;
            let mut nr = base_red;
            if side_idx == 0 {
                nb[role_i] = c as i64;
            } else {
                nr[role_i] = c as i64;
            }
            let logit = self.logit(&nb, &nr);
            let delta_blue = logit - base_logit;
            let gain = if side_idx == 0 { delta_blue } else { -delta_blue };
            let meta_bonus = meta_weight * z[k];
            let p_blue = sigmoid(logit);
            let p_side = if side_idx == 0 { p_blue } else { 1.0 - p_blue };
            out.push(json!({
                "index": c,
                "champion": a.champ_name(c),
                "champion_id": a.champ_id(c),
                "role": ROLES[role_i],
                "side": if side_idx == 0 { "blue" } else { "red" },
                "utility": round(gain + meta_bonus, 5),
                "model_gain": round(gain, 5),
                "meta_bonus": round(meta_bonus, 5),
                "side_win_prob_delta": round(p_side - base_p_side, 5),
                "blue_win_prob_after": round(p_blue, 4),
                "side_win_prob_after": round(p_side, 4),
                "role_games": counts[c] as i64,
                "role_share": round(a.role_prob[c * 5 + role_i], 4),
            }));
        }
        out.sort_by(|x, y| y["utility"].as_f64().unwrap().partial_cmp(&x["utility"].as_f64().unwrap()).unwrap());
        out
    }

    pub fn suggest_picks(&self, blue: &[i64; 5], red: &[i64; 5], bans: &[usize], side: usize, roles: Option<&[usize]>, top_k: usize) -> Value {
        let a = &self.assets;
        let mut used = HashSet::new();
        for &c in blue.iter().chain(red.iter()) {
            if c > 0 {
                used.insert(c);
            }
        }
        for &b in bans {
            used.insert(b as i64);
        }
        let role_list: Vec<usize> = roles.map(|r| r.to_vec()).unwrap_or_else(|| (0..5).collect());
        let mut res = Map::new();
        for ri in role_list {
            let rn = ROLES[ri];
            let own = if side == 0 { blue } else { red };
            if own[ri] > 0 {
                res.insert(rn.to_string(), json!({"current": a.champ_name(own[ri] as usize), "candidates": []}));
                continue;
            }
            let cands = self.role_candidates(side, ri, blue, red, &used, 20.0, 0.03, 25, 0.015);
            let cands: Vec<Value> = cands.into_iter().take(top_k).collect();
            res.insert(rn.to_string(), json!({"current": null, "candidates": cands}));
        }
        Value::Object(res)
    }

    pub fn complete_team(&self, blue: &[i64; 5], red: &[i64; 5], bans: &[usize], side: usize, top_k: usize) -> Result<Value, String> {
        let a = &self.assets;
        let mut ba = *blue;
        let mut ra = *red;
        let mut used: HashSet<i64> = HashSet::new();
        for &c in ba.iter().chain(ra.iter()) {
            if c > 0 {
                used.insert(c);
            }
        }
        for &b in bans {
            used.insert(b as i64);
        }
        let empty: Vec<usize> = (0..5).filter(|&r| if side == 0 { ba[r] == 0 } else { ra[r] == 0 }).collect();
        for &r in &empty {
            let cands = self.role_candidates(side, r, &ba, &ra, &used, 20.0, 0.03, 25, 0.015);
            if cands.is_empty() {
                return Err(format!("{} için uygun aday bulunamadı", ROLES[r]));
            }
            let idx = cands[0]["index"].as_i64().unwrap();
            if side == 0 {
                ba[r] = idx;
            } else {
                ra[r] = idx;
            }
            used.insert(idx);
        }
        let mut iterations = 0;
        if !empty.is_empty() {
            for _ in 0..5 {
                let mut changed = false;
                for &r in &empty {
                    let cur = if side == 0 { ba[r] } else { ra[r] };
                    used.remove(&cur);
                    if side == 0 {
                        ba[r] = 0;
                    } else {
                        ra[r] = 0;
                    }
                    let cands = self.role_candidates(side, r, &ba, &ra, &used, 20.0, 0.03, 25, 0.015);
                    if cands.is_empty() {
                        if side == 0 {
                            ba[r] = cur;
                        } else {
                            ra[r] = cur;
                        }
                        used.insert(cur);
                        continue;
                    }
                    let best = cands[0]["index"].as_i64().unwrap();
                    if best != cur {
                        changed = true;
                    }
                    if side == 0 {
                        ba[r] = best;
                    } else {
                        ra[r] = best;
                    }
                    used.insert(best);
                }
                iterations += 1;
                if !changed {
                    break;
                }
            }
        }
        let logit = self.logit(&ba, &ra);
        let p_blue = sigmoid(logit);
        let own = if side == 0 { ba } else { ra };
        let mut picks = Map::new();
        let mut picks_ordered = Vec::new();
        for r in 0..5 {
            let nm = a.champ_name(own[r] as usize);
            picks.insert(ROLES[r].to_string(), json!(nm));
            picks_ordered.push(json!(nm));
        }
        let mut alternatives = Map::new();
        for r in 0..5 {
            let c = own[r];
            used.remove(&c);
            if side == 0 {
                ba[r] = 0;
            } else {
                ra[r] = 0;
            }
            let cands: Vec<Value> = self.role_candidates(side, r, &ba, &ra, &used, 20.0, 0.03, 25, 0.015).into_iter().take(top_k).collect();
            alternatives.insert(ROLES[r].to_string(), Value::Array(cands));
            if side == 0 {
                ba[r] = c;
            } else {
                ra[r] = c;
            }
            used.insert(c);
        }
        Ok(json!({
            "side": if side == 0 { "blue" } else { "red" },
            "picks": picks,
            "picks_ordered": picks_ordered,
            "blue_win_prob": round(p_blue, 4),
            "side_win_prob": round(if side == 0 { p_blue } else { 1.0 - p_blue }, 4),
            "refine_iterations": iterations,
            "alternatives": alternatives,
        }))
    }

    pub fn suggest_bans(&self, blue: &[i64; 5], red: &[i64; 5], bans: &[usize], side: usize, top_k: usize) -> Vec<Value> {
        let opponent = 1 - side;
        let mut used = HashSet::new();
        for &c in blue.iter().chain(red.iter()) {
            if c > 0 {
                used.insert(c);
            }
        }
        for &b in bans {
            used.insert(b as i64);
        }
        let mut best: Vec<(i64, Value)> = Vec::new();
        for r in 0..5 {
            let own = if opponent == 0 { blue } else { red };
            if own[r] > 0 {
                continue;
            }
            let cands = self.role_candidates(opponent, r, blue, red, &used, 20.0, 0.03, 25, 0.015);
            if cands.len() < 2 {
                continue;
            }
            let top = &cands[0];
            let second = &cands[1];
            let value = top["utility"].as_f64().unwrap() - second["utility"].as_f64().unwrap();
            let idx = top["index"].as_i64().unwrap();
            let rec = json!({
                "index": idx,
                "champion": top["champion"],
                "champion_id": top["champion_id"],
                "role": ROLES[r],
                "ban_value": round(value, 5),
                "opponent_gain_if_picked": top["utility"],
                "replacement_gain": second["utility"],
                "replacement_champion": second["champion"],
                "role_games": top["role_games"],
            });
            if let Some(existing) = best.iter_mut().find(|(i, _)| *i == idx) {
                if value > existing.1["ban_value"].as_f64().unwrap() {
                    existing.1 = rec;
                }
            } else {
                best.push((idx, rec));
            }
        }
        best.sort_by(|a, b| b.1["ban_value"].as_f64().unwrap().partial_cmp(&a.1["ban_value"].as_f64().unwrap()).unwrap());
        best.into_iter().take(top_k).map(|(_, v)| v).collect()
    }
}

// ===================================================================== Adapter (app/adapter.py DraftAIAdapter)
pub struct DraftAiEngine {
    pub base: DraftBase,
    pub ai: DraftAi,
}

impl DraftAiEngine {
    pub fn new(assets: Arc<Assets>) -> DraftAiEngine {
        DraftAiEngine { base: DraftBase::new(assets.clone(), None), ai: DraftAi::new(assets) }
    }

    pub fn evaluate(&self, blue: &[i64; 5], red: &[i64; 5], bans: &[usize]) -> Result<Value, String> {
        let a = &self.base.assets;
        let (ba, ra, bn) = self.base.parse(blue, red, bans)?;
        let logit = self.ai.logit(&ba, &ra);
        let p_blue = round(sigmoid(logit), 4);
        let est = ba.iter().any(|&c| c == 0) || ra.iter().any(|&c| c == 0);
        let (pb, pr) = if est { self.base.complete_pair(&ba, &ra, &bn)? } else { (ba, ra) };
        let lab = self.base.lab();
        let qev = lab.evaluate(&pb, &pr, &bn).ok();
        let mut sides = Map::new();
        for (si, p) in [(0usize, p_blue), (1usize, 1.0 - p_blue)] {
            let side = if si == 0 { "blue" } else { "red" };
            let mut q = match &qev {
                Some(e) => lab.side_json(if si == 0 { &e.blue } else { &e.red }),
                None => json!({"picks": {}, "overall": null, "grade": null, "subscores": {}, "damage": null, "archetype": null, "gaps": [], "complete": false}),
            };
            let mut notes: Vec<String> = Vec::new();
            if est {
                notes.push("Kısmi draft: eksik roller rol havuzu varsayılanıyla doldurularak kalite skorları hesaplandı.".to_string());
            }
            notes.push("Eski model yalnızca şampiyon kimliği ve takım etiketlerini kullanır; hasar karışımı ve rol eşleşmesi ayrı kriter olarak modellenmez.".to_string());
            let o = q.as_object_mut().unwrap();
            o.insert("win_prob".into(), json!(p));
            o.insert("primary".into(), json!(100.0 * p));
            o.insert("notes".into(), json!(notes));
            o.insert("details".into(), json!({"logit_blue": round(logit, 4), "side_bias_logit": round(self.ai.intercept, 4)}));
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
            "details": {"engine": "draft_ai"},
        }))
    }

    pub fn complete(&self, blue: &[i64; 5], red: &[i64; 5], bans: &[usize], side: usize, alt_top: usize) -> Result<Value, String> {
        let a = &self.base.assets;
        let (ba, ra, bn) = self.base.parse(blue, red, bans)?;
        let r = self.ai.complete_team(&ba, &ra, &bn, side, 3)?;
        let side_win_prob = r["side_win_prob"].as_f64().unwrap();
        let mut alts = Map::new();
        if let Some(obj) = r["alternatives"].as_object() {
            for (role, items) in obj {
                let mut rows = Vec::new();
                for c in items.as_array().unwrap().iter().take(alt_top) {
                    let p = c["side_win_prob_after"].as_f64().unwrap_or(side_win_prob);
                    let delta = c["side_win_prob_delta"].as_f64().unwrap_or(0.0);
                    rows.push(json!({
                        "champion": c["champion"], "index": c["index"], "champion_id": c["champion_id"],
                        "role": role, "score": 100.0 * p, "win_prob": p,
                        "delta": 100.0 * delta, "utility": c["utility"], "role_affinity": true,
                    }));
                }
                alts.insert(role.clone(), Value::Array(rows));
            }
        }
        // picks_ordered -> own_arr
        let mut own_arr = [0i64; 5];
        for (ri, v) in r["picks_ordered"].as_array().unwrap().iter().enumerate() {
            own_arr[ri] = a.champ_index_ref(v)? as i64;
        }
        let (new_ba, new_ra) = if side == 0 { (own_arr, ra) } else { (ba, own_arr) };
        let lab = self.base.lab();
        let ev = lab.evaluate(&new_ba, &new_ra, &bn).ok();
        let qs = ev.as_ref().map(|e| lab.side_json(if side == 0 { &e.blue } else { &e.red })).unwrap_or_else(|| json!({}));
        let mut picks = Map::new();
        let mut picks_array = Map::new();
        for ri in 0..5 {
            picks.insert(ROLES[ri].to_string(), json!(a.champ_name(own_arr[ri] as usize)));
            picks_array.insert(ROLES[ri].to_string(), json!(own_arr[ri]));
        }
        Ok(json!({
            "side": if side == 0 { "blue" } else { "red" },
            "picks": picks,
            "picks_ordered": r["picks_ordered"],
            "picks_array": picks_array,
            "win_prob": side_win_prob,
            "overall": qs.get("overall").cloned().unwrap_or(Value::Null),
            "grade": qs.get("grade").cloned().unwrap_or(Value::Null),
            "subscores": qs.get("subscores").cloned().unwrap_or_else(|| json!({})),
            "quality": qs,
            "alternatives": alts,
            "advice": [],
            "notes": ["Eski model: açgözlü marjinal kazanma olasılığı + koordinat inişi; verilen pick'ler korunur."],
            "details": {"engine": "draft_ai"},
        }))
    }

    pub fn suggest_picks(&self, blue: &[i64; 5], red: &[i64; 5], bans: &[usize], side: usize, roles: Option<&[usize]>, top_k: usize) -> Result<Value, String> {
        let (ba, ra, bn) = self.base.parse(blue, red, bans)?;
        let res = self.ai.suggest_picks(&ba, &ra, &bn, side, roles, top_k);
        let mut out = Map::new();
        for (role, data) in res.as_object().unwrap() {
            if data["current"].is_string() {
                out.insert(role.clone(), json!({"current": data["current"], "candidates": []}));
                continue;
            }
            let mut rows = Vec::new();
            for c in data["candidates"].as_array().unwrap() {
                let p = c["side_win_prob_after"].as_f64().unwrap_or(0.5);
                let delta = c["side_win_prob_delta"].as_f64().unwrap_or(0.0);
                rows.push(json!({
                    "champion": c["champion"], "index": c["index"], "champion_id": c["champion_id"],
                    "role": role, "score": 100.0 * p, "win_prob": p, "delta": 100.0 * delta,
                    "utility": c["utility"], "role_affinity": true,
                    "reason": "Eski model: marjinal logit kazancı + küçük meta bonusu.",
                }));
            }
            out.insert(role.clone(), json!({"current": null, "candidates": rows}));
        }
        Ok(Value::Object(out))
    }

    pub fn suggest_bans(&self, blue: &[i64; 5], red: &[i64; 5], bans: &[usize], side: usize, top_k: usize) -> Result<Vec<Value>, String> {
        let (ba, ra, bn) = self.base.parse(blue, red, bans)?;
        let res = self.ai.suggest_bans(&ba, &ra, &bn, side, top_k);
        Ok(res
            .into_iter()
            .map(|b| {
                json!({
                    "champion": b["champion"], "index": b["index"], "champion_id": b["champion_id"],
                    "role": b["role"], "ban_value": b["ban_value"],
                    "opponent_gain": b["opponent_gain_if_picked"],
                    "replacement": b["replacement_champion"], "replacement_score": b["replacement_gain"],
                    "reason": "Eski model: rakibin en değerli seçeneği ile ikinci seçeneği arasındaki marjinal fark.",
                })
            })
            .collect())
    }
}
