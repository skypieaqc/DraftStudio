//! Model kayıt defteri (app/adapter.py ModelRegistry portu): 12 motoru
//! ortak API (evaluate / complete / suggest_picks / suggest_bans / compare)
//! arkasında toplar ve Türkçe yorum/not zenginleştirmesini uygular.
#![allow(dead_code)]

use std::collections::HashMap;
use std::sync::Arc;

use serde_json::{json, Map, Value};

use crate::assets::{Assets, ROLE_LONG_TR, ROLES};
use crate::commentary;
use crate::decisions::{GreedyDecision, ExpertDecision, MinimaxDecision, MctsDecision, TopsisDecision};
use crate::draftai::DraftAiEngine;
use crate::drafter::WinProbEngine;
use crate::lab::DraftLab;
use crate::lab_drafter::DraftV2Engine;
use crate::models::{ModelStore, ProbModel};

pub enum Engine {
    Win(WinProbEngine),
    Greedy(GreedyDecision),
    Minimax(MinimaxDecision),
    Mcts(MctsDecision),
    Expert(ExpertDecision),
    Topsis(TopsisDecision),
    DraftAi(DraftAiEngine),
    DraftV2(DraftV2Engine),
}

impl Engine {
    fn evaluate(&self, b: &[i64; 5], r: &[i64; 5], bans: &[usize]) -> Result<Value, String> {
        match self {
            Engine::Win(e) => e.evaluate(b, r, bans),
            Engine::Greedy(e) => e.evaluate(b, r, bans),
            Engine::Minimax(e) => e.evaluate(b, r, bans),
            Engine::Mcts(e) => e.evaluate(b, r, bans),
            Engine::Expert(e) => e.evaluate(b, r, bans),
            Engine::Topsis(e) => e.evaluate(b, r, bans),
            Engine::DraftAi(e) => e.evaluate(b, r, bans),
            Engine::DraftV2(e) => e.evaluate(b, r, bans),
        }
    }

    fn complete(&self, b: &[i64; 5], r: &[i64; 5], bans: &[usize], side: usize, alt_top: usize) -> Result<Value, String> {
        match self {
            Engine::Win(e) => e.complete(b, r, bans, side, alt_top),
            Engine::Greedy(e) => e.complete(b, r, bans, side, alt_top),
            Engine::Minimax(e) => e.complete(b, r, bans, side, alt_top),
            Engine::Mcts(e) => e.complete(b, r, bans, side, alt_top),
            Engine::Expert(e) => e.complete(b, r, bans, side, alt_top),
            Engine::Topsis(e) => e.complete(b, r, bans, side, alt_top),
            Engine::DraftAi(e) => e.complete(b, r, bans, side, alt_top),
            Engine::DraftV2(e) => e.complete(b, r, bans, side, alt_top),
        }
    }

    fn suggest_picks(&self, b: &[i64; 5], r: &[i64; 5], bans: &[usize], side: usize, roles: Option<&[usize]>, top_k: usize) -> Result<Value, String> {
        match self {
            Engine::Win(e) => e.suggest_picks(b, r, bans, side, roles, top_k),
            Engine::Greedy(e) => e.suggest_picks(b, r, bans, side, roles, top_k),
            Engine::Minimax(e) => e.suggest_picks(b, r, bans, side, roles, top_k),
            Engine::Mcts(e) => e.suggest_picks(b, r, bans, side, roles, top_k),
            Engine::Expert(e) => e.suggest_picks(b, r, bans, side, roles, top_k),
            Engine::Topsis(e) => e.suggest_picks(b, r, bans, side, roles, top_k),
            Engine::DraftAi(e) => e.suggest_picks(b, r, bans, side, roles, top_k),
            Engine::DraftV2(e) => e.suggest_picks(b, r, bans, side, roles, top_k),
        }
    }

    fn suggest_bans(&self, b: &[i64; 5], r: &[i64; 5], bans: &[usize], side: usize, top_k: usize) -> Result<Vec<Value>, String> {
        match self {
            Engine::Win(e) => Ok(e.suggest_bans(b, r, bans, side, top_k)?),
            Engine::Greedy(e) => Ok(e.suggest_bans(b, r, bans, side, top_k)),
            Engine::Minimax(e) => Ok(e.suggest_bans(b, r, bans, side, top_k)),
            Engine::Mcts(e) => Ok(e.suggest_bans(b, r, bans, side, top_k)),
            Engine::Expert(e) => Ok(e.suggest_bans(b, r, bans, side, top_k)),
            Engine::Topsis(e) => Ok(e.suggest_bans(b, r, bans, side, top_k)),
            Engine::DraftAi(e) => e.suggest_bans(b, r, bans, side, top_k),
            Engine::DraftV2(e) => e.suggest_bans(b, r, bans, side, top_k),
        }
    }
}

pub struct Registry {
    pub assets: Arc<Assets>,
    engines: HashMap<String, Engine>,
    oracle: Option<ProbModel>,
}

impl Registry {
    pub fn new() -> Registry {
        Registry { assets: Arc::new(Assets::load()), engines: HashMap::new(), oracle: None }
    }

    pub fn with_assets(assets: Arc<Assets>) -> Registry {
        Registry { assets, engines: HashMap::new(), oracle: None }
    }

    pub fn models(&self) -> &Vec<Value> {
        self.assets.models_defs.as_array().unwrap()
    }

    pub fn model_info(&self, id: &str) -> Result<Value, String> {
        self.models()
            .iter()
            .find(|m| m["id"].as_str() == Some(id))
            .cloned()
            .ok_or_else(|| format!("Bilinmeyen model: {id}"))
    }

    fn mlp_oracle(&mut self) -> Result<ProbModel, String> {
        if self.oracle.is_none() {
            self.oracle = Some(ModelStore::load("mlp", &self.assets)?);
        }
        Ok(self.oracle.clone().unwrap())
    }

    fn engine(&mut self, id: &str) -> Result<&Engine, String> {
        if !self.engines.contains_key(id) {
            let assets = self.assets.clone();
            let eng = match id {
                "fm" | "mlp" | "gbdt" | "knn" | "stack" => {
                    let model = ModelStore::load(id, &assets)?;
                    let def = self.model_info(id)?;
                    Engine::Win(WinProbEngine::new(id, model, assets, def))
                }
                "ds_greedy" => {
                    let oracle = self.mlp_oracle()?;
                    let def = self.model_info(id)?;
                    Engine::Greedy(GreedyDecision::new(assets, oracle, def))
                }
                "ds_minimax" => {
                    let oracle = self.mlp_oracle()?;
                    let def = self.model_info(id)?;
                    Engine::Minimax(MinimaxDecision::new(assets, oracle, def))
                }
                "ds_mcts" => {
                    let oracle = self.mlp_oracle()?;
                    let def = self.model_info(id)?;
                    Engine::Mcts(MctsDecision::new(assets, oracle, def))
                }
                "ds_expert" => {
                    let oracle = self.mlp_oracle()?;
                    let def = self.model_info(id)?;
                    Engine::Expert(ExpertDecision::new(assets, oracle, def))
                }
                "ds_topsis" => {
                    let oracle = self.mlp_oracle()?;
                    let def = self.model_info(id)?;
                    Engine::Topsis(TopsisDecision::new(assets, oracle, def))
                }
                "draft_ai" => Engine::DraftAi(DraftAiEngine::new(assets)),
                "draft_v2" => Engine::DraftV2(DraftV2Engine::new(assets)),
                _ => return Err(format!("Bilinmeyen model: {id}")),
            };
            self.engines.insert(id.to_string(), eng);
        }
        Ok(self.engines.get(id).unwrap())
    }

    pub fn lab(&self) -> DraftLab {
        DraftLab::new(self.assets.clone())
    }

    fn parse_inputs(&self, blue: &Value, red: &Value, bans: &Value) -> Result<([i64; 5], [i64; 5], Vec<usize>), String> {
        let ba = self.assets.team_from_value(blue, "blue")?;
        let ra = self.assets.team_from_value(red, "red")?;
        let bn = self.assets.bans_from_value(bans)?;
        Ok((ba, ra, bn))
    }

    fn commentary_for(&self, res: &Value, side: usize) -> String {
        let lab = self.lab();
        let mut b = [0i64; 5];
        let mut r = [0i64; 5];
        for (i, rn) in ROLES.iter().enumerate() {
            if let Some(v) = res["blue"]["picks"].get(*rn) {
                if let Some(s) = v.as_str() {
                    if let Ok(c) = self.assets.champ_index_name(s) {
                        b[i] = c as i64;
                    }
                }
            }
            if let Some(v) = res["red"]["picks"].get(*rn) {
                if let Some(s) = v.as_str() {
                    if let Ok(c) = self.assets.champ_index_name(s) {
                        r[i] = c as i64;
                    }
                }
            }
        }
        let bans: Vec<usize> = res
            .get("bans")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_str()).filter_map(|s| self.assets.champ_index_name(s).ok()).collect())
            .unwrap_or_default();
        match lab.evaluate(&b, &r, &bans) {
            Ok(ev) => commentary::render(&lab, &ev, side, None, None, None),
            Err(_) => String::new(),
        }
    }

    // ------------------------------------------------------------ evaluate
    pub fn evaluate(&mut self, model_id: &str, blue: &Value, red: &Value, bans: &Value) -> Result<Value, String> {
        let def = self.model_info(model_id)?;
        let (ba, ra, bn) = self.parse_inputs(blue, red, bans)?;
        let res = self.engine(model_id)?.evaluate(&ba, &ra, &bn)?;
        let pm = def["primary_mode"].clone();
        let mut clean = json!({
            "model": def,
            "primary_mode": pm,
            "blue": res["blue"], "red": res["red"],
            "estimated": res.get("estimated").and_then(|v| v.as_bool()).unwrap_or(false),
            "bans": bn.iter().map(|&c| self.assets.champ_name(c)).collect::<Vec<_>>(),
        });
        // model notları
        let mut notes_txt: Vec<String> = Vec::new();
        for side in ["blue", "red"] {
            if let Some(arr) = res[side]["notes"].as_array() {
                for n in arr {
                    if let Some(s) = n.as_str() {
                        if !s.is_empty() && !notes_txt.contains(&s.to_string()) {
                            notes_txt.push(s.to_string());
                        }
                    }
                }
            }
        }
        let details = res.get("details").cloned().unwrap_or_else(|| json!({}));
        if details["engine"].as_str() == Some("ds_expert") {
            let mut lines: Vec<String> = vec!["".to_string(), "KURAL MOTORU GEREKÇELERİ".to_string()];
            for (side, blk) in [("blue", &res["blue"]), ("red", &res["red"])] {
                let dd = &blk["details"];
                if let Some(rules) = dd["rules"].as_array() {
                    if !rules.is_empty() {
                        let lbl = if side == "blue" { "MAVİ" } else { "KIRMIZI" };
                        lines.push(format!(" {} — kural skoru {:.0}/100:", lbl, dd["rule_score"].as_f64().unwrap_or(0.0)));
                        for r in rules {
                            let delta = r["delta"].as_f64().unwrap_or(0.0);
                            let passed = r["passed"].as_bool().unwrap_or(true);
                            if delta.abs() >= 3.0 || !passed {
                                lines.push(format!("   • {}: {:+.0} — {}", r["rule"].as_str().unwrap_or(""), delta, r["detail"].as_str().unwrap_or("")));
                            }
                        }
                    }
                }
            }
            notes_txt.push(lines.join("\n"));
        }
        if !notes_txt.is_empty() {
            clean["notes"] = json!(notes_txt);
        }
        clean["commentary"] = json!(self.commentary_for(&res, 0));
        clean["details"] = details;
        Ok(clean)
    }

    // ------------------------------------------------------------ complete
    pub fn complete(&mut self, model_id: &str, blue: &Value, red: &Value, bans: &Value, side: &str) -> Result<Value, String> {
        let def = self.model_info(model_id)?;
        let si = crate::assets::side_index(side).ok_or_else(|| format!("Bilinmeyen taraf: {side}"))?;
        let (ba_in, ra_in, bn) = self.parse_inputs(blue, red, bans)?;
        let mut res = self.engine(model_id)?.complete(&ba_in, &ra_in, &bn, si, 3)?;
        // alternatiflerde eksik champion_id alanlarını tamamla
        if let Some(obj) = res["alternatives"].as_object_mut() {
            for (_role, arr) in obj.iter_mut() {
                if let Some(list) = arr.as_array_mut() {
                    for c in list.iter_mut() {
                        if let Some(o) = c.as_object_mut() {
                            if !o.contains_key("champion_id") || o["champion_id"].is_null() {
                                if let Some(ch) = o.get("champion").and_then(|v| v.as_str()) {
                                    if let Ok(ci) = self.assets.champ_index_name(ch) {
                                        o.insert("champion_id".into(), json!(self.assets.champ_id(ci)));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        res["model"] = def.clone();
        res["primary_mode"] = def["primary_mode"].clone();
        // tamamlanan pick'lerle DraftLab yorumu
        let mut own_arr = [0i64; 5];
        if let Some(arr) = res["picks_ordered"].as_array() {
            for (i, v) in arr.iter().enumerate().take(5) {
                own_arr[i] = self.assets.champ_index_ref(v)? as i64;
            }
        }
        let (ba, ra) = if si == 0 { (own_arr, ra_in) } else { (ba_in, own_arr) };
        let lab = self.lab();
        let ev = lab.evaluate(&ba, &ra, &bn).ok();
        let txt = match &ev {
            Some(e) => {
                if model_id == "draft_v2" {
                    commentary::render(&lab, e, si, None, res.get("alternatives"), res.get("advice"))
                } else {
                    commentary::render(&lab, e, si, None, None, None)
                }
            }
            None => String::new(),
        };
        let mut extra_blocks: Vec<String> = Vec::new();
        if let Some(notes) = res["notes"].as_array() {
            let joined: Vec<&str> = notes.iter().filter_map(|v| v.as_str()).collect();
            if !joined.is_empty() {
                extra_blocks.push(joined.join("\n"));
            }
        }
        if model_id != "draft_v2" {
            if let Some(alts) = res["alternatives"].as_object() {
                if !alts.is_empty() {
                    let mut lines = vec!["ALTERNATİFLER (aynı bağlamda)".to_string()];
                    for rn in ROLES {
                        let rows = match alts.get(rn).and_then(|v| v.as_array()) {
                            Some(r) if !r.is_empty() => r,
                            _ => continue,
                        };
                        let mut parts = Vec::new();
                        for c in rows.iter().take(3) {
                            if let Some(wp) = c["win_prob"].as_f64() {
                                parts.push(format!(
                                    "{} (kazanma %{:.1}, Δ {:+.1})",
                                    c["champion"].as_str().unwrap_or(""),
                                    100.0 * wp,
                                    c["delta"].as_f64().unwrap_or(0.0)
                                ));
                            } else {
                                parts.push(format!("{} ({:.1})", c["champion"].as_str().unwrap_or(""), c["score"].as_f64().unwrap_or(0.0)));
                            }
                        }
                        lines.push(format!("  {:<8} → {}", rn, parts.join(", ")));
                    }
                    extra_blocks.push(lines.join("\n"));
                }
            }
            if let Some(adv) = res["advice"].as_array() {
                if !adv.is_empty() {
                    let mut lines = vec!["DENGE ÖNERİSİ".to_string()];
                    for a in adv {
                        if a.get("suggested").is_some() {
                            lines.push(format!("  {}: {} → {}", a["role"].as_str().unwrap_or(""), a["current"].as_str().unwrap_or(""), a["suggested"].as_str().unwrap_or("")));
                        }
                    }
                    if lines.len() > 1 {
                        extra_blocks.push(lines.join("\n"));
                    }
                }
            }
        }
        let mut blocks: Vec<String> = Vec::new();
        if !txt.is_empty() {
            blocks.push(txt);
        }
        blocks.extend(extra_blocks);
        res["commentary"] = json!(blocks.join("\n\n"));
        Ok(res)
    }

    // ------------------------------------------------------------ suggest_picks
    pub fn suggest_picks(&mut self, model_id: &str, blue: &Value, red: &Value, bans: &Value, side: &str, roles: Option<&[usize]>, top_k: usize) -> Result<Value, String> {
        let def = self.model_info(model_id)?;
        let si = crate::assets::side_index(side).ok_or_else(|| format!("Bilinmeyen taraf: {side}"))?;
        let (ba, ra, bn) = self.parse_inputs(blue, red, bans)?;
        let res = self.engine(model_id)?.suggest_picks(&ba, &ra, &bn, si, roles, top_k)?;
        let mut out = Map::new();
        for (role, data) in res.as_object().unwrap() {
            let mut rows = Vec::new();
            for c in data["candidates"].as_array().unwrap() {
                let mut d = c.clone();
                let o = d.as_object_mut().unwrap();
                if !o.contains_key("champion_id") {
                    o.insert("champion_id".into(), Value::Null);
                }
                if !o.contains_key("role") {
                    o.insert("role".into(), json!(role));
                }
                rows.push(d);
            }
            out.insert(role.clone(), json!({"current": data["current"], "candidates": rows}));
        }
        Ok(json!({"model": def, "side": if si == 0 { "blue" } else { "red" }, "suggestions": out}))
    }

    pub fn suggest_bans(&mut self, model_id: &str, blue: &Value, red: &Value, bans: &Value, side: &str, top_k: usize) -> Result<Value, String> {
        let def = self.model_info(model_id)?;
        let si = crate::assets::side_index(side).ok_or_else(|| format!("Bilinmeyen taraf: {side}"))?;
        let (ba, ra, bn) = self.parse_inputs(blue, red, bans)?;
        let res = self.engine(model_id)?.suggest_bans(&ba, &ra, &bn, si, top_k)?;
        let clean: Vec<Value> = res
            .into_iter()
            .map(|mut b| {
                let o = b.as_object_mut().unwrap();
                if !o.contains_key("champion_id") {
                    o.insert("champion_id".into(), Value::Null);
                }
                b
            })
            .collect();
        Ok(json!({"model": def, "side": if si == 0 { "blue" } else { "red" }, "bans": clean}))
    }

    // ------------------------------------------------------------ compare
    pub fn compare(&mut self, blue: &Value, red: &Value, bans: &Value) -> Result<Value, String> {
        let ids: Vec<String> = self.models().iter().map(|m| m["id"].as_str().unwrap().to_string()).collect();
        let mut rows = Vec::new();
        for id in ids {
            let def = self.model_info(&id)?;
            let r = self.evaluate(&id, blue, red, bans);
            match r {
                Ok(ev) => {
                    let b = &ev["blue"];
                    let r_ = &ev["red"];
                    rows.push(json!({
                        "id": id, "name": def["name"], "short": def["short"], "kind": def["kind"], "family": def["family"],
                        "primary_mode": def["primary_mode"],
                        "blue_primary": b.get("primary"), "red_primary": r_.get("primary"),
                        "blue_win_prob": b.get("win_prob"), "blue_overall": b.get("overall"),
                        "red_overall": r_.get("overall"), "blue_grade": b.get("grade"),
                        "subscores": b.get("subscores").cloned().unwrap_or_else(|| json!({})),
                        "error": null,
                    }));
                }
                Err(e) => {
                    rows.push(json!({"id": id, "name": def["name"], "short": def["short"], "kind": def["kind"], "error": e}));
                }
            }
        }
        Ok(json!({"rows": rows}))
    }

    // ------------------------------------------------------------ meta
    pub fn meta_payload(&self) -> Value {
        let mut champs: Vec<Value> = self
            .assets
            .champions
            .iter()
            .map(|ch| {
                let roles_ok: Vec<&str> = (0..5).filter(|&r| self.assets.role_affinity(ch.index, r)).map(|r| ROLES[r]).collect();
                json!({"index": ch.index, "id": ch.champion_id, "key": ch.key, "name": ch.name, "title": ch.title, "tags": ch.tags, "roles": roles_ok})
            })
            .collect();
        champs.sort_by(|a, b| a["name"].as_str().unwrap().cmp(b["name"].as_str().unwrap()));
        let mut labels = Map::new();
        for r in 0..5 {
            labels.insert(ROLES[r].to_string(), json!(ROLE_LONG_TR[r]));
        }
        json!({
            "roles": ROLES, "role_labels": labels, "champions": champs,
            "models": self.assets.models_defs, "n_champions": self.assets.n_champ,
            "n_matches": self.assets.n_matches,
        })
    }
}
