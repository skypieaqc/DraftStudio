//! Yeni nesil olasılık modelleri (models.py portu): FM, MLP, GBDT, kNN, Stack.
#![allow(dead_code)]

use std::sync::Arc;

use serde_json::Value;

use crate::assets::{f32s, i16s, sigmoid, Assets, GBDT_JSON, KNN_PICKS_BIN, KNN_Y_BIN};

pub type Picks10 = [i64; 10];

#[derive(Clone)]
pub struct MlpNet {
    pub d: usize,
    pub f: usize,
    pub h0: usize,
    pub h1: usize,
    pub c1: usize,
    pub emb: Vec<f32>,     // c1 x d
    pub role: Vec<f32>,    // 5 x d
    pub w0: Vec<f32>,      // h0 x (d+F)
    pub b0: Vec<f32>,
    pub ln0_w: Vec<f32>,
    pub ln0_b: Vec<f32>,
    pub w1: Vec<f32>,      // h1 x h0
    pub b1: Vec<f32>,
    pub ln1_w: Vec<f32>,
    pub ln1_b: Vec<f32>,
    pub w2: Vec<f32>,      // 1 x h1
    pub b2: Vec<f32>,
}

pub struct MlpModel {
    pub nets: Vec<MlpNet>,
    pub mu: Vec<f32>,
    pub sd: Vec<f32>,
}

impl MlpModel {
    pub fn load(assets: &Assets) -> MlpModel {
        let cfg = &assets.meta["mlp"];
        let d = cfg["d"].as_u64().unwrap() as usize;
        let f = cfg["F"].as_u64().unwrap() as usize;
        let hidden = cfg["hidden"].as_array().unwrap();
        let h0 = hidden[0].as_u64().unwrap() as usize;
        let h1 = hidden[1].as_u64().unwrap() as usize;
        let n_seeds = cfg["n_seeds"].as_u64().unwrap() as usize;
        let mu: Vec<f32> = cfg["mu"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
        let sd: Vec<f32> = cfg["sd"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
        let all = f32s(crate::assets::MLP_BIN);
        let c1 = assets.n_champ + 1;
        let mut nets = Vec::new();
        let mut o = 0usize;
        let mut take = |n: usize| -> Vec<f32> {
            let v = all[o..o + n].to_vec();
            o += n;
            v
        };
        for _ in 0..n_seeds {
            let emb = take(c1 * d);
            let role = take(5 * d);
            let w0 = take(h0 * (d + f));
            let b0 = take(h0);
            let ln0_w = take(h0);
            let ln0_b = take(h0);
            let w1 = take(h1 * h0);
            let b1 = take(h1);
            let ln1_w = take(h1);
            let ln1_b = take(h1);
            let w2 = take(h1);
            let b2 = take(1);
            nets.push(MlpNet { d, f, h0, h1, c1, emb, role, w0, b0, ln0_w, ln0_b, w1, b1, ln1_w, ln1_b, w2, b2 });
        }
        MlpModel { nets, mu, sd }
    }

    fn forward(&self, net: &MlpNet, s: &Picks10, x: &[f32; 38]) -> f32 {
        let d = net.d;
        let mut diff = vec![0.0f32; d];
        for j in 0..10 {
            let c = s[j] as usize;
            let role_j = j % 5;
            let sign = if j < 5 { 1.0f32 } else { -1.0f32 };
            let e = &net.emb[c * d..c * d + d];
            let r = &net.role[role_j * d..role_j * d + d];
            for i in 0..d {
                diff[i] += sign * (e[i] + r[i]);
            }
        }
        let mut inp = vec![0.0f32; d + net.f];
        inp[..d].copy_from_slice(&diff);
        for i in 0..net.f {
            inp[d + i] = (x[i] - self.mu[i]) / self.sd[i];
        }
        // katman 0: Linear -> LayerNorm -> ReLU
        let mut h = vec![0.0f32; net.h0];
        for i in 0..net.h0 {
            let w = &net.w0[i * (d + net.f)..(i + 1) * (d + net.f)];
            let mut acc = net.b0[i];
            for j in 0..(d + net.f) {
                acc += w[j] * inp[j];
            }
            h[i] = acc;
        }
        layer_norm_relu(&mut h, &net.ln0_w, &net.ln0_b);
        let mut h2 = vec![0.0f32; net.h1];
        for i in 0..net.h1 {
            let w = &net.w1[i * net.h0..(i + 1) * net.h0];
            let mut acc = net.b1[i];
            for j in 0..net.h0 {
                acc += w[j] * h[j];
            }
            h2[i] = acc;
        }
        layer_norm_relu(&mut h2, &net.ln1_w, &net.ln1_b);
        let mut out = net.b2[0];
        for j in 0..net.h1 {
            out += net.w2[j] * h2[j];
        }
        out
    }

    pub fn predict_logit(&self, assets: &Assets, picks: &[Picks10]) -> Vec<f64> {
        picks
            .iter()
            .map(|s| {
                let x = assets.numeric_features(split(s).0, split(s).1);
                let mut z = 0.0f64;
                for net in &self.nets {
                    z += self.forward(net, s, &x) as f64;
                }
                z / self.nets.len() as f64
            })
            .collect()
    }
}

fn layer_norm_relu(h: &mut [f32], w: &[f32], b: &[f32]) {
    let n = h.len() as f32;
    let mean = h.iter().sum::<f32>() / n;
    let var = h.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / n;
    let inv = 1.0 / (var + 1e-5).sqrt();
    for i in 0..h.len() {
        let v = (h[i] - mean) * inv * w[i] + b[i];
        h[i] = v.max(0.0);
    }
}

pub fn split(s: &Picks10) -> (&[i64; 5], &[i64; 5]) {
    // güvenli dilim: 10 elemanlı dizinin ilk/son 5'i
    let b: &[i64; 5] = s[0..5].try_into().unwrap();
    let r: &[i64; 5] = s[5..10].try_into().unwrap();
    (b, r)
}

pub fn concat(blue: &[i64; 5], red: &[i64; 5]) -> Picks10 {
    [blue[0], blue[1], blue[2], blue[3], blue[4], red[0], red[1], red[2], red[3], red[4]]
}

#[derive(Clone)]
pub struct FmNet {
    pub k: usize,
    pub f: usize,
    pub c1: usize,
    pub role_scale: f32,
    pub wg: Vec<f32>, // c1
    pub vg: Vec<f32>, // c1 x k
    pub wr: Vec<f32>, // 5*c1
    pub vr: Vec<f32>, // (5*c1) x k
    pub wx: Vec<f32>, // f
    pub wx_b: f32,
    pub dw: Vec<f32>, // k x f
    pub dw_b: Vec<f32>, // k
    pub b: f32,
}

pub struct FmModel {
    pub nets: Vec<FmNet>,
    pub mu: Vec<f32>,
    pub sd: Vec<f32>,
}

impl FmModel {
    pub fn load(assets: &Assets) -> FmModel {
        let cfg = &assets.meta["fm"];
        let k = cfg["k"].as_u64().unwrap() as usize;
        let f = cfg["F"].as_u64().unwrap() as usize;
        let role_scale = cfg["role_scale"].as_f64().unwrap() as f32;
        let n_seeds = cfg["n_seeds"].as_u64().unwrap() as usize;
        let mu: Vec<f32> = cfg["mu"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
        let sd: Vec<f32> = cfg["sd"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
        let all = f32s(crate::assets::FM_BIN);
        let c1 = assets.n_champ + 1;
        let mut nets = Vec::new();
        let mut o = 0usize;
        let mut take = |n: usize| -> Vec<f32> {
            let v = all[o..o + n].to_vec();
            o += n;
            v
        };
        for _ in 0..n_seeds {
            let wg = take(c1);
            let vg = take(c1 * k);
            let wr = take(5 * c1);
            let vr = take(5 * c1 * k);
            let wx = take(f);
            let wx_b = take(1)[0];
            let dw = take(k * f);
            let dw_b = take(k);
            let b = take(1)[0];
            nets.push(FmNet { k, f, c1, role_scale, wg, vg, wr, vr, wx, wx_b, dw, dw_b, b });
        }
        FmModel { nets, mu, sd }
    }

    fn forward(&self, net: &FmNet, s: &Picks10, x: &[f32; 38]) -> f32 {
        let k = net.k;
        let f = net.f;
        let c1 = net.c1;
        let mut xs = [0.0f32; 38];
        for i in 0..f {
            xs[i] = (x[i] - self.mu[i]) / self.sd[i];
        }
        let mut lin = 0.0f32;
        let mut e_sum = vec![0.0f32; k];
        let mut e_sq = 0.0f32;
        for j in 0..10 {
            let role_j = j % 5;
            let sign = if j < 5 { 1.0f32 } else { -1.0f32 };
            let c = s[j] as usize;
            let rc = c + role_j * c1;
            let wg = net.wg[c];
            let wr = net.wr[rc];
            lin += sign * (wg + net.role_scale * wr);
            for t in 0..k {
                let e = (net.vg[c * k + t] + net.role_scale * net.vr[rc * k + t]) * sign;
                e_sum[t] += e;
                e_sq += e * e;
            }
        }
        let mut vd = vec![0.0f32; k];
        let mut vd_sq = 0.0f32;
        for t in 0..k {
            let mut acc = net.dw_b[t];
            for i in 0..f {
                acc += net.dw[t * f + i] * xs[i];
            }
            vd[t] = acc;
            vd_sq += acc * acc;
        }
        let mut tot_sq = 0.0f32;
        for t in 0..k {
            let tot = e_sum[t] + vd[t];
            tot_sq += tot * tot;
        }
        let inter = 0.5 * (tot_sq - (e_sq + vd_sq));
        let mut wx = net.wx_b;
        for i in 0..f {
            wx += net.wx[i] * xs[i];
        }
        net.b + lin + wx + inter
    }

    pub fn predict_logit(&self, assets: &Assets, picks: &[Picks10]) -> Vec<f64> {
        picks
            .iter()
            .map(|s| {
                let (b, r) = split(s);
                let x = assets.numeric_features(b, r);
                let mut z = 0.0f64;
                for net in &self.nets {
                    z += self.forward(net, s, &x) as f64;
                }
                z / self.nets.len() as f64
            })
            .collect()
    }
}

// ===================================================================== GBDT
pub struct GbdtTree {
    pub nodes: Vec<[f32; 6]>, // feature, threshold, left, right, is_leaf, value
}

pub struct GbdtModel {
    pub baseline: f64,
    pub trees: Vec<GbdtTree>,
}

impl GbdtModel {
    pub fn load() -> GbdtModel {
        let v: Value = serde_json::from_str(GBDT_JSON).expect("gbdt.json");
        let baseline = v["baseline"].as_f64().unwrap();
        let mut trees = Vec::new();
        for tr in v["trees"].as_array().unwrap() {
            let mut nodes = Vec::new();
            for n in tr.as_array().unwrap() {
                let a = n.as_array().unwrap();
                nodes.push([
                    a[0].as_f64().unwrap() as f32,
                    a[1].as_f64().unwrap() as f32,
                    a[2].as_f64().unwrap() as f32,
                    a[3].as_f64().unwrap() as f32,
                    a[4].as_f64().unwrap() as f32,
                    a[5].as_f64().unwrap() as f32,
                ]);
            }
            trees.push(GbdtTree { nodes });
        }
        GbdtModel { baseline, trees }
    }

    pub fn predict_logit(&self, assets: &Assets, picks: &[Picks10]) -> Vec<f64> {
        picks
            .iter()
            .map(|s| {
                let (b, r) = split(s);
                let x = assets.numeric_features(b, r);
                let mut raw = self.baseline;
                for tree in &self.trees {
                    let mut idx = 0usize;
                    loop {
                        let nd = &tree.nodes[idx];
                        if nd[4] != 0.0 {
                            raw += nd[5] as f64;
                            break;
                        }
                        let fi = nd[0] as usize;
                        if (x[fi] as f64) <= nd[1] as f64 {
                            idx = nd[2] as usize;
                        } else {
                            idx = nd[3] as usize;
                        }
                    }
                }
                raw
            })
            .collect()
    }
}

// ===================================================================== kNN
pub struct KnnModel {
    pub picks: Vec<i16>, // n x 10
    pub y: Vec<f32>,
    pub n: usize,
    pub k: usize,
    pub tau: f64,
    pub alpha: f64,
    pub prior: f64,
}

impl KnnModel {
    pub fn load(assets: &Assets) -> KnnModel {
        let cfg = &assets.meta["knn"];
        let picks = i16s(KNN_PICKS_BIN);
        let y = f32s(KNN_Y_BIN);
        let n = y.len();
        KnnModel {
            picks,
            y,
            n,
            k: cfg["k"].as_u64().unwrap() as usize,
            tau: cfg["tau"].as_f64().unwrap(),
            alpha: cfg["alpha"].as_f64().unwrap(),
            prior: cfg["prior"].as_f64().unwrap(),
        }
    }

    pub fn predict_scores(&self, picks: &[Picks10]) -> (Vec<f64>, Vec<f64>) {
        let n = self.n;
        let k = self.k.min(n);
        let mut probs = Vec::with_capacity(picks.len());
        let mut sims_out = Vec::with_capacity(picks.len());
        let inv_sqrt10 = 1.0f64 / 10.0f64.sqrt();
        let mut sims = vec![0.0f32; n];
        let mut idx: Vec<usize> = (0..n).collect();
        for q in picks {
            let filled: Vec<usize> = (0..10).filter(|&s| q[s] > 0).collect();
            let m = filled.len();
            if m == 0 {
                // boş sorgu: tüm benzerlikler 0
                for s in sims.iter_mut() {
                    *s = 0.0;
                }
            } else {
                let wq = 1.0f64 / (m as f64).sqrt();
                let scale = (wq * inv_sqrt10) as f32;
                for i in 0..n {
                    let row = &self.picks[i * 10..i * 10 + 10];
                    let mut matches = 0u32;
                    for &s in &filled {
                        if row[s] as i64 == q[s] {
                            matches += 1;
                        }
                    }
                    sims[i] = matches as f32 * scale;
                }
            }
            idx.clear();
            idx.extend(0..n);
            // en yüksek k benzerlik
            if k < n {
                idx.select_nth_unstable_by(k - 1, |&a, &b| {
                    sims[b].partial_cmp(&sims[a]).unwrap_or(std::cmp::Ordering::Equal)
                });
                idx.truncate(k);
            }
            let mut max_s = f32::NEG_INFINITY;
            for &i in &idx {
                if sims[i] > max_s {
                    max_s = sims[i];
                }
            }
            let mut wsum = 0.0f64;
            let mut wysum = 0.0f64;
            let mut ssum = 0.0f64;
            for &i in &idx {
                let w = (((sims[i] - max_s) as f64) / self.tau).exp();
                wsum += w;
                wysum += w * self.y[i] as f64;
                ssum += sims[i] as f64;
            }
            let p = (wysum + self.alpha * self.prior) / (wsum + self.alpha);
            probs.push(p);
            sims_out.push(ssum / idx.len().max(1) as f64);
        }
        (probs, sims_out)
    }

    pub fn predict_logit(&self, picks: &[Picks10]) -> Vec<f64> {
        let (probs, _) = self.predict_scores(picks);
        probs
            .into_iter()
            .map(|p| {
                let p = p.clamp(1e-7, 1.0 - 1e-7);
                (p / (1.0 - p)).ln()
            })
            .collect()
    }
}

// ===================================================================== Birleşik
#[derive(Clone)]
pub enum ProbModel {
    Fm(Arc<FmModel>),
    Mlp(Arc<MlpModel>),
    Gbdt(Arc<GbdtModel>),
    Knn(Arc<KnnModel>),
    Stack {
        fm: Option<Arc<FmModel>>,
        mlp: Option<Arc<MlpModel>>,
        gbdt: Option<Arc<GbdtModel>>,
        knn: Option<Arc<KnnModel>>,
        weights: Vec<(String, f64)>,
        intercept: f64,
    },
}

impl ProbModel {
    pub fn kind(&self) -> &'static str {
        match self {
            ProbModel::Fm(_) => "fm",
            ProbModel::Mlp(_) => "mlp",
            ProbModel::Gbdt(_) => "gbdt",
            ProbModel::Knn(_) => "knn",
            ProbModel::Stack { .. } => "stack",
        }
    }

    pub fn predict_logit(&self, assets: &Assets, picks: &[Picks10]) -> Vec<f64> {
        match self {
            ProbModel::Fm(m) => m.predict_logit(assets, picks),
            ProbModel::Mlp(m) => m.predict_logit(assets, picks),
            ProbModel::Gbdt(m) => m.predict_logit(assets, picks),
            ProbModel::Knn(m) => m.predict_logit(picks),
            ProbModel::Stack { fm, mlp, gbdt, knn, weights, intercept } => {
                let n = picks.len();
                let mut z = vec![*intercept; n];
                for (key, w) in weights {
                    if w.abs() < 1e-12 {
                        continue;
                    }
                    let logits: Vec<f64> = match key.as_str() {
                        "fm" => fm.as_ref().unwrap().predict_logit(assets, picks),
                        "mlp" => mlp.as_ref().unwrap().predict_logit(assets, picks),
                        "gbdt" => gbdt.as_ref().unwrap().predict_logit(assets, picks),
                        "knn" => knn.as_ref().unwrap().predict_logit(picks),
                        _ => vec![0.0; n],
                    };
                    for i in 0..n {
                        z[i] += w * logits[i];
                    }
                }
                z
            }
        }
    }

    pub fn predict_proba(&self, assets: &Assets, picks: &[Picks10]) -> Vec<f64> {
        self.predict_logit(assets, picks).into_iter().map(sigmoid).collect()
    }
}

pub struct ModelStore;

impl ModelStore {
    pub fn load(model_id: &str, assets: &Assets) -> Result<ProbModel, String> {
        match model_id {
            "fm" => Ok(ProbModel::Fm(Arc::new(FmModel::load(assets)))),
            "mlp" => Ok(ProbModel::Mlp(Arc::new(MlpModel::load(assets)))),
            "gbdt" => Ok(ProbModel::Gbdt(Arc::new(GbdtModel::load()))),
            "knn" => Ok(ProbModel::Knn(Arc::new(KnnModel::load(assets)))),
            "stack" => {
                let cfg = &assets.meta["stack"];
                let base: Vec<String> = cfg["base_models"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_str().unwrap().to_string())
                    .collect();
                let weights: Vec<(String, f64)> = cfg["weights"]
                    .as_object()
                    .unwrap()
                    .iter()
                    .map(|(k, v)| (k.clone(), v.as_f64().unwrap()))
                    .collect();
                let mut fm = None;
                let mut mlp = None;
                let mut gbdt = None;
                let mut knn = None;
                for b in &base {
                    match b.as_str() {
                        "fm" => fm = Some(Arc::new(FmModel::load(assets))),
                        "mlp" => mlp = Some(Arc::new(MlpModel::load(assets))),
                        "gbdt" => gbdt = Some(Arc::new(GbdtModel::load())),
                        "knn" => knn = Some(Arc::new(KnnModel::load(assets))),
                        _ => {}
                    }
                }
                Ok(ProbModel::Stack {
                    fm,
                    mlp,
                    gbdt,
                    knn,
                    weights,
                    intercept: cfg["intercept"].as_f64().unwrap(),
                })
            }
            _ => Err(format!("Bilinmeyen model: {model_id}")),
        }
    }
}
