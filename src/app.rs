//! Masaüstü arayüzü (egui/eframe): Pro Arena Draft simülasyonu, Riot istemcisi
//! canlı maç önerileri, otomatik kuyruk kabulü ve motor seçimi.
#![allow(dead_code)]

use std::collections::HashSet;
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;
use std::time::{Duration, Instant};

use eframe::egui::{self, Align, Color32, FontFamily, FontId, Layout, RichText, Stroke};
use serde_json::Value;

use crate::assets::{Assets, ROLE_LONG_TR, ROLE_TR, ROLES};
use crate::icons::{paint_portrait, IconStore};
use crate::lcu::{self, LcuShared, LiveSession};
use crate::registry::Registry;

pub const C_BG: Color32 = Color32::from_rgb(11, 16, 32);
pub const C_BG2: Color32 = Color32::from_rgb(17, 24, 50);
pub const C_PANEL: Color32 = Color32::from_rgb(21, 29, 59);
pub const C_PANEL2: Color32 = Color32::from_rgb(27, 37, 73);
pub const C_LINE: Color32 = Color32::from_rgb(42, 53, 99);
pub const C_TEXT: Color32 = Color32::from_rgb(232, 236, 255);
pub const C_MUTED: Color32 = Color32::from_rgb(147, 160, 201);
pub const C_BLUE: Color32 = Color32::from_rgb(74, 168, 255);
pub const C_RED: Color32 = Color32::from_rgb(255, 107, 122);
pub const C_GOLD: Color32 = Color32::from_rgb(255, 203, 107);
pub const C_GREEN: Color32 = Color32::from_rgb(95, 227, 161);
pub const C_VIOLET: Color32 = Color32::from_rgb(179, 136, 255);

const LCU_ROLE_KEYS: [&str; 5] = ["top", "jungle", "middle", "bottom", "utility"];

// ------------------------------------------------------------------ işler
enum Job {
    Evaluate { model: String, blue: Value, red: Value, bans: Value },
    Complete { model: String, blue: Value, red: Value, bans: Value, side: String },
    SuggestPicks { model: String, blue: Value, red: Value, bans: Value, side: String },
    SuggestBans { model: String, blue: Value, red: Value, bans: Value, side: String },
    Compare { blue: Value, red: Value, bans: Value },
    LiveRec { model: String, seq: u64, blue: Value, red: Value, bans: Value },
}

enum JobResult {
    Evaluate(Result<Value, String>),
    Complete(Result<Value, String>),
    SuggestPicks(Result<Value, String>),
    SuggestBans(Result<Value, String>),
    Compare(Result<Value, String>),
    LiveRec { seq: u64, model: String, result: Result<Value, String>, ms: u128 },
}

enum ArenaResult {
    Evaluate(Value),
    Complete(Value),
    Picks(Value),
    Bans(Value),
    Compare(Value),
}

#[derive(PartialEq, Clone, Copy)]
enum Tab {
    Arena,
    Live,
    Models,
}

/// Açık şampiyon seçici penceresinin hedefi: bir takım pick yuvası ya da ban yuvası.
#[derive(PartialEq, Clone, Copy)]
enum PickerTarget {
    Pick { side: usize, role: usize },
    Ban { slot: usize },
}

struct PickerState {
    target: PickerTarget,
    search: String,
    role_filter: Option<usize>,
    focus_search: bool,
}

pub struct DraftApp {
    assets: Arc<Assets>,
    models: Vec<Value>,
    model_id: String,
    tab: Tab,

    job_tx: Sender<Job>,
    res_rx: Receiver<JobResult>,
    busy: Option<&'static str>,

    // arena
    picks: [[Option<usize>; 5]; 2],
    bans: [Option<usize>; 5],
    side: usize,
    arena_result: Option<ArenaResult>,
    picker: Option<PickerState>,
    icons: IconStore,

    // canlı
    lcu: Arc<LcuShared>,
    live_connected: bool,
    live_seq_seen: u64,
    live_pending: bool,
    live_pending_seq: u64,
    live_rec: Option<Value>,
    live_rec_model: String,
    live_rec_ms: u128,
    live_error: Option<String>,
    live_rec_seq: u64,

    // genel
    toast: Option<(String, Instant)>,
    font_ok: bool,
    show_env_note: bool,
    demo: Option<String>,
    demo_picker: Option<String>,
}

impl DraftApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> DraftApp {
        let assets = Arc::new(Assets::load());
        let models: Vec<Value> = assets.models_defs.as_array().cloned().unwrap_or_default();
        setup_style(&cc.egui_ctx);

        let (job_tx, job_rx) = channel::<Job>();
        let (res_tx, res_rx) = channel::<JobResult>();
        let repaint_ctx = cc.egui_ctx.clone();
        // Kalıcı çalışan motor işçisi: ağır hesaplamalar arayüzü dondurmaz.
        std::thread::spawn(move || {
            let mut reg: Option<Registry> = None;
            while let Ok(job) = job_rx.recv() {
                if reg.is_none() {
                    reg = Some(Registry::new());
                }
                let r = reg.as_mut().unwrap();
                let t0 = Instant::now();
                let out = match job {
                    Job::Evaluate { model, blue, red, bans } => JobResult::Evaluate(r.evaluate(&model, &blue, &red, &bans)),
                    Job::Complete { model, blue, red, bans, side } => JobResult::Complete(r.complete(&model, &blue, &red, &bans, &side)),
                    Job::SuggestPicks { model, blue, red, bans, side } => JobResult::SuggestPicks(r.suggest_picks(&model, &blue, &red, &bans, &side, None, 5)),
                    Job::SuggestBans { model, blue, red, bans, side } => JobResult::SuggestBans(r.suggest_bans(&model, &blue, &red, &bans, &side, 5)),
                    Job::Compare { blue, red, bans } => JobResult::Compare(r.compare(&blue, &red, &bans)),
                    Job::LiveRec { model, seq, blue, red, bans } => {
                        let res = r.suggest_picks(&model, &blue, &red, &bans, "blue", None, 5);
                        let ms = t0.elapsed().as_millis();
                        res_tx.send(JobResult::LiveRec { seq, model, result: res, ms }).ok();
                        repaint_ctx.request_repaint();
                        continue;
                    }
                };
                res_tx.send(out).ok();
                repaint_ctx.request_repaint();
            }
        });

        let lcu = LcuShared::new();
        let lcu_clone = lcu.clone();
        let repaint2 = cc.egui_ctx.clone();
        lcu::spawn_lcu_thread(lcu_clone, move || repaint2.request_repaint());

        let start_tab = match std::env::var("DRAFTSTUDIO_TAB").unwrap_or_default().as_str() {
            "live" => Tab::Live,
            "models" => Tab::Models,
            _ => Tab::Arena,
        };
        let start_model = std::env::var("DRAFTSTUDIO_MODEL").unwrap_or_else(|_| "mlp".to_string());
        let model_id = if models.iter().any(|m| m["id"].as_str() == Some(start_model.as_str())) { start_model } else { "mlp".to_string() };
        let icons = IconStore::new(&cc.egui_ctx);
        DraftApp {
            assets,
            models,
            model_id,
            tab: start_tab,
            job_tx,
            res_rx,
            busy: None,
            picks: [[None; 5], [None; 5]],
            bans: [None; 5],
            side: 0,
            arena_result: None,
            picker: None,
            icons,
            lcu,
            live_connected: false,
            live_seq_seen: 0,
            live_pending: false,
            live_pending_seq: 0,
            live_rec: None,
            live_rec_model: String::new(),
            live_rec_ms: 0,
            live_error: None,
            live_rec_seq: 0,
            toast: None,
            font_ok: false,
            show_env_note: false,
            demo: std::env::var("DRAFTSTUDIO_DEMO").ok(),
            demo_picker: std::env::var("DRAFTSTUDIO_PICKER").ok(),
        }
    }

    /// Geliştirme/test: DRAFTSTUDIO_DEMO=eval|complete|picks|bans|compare ortam
    /// değişkeniyle örnek draftı otomatik doldurup isteği başlatır.
    fn run_demo(&mut self, mode: &str) {
        let full = mode == "eval" || mode == "compare";
        let place = |app: &mut DraftApp, side: usize, role: usize, name: &str| {
            if let Ok(ci) = app.assets.champ_index_name(name) {
                app.picks[side][role] = Some(ci);
            }
        };
        if full {
            for (r, n) in ["Garen", "Lee Sin", "Ahri", "Jinx", "Thresh"].iter().enumerate() {
                place(self, 0, r, n);
            }
            for (r, n) in ["Camille", "Vi", "Zed", "Kai'Sa", "Nautilus"].iter().enumerate() {
                place(self, 1, r, n);
            }
        } else {
            place(self, 0, 0, "Garen");
            place(self, 1, 2, "Zed");
            place(self, 1, 3, "Jhin");
        }
        if let Ok(ci) = self.assets.champ_index_name("Yuumi") {
            self.bans[0] = Some(ci);
        }
        if let Ok(ci) = self.assets.champ_index_name("Ambessa") {
            self.bans[1] = Some(ci);
        }
        let (blue, red, bans) = (self.blue_json(), self.red_json(), self.bans_json());
        let model = self.model_id.clone();
        match mode {
            "eval" => self.send_job(Job::Evaluate { model, blue, red, bans }, "Değerlendiriliyor…"),
            "complete" => self.send_job(Job::Complete { model, blue, red, bans, side: "blue".into() }, "Takım tamamlanıyor…"),
            "picks" => self.send_job(Job::SuggestPicks { model, blue, red, bans, side: "blue".into() }, "Pick önerileri hesaplanıyor…"),
            "bans" => self.send_job(Job::SuggestBans { model, blue, red, bans, side: "blue".into() }, "Ban önerileri hesaplanıyor…"),
            "compare" => self.send_job(Job::Compare { blue, red, bans }, "Tüm modeller karşılaştırılıyor…"),
            _ => {}
        }
    }

    // ------------------------------------------------------------ yardımcılar
    fn toast(&mut self, msg: impl Into<String>) {
        self.toast = Some((msg.into(), Instant::now()));
    }

    fn model_def(&self, id: &str) -> Option<&Value> {
        self.models.iter().find(|m| m["id"].as_str() == Some(id))
    }

    fn blue_json(&self) -> Value {
        self.team_json(0)
    }

    fn red_json(&self) -> Value {
        self.team_json(1)
    }

    fn team_json(&self, side: usize) -> Value {
        let mut map = serde_json::Map::new();
        for r in 0..5 {
            if let Some(ci) = self.picks[side][r] {
                map.insert(ROLES[r].to_string(), Value::String(self.assets.champ_name(ci)));
            }
        }
        Value::Object(map)
    }

    fn bans_json(&self) -> Value {
        let arr: Vec<Value> = self.bans.iter().flatten().map(|&ci| Value::String(self.assets.champ_name(ci))).collect();
        Value::Array(arr)
    }

    fn send_job(&mut self, job: Job, label: &'static str) {
        self.busy = Some(label);
        let _ = self.job_tx.send(job);
    }

    fn poll_results(&mut self) {
        while let Ok(res) = self.res_rx.try_recv() {
            match res {
                JobResult::Evaluate(r) => {
                    self.busy = None;
                    match r {
                        Ok(v) => self.arena_result = Some(ArenaResult::Evaluate(v)),
                        Err(e) => self.toast(format!("Hata: {e}")),
                    }
                }
                JobResult::Complete(r) => {
                    self.busy = None;
                    match r {
                        Ok(v) => {
                            // tamamlanan pick'leri panoya işle
                            let side = if v["side"].as_str() == Some("red") { 1 } else { 0 };
                            for rn in ROLES {
                                if let Some(name) = v["picks"][rn].as_str() {
                                    if let Ok(ci) = self.assets.champ_index_name(name) {
                                        self.picks[side][ROLES.iter().position(|x| *x == rn).unwrap()] = Some(ci);
                                    }
                                }
                            }
                            self.arena_result = Some(ArenaResult::Complete(v));
                        }
                        Err(e) => self.toast(format!("Hata: {e}")),
                    }
                }
                JobResult::SuggestPicks(r) => {
                    self.busy = None;
                    match r {
                        Ok(v) => self.arena_result = Some(ArenaResult::Picks(v)),
                        Err(e) => self.toast(format!("Hata: {e}")),
                    }
                }
                JobResult::SuggestBans(r) => {
                    self.busy = None;
                    match r {
                        Ok(v) => self.arena_result = Some(ArenaResult::Bans(v)),
                        Err(e) => self.toast(format!("Hata: {e}")),
                    }
                }
                JobResult::Compare(r) => {
                    self.busy = None;
                    match r {
                        Ok(v) => self.arena_result = Some(ArenaResult::Compare(v)),
                        Err(e) => self.toast(format!("Hata: {e}")),
                    }
                }
                JobResult::LiveRec { seq, model, result, ms } => {
                    self.live_pending = false;
                    self.live_rec_ms = ms;
                    self.live_rec_seq = seq;
                    match result {
                        Ok(v) => {
                            self.live_rec = Some(v);
                            self.live_rec_model = model;
                            self.live_error = None;
                        }
                        Err(e) => self.live_error = Some(e),
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------ üst bar
    fn header(&mut self, ctx: &egui::Context) {
        let connected = self.lcu.state.lock().unwrap().connected;
        let phase = self.lcu.state.lock().unwrap().phase.clone();
        egui::TopBottomPanel::top("header")
            .frame(egui::Frame::none().fill(Color32::from_rgb(13, 19, 39)).inner_margin(egui::Margin::symmetric(18.0, 10.0)).stroke(Stroke::new(1.0_f32, C_LINE)))
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    // logo
                    let (rect, _) = ui.allocate_exact_size(egui::vec2(40.0, 40.0), egui::Sense::hover());
                    ui.painter().rect_filled(rect, 10.0, Color32::from_rgb(47, 126, 247));
                    ui.painter().text(rect.center(), egui::Align2::CENTER_CENTER, "D", FontId::proportional(20.0), Color32::from_rgb(11, 16, 32));
                    ui.add_space(8.0);
                    ui.vertical(|ui| {
                        ui.label(RichText::new("LoL Draft AI Masaüstü").size(18.0).strong().color(C_TEXT));
                        ui.label(RichText::new("Riot istemcisi canlı öneri · pro arena draft simülasyonu · otomatik kuyruk kabulü").size(11.5).color(C_MUTED));
                    });
                    ui.add_space(18.0);
                    // sekmeler
                    for (t, label) in [(Tab::Arena, "Pro Arena Draft"), (Tab::Live, "Canlı Maç"), (Tab::Models, &"Motorlar")] {
                        let active = self.tab == t;
                        let text = if t == Tab::Models { format!("Motorlar ({})", self.models.len()) } else { label.to_string() };
                        let btn = egui::Button::new(RichText::new(text).size(13.0).color(if active { C_TEXT } else { C_MUTED }))
                            .fill(if active { C_PANEL2 } else { Color32::TRANSPARENT })
                            .stroke(if active { Stroke::new(1.0_f32, C_LINE) } else { Stroke::NONE })
                            .rounding(9.0);
                        if ui.add(btn).clicked() {
                            self.tab = t;
                        }
                    }
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        // istemci durumu
                        let (col, txt) = if connected {
                            (C_GREEN, format!("● İstemci bağlı · {}", lcu::phase_label(&phase)))
                        } else {
                            (C_MUTED, "○ İstemci bekleniyor".to_string())
                        };
                        ui.label(RichText::new(txt).size(12.0).color(col));
                        ui.add_space(10.0);
                        // motor seçici (üstte)
                        let cur_label = self.model_def(&self.model_id).map(|m| format!("{} — {}", m["short"].as_str().unwrap_or(""), m["name"].as_str().unwrap_or(""))).unwrap_or_default();
                        egui::ComboBox::from_id_salt("header_model_combo")
                            .selected_text(RichText::new(format!("Motor: {cur_label}")).size(12.5).strong())
                            .width(260.0)
                            .show_ui(ui, |ui| {
                                self.model_combo_ui(ui);
                            });
                    });
                });
            });
    }

    fn model_combo_ui(&mut self, ui: &mut egui::Ui) {
        let groups = [("new", "Yeni Nesil AI Modelleri"), ("decision", "Karar Sistemleri (5 farklı karar modeli)"), ("old", "Önceki AI Modelleri")];
        let models = self.models.clone();
        for (fam, label) in groups {
            ui.label(RichText::new(label).size(11.0).color(C_MUTED).strong());
            for m in &models {
                let f = if m["family"].as_str() == Some("old") { "old" } else if m["kind"].as_str() == Some("decision") { "decision" } else { "new" };
                if f != fam {
                    continue;
                }
                let id = m["id"].as_str().unwrap_or("");
                let mut text = format!("{} — {}", m["short"].as_str().unwrap_or(""), m["name"].as_str().unwrap_or(""));
                if let Some(auc) = m["metrics"]["auc"].as_f64() {
                    text.push_str(&format!("  · AUC {:.4}", auc));
                }
                if m["recommended"].as_bool() == Some(true) {
                    text.push_str(" ★");
                }
                if ui.selectable_label(self.model_id == id, text).clicked() {
                    self.select_model(id);
                    ui.close_menu();
                }
            }
            ui.separator();
        }
    }

    fn select_model(&mut self, id: &str) {
        if self.model_id != id {
            self.model_id = id.to_string();
            self.live_rec_model.clear(); // canlı öneriler yeni motorla yenilensin
            if let Some(m) = self.model_def(id) {
                self.toast(format!("Etkin motor: {}", m["name"].as_str().unwrap_or(id)));
            }
            if self.tab == Tab::Arena && self.arena_result.is_some() {
                self.arena_result = None;
            }
        }
    }

    // ------------------------------------------------------------ şampiyon seçici (modal)
    fn open_picker(&mut self, target: PickerTarget) {
        let role_filter = match target {
            PickerTarget::Pick { role, .. } => Some(role),
            PickerTarget::Ban { .. } => None,
        };
        self.picker = Some(PickerState { target, search: String::new(), role_filter, focus_search: true });
    }

    /// LoL istemcisi tarzı şampiyon seçim penceresi: portre ızgarası + rol
    /// filtreleri + arama. Ayrı liste yerine görsel ızgara gösterir.
    fn picker_modal(&mut self, ctx: &egui::Context) {
        let Some(mut state) = self.picker.take() else { return };
        let target = state.target;
        let accent = match target {
            PickerTarget::Pick { side, .. } => if side == 0 { C_BLUE } else { C_RED },
            PickerTarget::Ban { .. } => C_GOLD,
        };
        let title = match target {
            PickerTarget::Pick { role, .. } => format!("Şampiyon Seç · {}", ROLE_LONG_TR[role]),
            PickerTarget::Ban { slot } => format!("Ban Seç · {} / 5", slot + 1),
        };
        let current = match target {
            PickerTarget::Pick { side, role } => self.picks[side][role],
            PickerTarget::Ban { slot } => self.bans[slot],
        };
        // Başka yuvalarda seçili/banlı şampiyonlar: ızgarada soluk gösterilir, seçilemez.
        let mut taken: HashSet<usize> = HashSet::new();
        for s in 0..2 {
            for r in 0..5 {
                if target == (PickerTarget::Pick { side: s, role: r }) {
                    continue;
                }
                if let Some(ci) = self.picks[s][r] {
                    taken.insert(ci);
                }
            }
        }
        for b in 0..5 {
            if target == (PickerTarget::Ban { slot: b }) {
                continue;
            }
            if let Some(ci) = self.bans[b] {
                taken.insert(ci);
            }
        }

        let mut open = true;
        let mut close = false;
        let mut chosen: Option<Option<usize>> = None;
        if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            close = true;
        }

        // Arka planı karartan katman: arkadaki arayüzle etkileşimi de keser.
        if !close {
            egui::Area::new(egui::Id::new("picker_backdrop"))
                .order(egui::Order::Foreground)
                .fixed_pos(egui::pos2(0.0, 0.0))
                .show(ctx, |ui| {
                    let rect = ctx.screen_rect();
                    ui.allocate_rect(rect, egui::Sense::click());
                    ui.painter().rect_filled(rect, 0.0, Color32::from_black_alpha(165));
                });
        }

        if !close {
            let assets = self.assets.clone();
            let icons = &mut self.icons;
            egui::Window::new(RichText::new(title).size(16.0).strong().color(C_TEXT))
                .id(egui::Id::new("champ_picker_modal"))
                .order(egui::Order::Foreground)
                .collapsible(false)
                .resizable(false)
                .title_bar(true)
                .default_width(860.0)
                .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, -14.0))
                .frame(egui::Frame::window(&ctx.style()).fill(C_PANEL).stroke(Stroke::new(1.0_f32, C_LINE)).inner_margin(egui::Margin::same(16.0)))
                .open(&mut open)
                .show(ctx, |ui| {
                    // ---- arama + rol filtreleri
                    ui.horizontal(|ui| {
                        let te = ui.add(
                            egui::TextEdit::singleline(&mut state.search)
                                .hint_text("Şampiyon ara…")
                                .desired_width(220.0)
                                .margin(egui::Margin::symmetric(8.0, 6.0)),
                        );
                        if state.focus_search {
                            te.request_focus();
                            state.focus_search = false;
                        }
                        ui.add_space(6.0);
                        for (r, label) in [(None, "Tümü"), (Some(0), ROLE_TR[0]), (Some(1), ROLE_TR[1]), (Some(2), ROLE_TR[2]), (Some(3), ROLE_TR[3]), (Some(4), ROLE_TR[4])] {
                            let on = state.role_filter == r;
                            let btn = egui::Button::new(RichText::new(label).size(12.0).strong().color(if on { Color32::from_rgb(11, 16, 32) } else { C_MUTED }))
                                .fill(if on { accent } else { C_BG2 })
                                .stroke(Stroke::new(1.0_f32, if on { accent } else { C_LINE }))
                                .rounding(12.0)
                                .min_size(egui::vec2(46.0, 26.0));
                            if ui.add(btn).clicked() {
                                state.role_filter = r;
                            }
                        }
                    });

                    // ---- şampiyon listesi (filtre + isim sırası)
                    let q = crate::assets::norm(&state.search);
                    let mut entries: Vec<usize> = assets
                        .champions
                        .iter()
                        .filter(|ch| {
                            let name_ok = q.is_empty() || crate::assets::norm(&ch.name).contains(&q) || crate::assets::norm(&ch.key).contains(&q);
                            let role_ok = match state.role_filter {
                                Some(r) => assets.role_affinity(ch.index, r),
                                None => true,
                            };
                            name_ok && role_ok
                        })
                        .map(|ch| ch.index)
                        .collect();
                    entries.sort_by(|&a, &b| assets.champ_ref(a).name.cmp(&assets.champ_ref(b).name));

                    ui.add_space(8.0);
                    // ızgara ölçüleri
                    const ICON: f32 = 58.0;
                    const CELL_W: f32 = 74.0;
                    const CELL_H: f32 = 82.0;
                    const GAP: f32 = 6.0;
                    let avail = ui.available_width();
                    let cols = (((avail + GAP) / (CELL_W + GAP)).floor() as usize).max(1);

                    // ilk açılışta görünür karelerin dokularını şimdiden iste
                    for &ci in entries.iter().take(cols * 6) {
                        let _ = icons.get(ci);
                    }

                    if entries.is_empty() {
                        ui.add_space(30.0);
                        ui.vertical_centered(|ui| {
                            ui.label(RichText::new("Eşleşen şampiyon yok").size(13.0).color(C_MUTED));
                        });
                        ui.add_space(30.0);
                    } else {
                        // filtre/arama değişince kaydırma başa dönsün diye kimlik onlara bağlı
                        egui::ScrollArea::vertical().id_salt(("champ_picker_scroll", state.role_filter, state.search.clone())).max_height(468.0).auto_shrink([false, false]).show(ui, |ui| {
                            ui.spacing_mut().item_spacing = egui::vec2(GAP, GAP);
                            for row in entries.chunks(cols) {
                                ui.horizontal(|ui| {
                                    for &ci in row {
                                        let ch = assets.champ_ref(ci);
                                        let name = ch.name.clone();
                                        let dimmed = taken.contains(&ci);
                                        let selected = current == Some(ci);
                                        let (rect, resp) = ui.allocate_exact_size(egui::vec2(CELL_W, CELL_H), egui::Sense::click());
                                        let hovered = resp.hovered() && !dimmed;
                                        let painter = ui.painter();
                                        if hovered {
                                            painter.rect_filled(rect.expand(1.0), 9.0, Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 28));
                                        }
                                        let icon_rect = egui::Rect::from_min_size(egui::pos2(rect.center().x - ICON / 2.0, rect.top()), egui::vec2(ICON, ICON));
                                        paint_portrait(painter, icons, ci, &name, icon_rect, dimmed, 8.0);
                                        let stroke = if selected {
                                            Stroke::new(2.5_f32, accent)
                                        } else if hovered {
                                            Stroke::new(2.0_f32, C_GOLD)
                                        } else {
                                            Stroke::new(1.0_f32, C_LINE)
                                        };
                                        painter.rect_stroke(icon_rect, 8.0, stroke);
                                        if selected {
                                            // seçili işareti
                                            let c = egui::pos2(icon_rect.right() - 3.0, icon_rect.top() + 3.0);
                                            painter.circle_filled(c, 9.0, accent);
                                            painter.text(c, egui::Align2::CENTER_CENTER, "✓", FontId::proportional(11.0), Color32::from_rgb(11, 16, 32));
                                        }
                                        if dimmed {
                                            // soluk/erişilemez: ince çizgi
                                            painter.line_segment([icon_rect.left_top() + egui::vec2(6.0, 6.0), icon_rect.right_bottom() - egui::vec2(6.0, 6.0)], Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(255, 107, 122, 90)));
                                        }
                                        // isim (tek satır, taşarsa …)
                                        let name_col = if selected { accent } else if hovered { C_TEXT } else if dimmed { Color32::from_rgb(105, 116, 150) } else { Color32::from_rgb(200, 208, 235) };
                                        let mut job = egui::text::LayoutJob::simple_singleline(name.clone(), FontId::proportional(10.5), name_col);
                                        job.wrap = egui::text::TextWrapping { max_width: CELL_W - 2.0, max_rows: 1, break_anywhere: true, overflow_character: Some('…') };
                                        let galley = painter.layout_job(job);
                                        let pos = egui::pos2(rect.center().x - galley.size().x / 2.0, icon_rect.bottom() + 3.0);
                                        painter.galley(pos, galley, name_col);

                                        if resp.clicked() && !dimmed {
                                            chosen = Some(Some(ci));
                                        }
                                        let tip_title = if ch.title.is_empty() { name.clone() } else { format!("{} — {}", name, ch.title) };
                                        let tip_tags = ch.tags.join(" · ");
                                        resp.on_hover_ui(|ui| {
                                            ui.label(RichText::new(&tip_title).strong().color(C_TEXT));
                                            if !tip_tags.is_empty() {
                                                ui.label(RichText::new(&tip_tags).size(11.0).color(C_MUTED));
                                            }
                                            if dimmed {
                                                ui.label(RichText::new("Bu draftta başka bir yuvada seçili").size(11.0).color(C_RED));
                                            } else if selected {
                                                ui.label(RichText::new("Şu an seçili").size(11.0).color(accent));
                                            }
                                        });
                                    }
                                });
                            }
                        });
                    }

                    // ---- alt şerit
                    ui.add_space(6.0);
                    ui.separator();
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(format!("{} şampiyon", entries.len())).size(11.0).color(C_MUTED));
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if ui.button(RichText::new("Vazgeç").size(12.0)).clicked() {
                                close = true;
                            }
                            if current.is_some() && ui.button(RichText::new("Seçimi kaldır").size(12.0)).clicked() {
                                chosen = Some(None);
                            }
                        });
                    });
                });
        }

        // Sonucu uygula
        if let Some(val) = chosen {
            match target {
                PickerTarget::Pick { side, role } => self.picks[side][role] = val,
                PickerTarget::Ban { slot } => self.bans[slot] = val,
            }
            self.picker = None;
        } else if close || !open {
            self.picker = None;
        } else {
            self.picker = Some(state);
        }
    }

    // ------------------------------------------------------------ ARENA
    fn arena_tab(&mut self, ui: &mut egui::Ui) {
        let def = self.model_def(&self.model_id).cloned().unwrap_or(Value::Null);
        card(ui, |ui| {
            ui.horizontal(|ui| {
                ui.vertical(|ui| {
                    ui.label(RichText::new("KULLANILACAK MODEL / KARAR SİSTEMİ").size(11.0).strong().color(C_MUTED));
                    let cur_label = format!("{} — {}", def["short"].as_str().unwrap_or(""), def["name"].as_str().unwrap_or(""));
                    egui::ComboBox::from_id_salt("arena_model_combo")
                        .selected_text(RichText::new(cur_label).size(14.0).strong())
                        .width(460.0)
                        .show_ui(ui, |ui| {
                            self.model_combo_ui(ui);
                        });
                });
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.label(RichText::new("Öneri/tamamlama hangi taraf için?").size(11.5).color(C_MUTED));
                    for (s, label, col) in [(1usize, "Kırmızı", C_RED), (0usize, "Mavi", C_BLUE)] {
                        let on = self.side == s;
                        let btn = egui::Button::new(RichText::new(label).color(if on { col } else { C_MUTED }).strong()).fill(if on { C_PANEL2 } else { Color32::TRANSPARENT }).stroke(Stroke::new(1.0_f32, C_LINE));
                        if ui.add(btn).clicked() {
                            self.side = s;
                        }
                    }
                });
            });
            ui.add_space(8.0);
            // motor bilgi şeridi
            egui::Frame::none().fill(C_BG2).rounding(10.0).stroke(Stroke::new(1.0_f32, C_LINE)).inner_margin(egui::Margin::symmetric(12.0, 9.0)).show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    let kind = def["kind"].as_str().unwrap_or("ai");
                    let fam = def["family"].as_str().unwrap_or("new");
                    let (btxt, bcol) = if kind == "decision" { ("KARAR SİSTEMİ", C_VIOLET) } else if fam == "old" { ("ESKİ AI", C_GOLD) } else { ("YENİ AI", C_BLUE) };
                    badge(ui, btxt, bcol);
                    ui.label(RichText::new(def["name"].as_str().unwrap_or("")).strong().color(C_TEXT));
                    ui.label(RichText::new(format!("— {}", def["design"].as_str().unwrap_or(""))).size(12.5).color(C_MUTED));
                    ui.label(RichText::new(metrics_summary(&def)).size(12.0).color(C_GREEN).strong());
                });
            });
            ui.add_space(12.0);

            // pano: mavi / kırmızı
            ui.columns(2, |cols| {
                for side in 0..2usize {
                    let ui = &mut cols[side];
                    let col = if side == 0 { C_BLUE } else { C_RED };
                    egui::Frame::none().fill(C_PANEL).rounding(12.0).stroke(Stroke::new(1.0_f32, C_LINE)).inner_margin(egui::Margin::symmetric(12.0, 12.0)).show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(if side == 0 { "MAVİ TAKIM" } else { "KIRMIZI TAKIM" }).size(15.0).strong().color(col));
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                if ui.button(RichText::new("Temizle").size(11.0)).clicked() {
                                    self.picks[side] = [None; 5];
                                    self.toast(if side == 0 { "Mavi takım temizlendi" } else { "Kırmızı takım temizlendi" });
                                }
                            });
                        });
                        ui.add_space(4.0);
                        for r in 0..5 {
                            let cur = self.picks[side][r];
                            let accent = if side == 0 { C_BLUE } else { C_RED };
                            ui.horizontal(|ui| {
                                ui.allocate_ui_with_layout(egui::vec2(58.0, 44.0), Layout::left_to_right(Align::Center), |ui| {
                                    ui.label(RichText::new(ROLE_TR[r]).size(11.5).strong().color(C_MUTED));
                                });
                                if champ_slot_row(ui, &mut self.icons, &self.assets, cur, accent, 44.0, "Şampiyon seç…") {
                                    self.open_picker(PickerTarget::Pick { side, role: r });
                                }
                            });
                            ui.add_space(3.0);
                        }
                        if side == 0 {
                            ui.add_space(8.0);
                            ui.label(RichText::new("Banlar (isteğe bağlı · en fazla 5)").size(11.0).color(C_MUTED));
                            ui.horizontal(|ui| {
                                for b in 0..5 {
                                    let cur = self.bans[b];
                                    if ban_slot_tile(ui, &mut self.icons, &self.assets, cur, 44.0) {
                                        self.open_picker(PickerTarget::Ban { slot: b });
                                    }
                                }
                            });
                        } else {
                            ui.add_space(6.0);
                            ui.label(RichText::new("Boş bırakılan roller tamamlanacak / önerilecek. Rakip seçimleri canlıda Canlı Maç sekmesinde izlenir.").size(11.0).color(C_MUTED));
                        }
                    });
                }
            });

            ui.add_space(12.0);
            let busy = self.busy.is_some();
            ui.horizontal_wrapped(|ui| {
                let b = egui::Button::new(RichText::new("Draft'ı Değerlendir").strong().color(Color32::WHITE)).fill(Color32::from_rgb(47, 126, 247)).stroke(Stroke::new(1.0_f32, C_BLUE)).rounding(9.0);
                if ui.add_enabled(!busy, b).clicked() {
                    let (blue, red, bans) = (self.blue_json(), self.red_json(), self.bans_json());
                    self.send_job(Job::Evaluate { model: self.model_id.clone(), blue, red, bans }, "Değerlendiriliyor…");
                }
                let b = egui::Button::new(RichText::new("Takımı Tamamla").strong().color(Color32::WHITE)).fill(Color32::from_rgb(124, 77, 255)).stroke(Stroke::new(1.0_f32, C_VIOLET)).rounding(9.0);
                if ui.add_enabled(!busy, b).clicked() {
                    let (blue, red, bans) = (self.blue_json(), self.red_json(), self.bans_json());
                    let side = if self.side == 0 { "blue" } else { "red" }.to_string();
                    self.send_job(Job::Complete { model: self.model_id.clone(), blue, red, bans, side }, "Takım tamamlanıyor…");
                }
                if ui.add_enabled(!busy, egui::Button::new("Pick Öner").rounding(9.0)).clicked() {
                    let (blue, red, bans) = (self.blue_json(), self.red_json(), self.bans_json());
                    let side = if self.side == 0 { "blue" } else { "red" }.to_string();
                    self.send_job(Job::SuggestPicks { model: self.model_id.clone(), blue, red, bans, side }, "Pick önerileri hesaplanıyor…");
                }
                if ui.add_enabled(!busy, egui::Button::new("Ban Öner").rounding(9.0)).clicked() {
                    let (blue, red, bans) = (self.blue_json(), self.red_json(), self.bans_json());
                    let side = if self.side == 0 { "blue" } else { "red" }.to_string();
                    self.send_job(Job::SuggestBans { model: self.model_id.clone(), blue, red, bans, side }, "Ban önerileri hesaplanıyor…");
                }
                if ui.add_enabled(!busy, egui::Button::new("Tüm Modelleri Karşılaştır").rounding(9.0)).clicked() {
                    let (blue, red, bans) = (self.blue_json(), self.red_json(), self.bans_json());
                    self.send_job(Job::Compare { blue, red, bans }, "Tüm modeller karşılaştırılıyor…");
                }
            });
        });

        ui.add_space(12.0);
        if let Some(label) = self.busy {
            card(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label(RichText::new(label).color(C_MUTED));
                });
            });
            return;
        }
        let res = match &self.arena_result {
            Some(r) => r,
            None => return,
        };
        // borrow: sonuçları klonlayarak çiz (uygula butonları için &mut self gerekebilir)
        match res {
            ArenaResult::Evaluate(v) => {
                let v = v.clone();
                self.render_evaluation(ui, &v);
            }
            ArenaResult::Complete(v) => {
                let v = v.clone();
                self.render_completion(ui, &v);
            }
            ArenaResult::Picks(v) => {
                let v = v.clone();
                self.render_suggestions(ui, &v);
            }
            ArenaResult::Bans(v) => {
                let v = v.clone();
                self.render_bans(ui, &v);
            }
            ArenaResult::Compare(v) => {
                let v = v.clone();
                self.render_compare(ui, &v);
            }
        }
    }

    fn render_evaluation(&mut self, ui: &mut egui::Ui, data: &Value) {
        let mode = data["primary_mode"].as_str().unwrap_or("win_prob");
        let mname = data["model"]["name"].as_str().unwrap_or("");
        card(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new(format!("DEĞERLENDİRME · {mname}")).size(12.0).strong().color(C_MUTED));
                if data["estimated"].as_bool() == Some(true) {
                    badge(ui, "kısmi draft — eksik roller varsayılanla dolduruldu", C_GOLD);
                } else {
                    badge(ui, "tam draft", C_GREEN);
                }
            });
            ui.add_space(8.0);
            ui.columns(2, |cols| {
                for (i, side) in ["blue", "red"].iter().enumerate() {
                    let blk = &data[*side];
                    side_card(&mut cols[i], side, blk, mode);
                }
            });
        });
        if let Some(notes) = data["notes"].as_array() {
            if !notes.is_empty() {
                ui.add_space(10.0);
                card(ui, |ui| {
                    ui.label(RichText::new("MODEL NOTLARI").size(12.0).strong().color(C_MUTED));
                    for n in notes {
                        if let Some(s) = n.as_str() {
                            egui::Frame::none().fill(C_BG2).rounding(8.0).inner_margin(10.0).show(ui, |ui| {
                                ui.add(egui::Label::new(RichText::new(s).monospace().size(11.5).color(Color32::from_rgb(200, 210, 245))).wrap_mode(egui::TextWrapMode::Wrap));
                            });
                            ui.add_space(4.0);
                        }
                    }
                });
            }
        }
        if let Some(c) = data["commentary"].as_str() {
            if !c.is_empty() {
                ui.add_space(10.0);
                card(ui, |ui| {
                    ui.label(RichText::new("TÜRKÇE YORUM").size(12.0).strong().color(C_MUTED));
                    commentary_block(ui, c, 520.0);
                });
            }
        }
    }

    fn render_completion(&mut self, ui: &mut egui::Ui, data: &Value) {
        let mode = data["primary_mode"].as_str().unwrap_or("win_prob");
        let mname = data["model"]["name"].as_str().unwrap_or("");
        let side = data["side"].as_str().unwrap_or("blue");
        let is_win = mode != "overall";
        card(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new(format!("TAKIM TAMAMLAMA · {mname} · {}", if side == "blue" { "MAVİ" } else { "KIRMIZI" })).size(12.0).strong().color(C_MUTED));
                let score_txt = if is_win {
                    let mut t = format!("%{:.1} kazanma olasılığı", 100.0 * data["win_prob"].as_f64().unwrap_or(0.0));
                    if let Some(ov) = data["overall"].as_f64() {
                        t.push_str(&format!(" · kalite {:.1} ({})", ov, data["grade"].as_str().unwrap_or("")));
                    }
                    t
                } else {
                    format!("{:.1} kalite · {}", data["overall"].as_f64().unwrap_or(0.0), data["grade"].as_str().unwrap_or(""))
                };
                badge(ui, &score_txt, C_GREEN);
            });
            ui.add_space(6.0);
            ui.horizontal_wrapped(|ui| {
                for r in 0..5 {
                    let nm = data["picks"][ROLES[r]].as_str().unwrap_or("—");
                    ui.label(RichText::new(format!("{} ", ROLE_TR[r])).size(11.0).strong().color(C_MUTED));
                    ui.label(RichText::new(nm).size(14.0).strong().color(C_TEXT));
                    ui.add_space(10.0);
                }
            });
            subscores_bars(ui, &data["subscores"]);
            if let Some(adv) = data["advice"].as_array() {
                if !adv.is_empty() {
                    ui.add_space(6.0);
                    ui.horizontal_wrapped(|ui| {
                        for a in adv {
                            badge(ui, &format!("{}: {} → {}", a["role"].as_str().unwrap_or(""), a["current"].as_str().unwrap_or(""), a["suggested"].as_str().unwrap_or("")), C_GOLD);
                        }
                    });
                }
            }
        });
        // alternatifler
        if let Some(alts) = data["alternatives"].as_object() {
            if alts.values().any(|v| v.as_array().map(|a| !a.is_empty()).unwrap_or(false)) {
                ui.add_space(10.0);
                card(ui, |ui| {
                    ui.label(RichText::new("ALTERNATİFLER").size(12.0).strong().color(C_MUTED));
                    ui.columns(5, |cols| {
                        for r in 0..5 {
                            let rows = alts.get(ROLES[r]).and_then(|v| v.as_array());
                            let ui = &mut cols[r];
                            ui.label(RichText::new(ROLE_TR[r]).size(11.5).strong().color(C_MUTED));
                            if let Some(rows) = rows {
                                for (idx, c) in rows.iter().take(3).enumerate() {
                                    let val = if let Some(wp) = c["win_prob"].as_f64() {
                                        format!("%{:.1}", 100.0 * wp)
                                    } else {
                                        format!("{:.1}", c["overall"].as_f64().or(c["score"].as_f64()).unwrap_or(0.0))
                                    };
                                    let delta = c["delta"].as_f64().map(|d| format!("Δ {:+.1}", d)).unwrap_or_default();
                                    egui::Frame::none().fill(C_BG2).rounding(8.0).inner_margin(7.0).show(ui, |ui| {
                                        ui.set_min_width(ui.available_width());
                                        ui.horizontal(|ui| {
                                            ui.label(RichText::new(format!("{}.", idx + 1)).color(C_MUTED).strong());
                                            ui.label(RichText::new(c["champion"].as_str().unwrap_or("")).strong().color(C_TEXT).size(13.0));
                                        });
                                        ui.horizontal(|ui| {
                                            ui.label(RichText::new(delta).size(11.0).color(C_MUTED));
                                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                                ui.label(RichText::new(val).strong().color(C_GREEN).size(12.5));
                                            });
                                        });
                                    });
                                    ui.add_space(4.0);
                                }
                            }
                        }
                    });
                });
            }
        }
        if let Some(c) = data["commentary"].as_str() {
            if !c.is_empty() {
                ui.add_space(10.0);
                card(ui, |ui| {
                    ui.label(RichText::new("TÜRKÇE YORUM").size(12.0).strong().color(C_MUTED));
                    commentary_block(ui, c, 560.0);
                });
            }
        }
    }

    fn render_suggestions(&mut self, ui: &mut egui::Ui, data: &Value) {
        let mname = data["model"]["name"].as_str().unwrap_or("");
        let side = data["side"].as_str().unwrap_or("blue");
        let sugs = &data["suggestions"];
        let mut apply: Option<(usize, usize, String)> = None;
        card(ui, |ui| {
            ui.label(RichText::new(format!("PICK ÖNERİLERİ · {mname} · {}", if side == "blue" { "MAVİ TARAF" } else { "KIRMIZI TARAF" })).size(12.0).strong().color(C_MUTED));
            ui.add_space(6.0);
            let roles_with: Vec<usize> = (0..5).filter(|&r| sugs.get(ROLES[r]).map(|v| !v.is_null()).unwrap_or(false)).collect();
            if roles_with.is_empty() {
                ui.label(RichText::new("Önerilecek boş rol yok — önce ilgili tarafta en az bir rolü boş bırakın.").color(C_MUTED));
                return;
            }
            // rol bloklarını 3 sütunlu ızgarada göster
            let ncols = roles_with.len().min(3);
            for chunk in roles_with.chunks(ncols) {
                ui.columns(ncols, |cols| {
                    for (i, &r) in chunk.iter().enumerate() {
                        let ui = &mut cols[i];
                        let d = &sugs[ROLES[r]];
                        ui.label(RichText::new(format!("{} · {}", ROLE_TR[r], ROLES[r])).size(12.0).strong().color(C_MUTED));
                        if let Some(cur) = d["current"].as_str() {
                            ui.label(RichText::new(format!("Dolu: {cur}")).color(C_MUTED));
                            continue;
                        }
                        let cs = d["candidates"].as_array().cloned().unwrap_or_default();
                        if cs.is_empty() {
                            ui.label(RichText::new("Aday bulunamadı.").color(C_MUTED));
                            continue;
                        }
                        for (idx, c) in cs.iter().enumerate() {
                            let is_win = c["win_prob"].is_number();
                            let val = if is_win { format!("%{:.1}", 100.0 * c["win_prob"].as_f64().unwrap_or(0.0)) } else { format!("{:.1}", c["score"].as_f64().unwrap_or(0.0)) };
                            let delta = c["delta"].as_f64().map(|d| format!("Δ {:+.1}", d)).unwrap_or_default();
                            egui::Frame::none().fill(C_BG2).rounding(9.0).stroke(Stroke::new(1.0_f32, C_LINE)).inner_margin(9.0).show(ui, |ui| {
                                ui.set_min_width(ui.available_width());
                                ui.horizontal(|ui| {
                                    ui.label(RichText::new(format!("{}", idx + 1)).strong().color(C_MUTED).size(13.0));
                                    ui.label(RichText::new(c["champion"].as_str().unwrap_or("")).strong().color(C_TEXT).size(13.5));
                                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                        ui.label(RichText::new(val).strong().color(C_GREEN).size(13.0));
                                    });
                                });
                                let mut badges: Vec<String> = Vec::new();
                                if let Some(tc) = c["topsis_closeness"].as_f64() {
                                    badges.push(format!("TOPSIS C={tc:.2}"));
                                }
                                if c["pareto"].as_bool() == Some(true) {
                                    badges.push("Pareto".to_string());
                                }
                                if let Some(se) = c["std_error"].as_f64() {
                                    badges.push(format!("±{:.2}", 100.0 * se));
                                }
                                if let Some(dt) = c["damage_type"].as_str() {
                                    badges.push(dt.to_string());
                                }
                                if let Some(r) = c["reason"].as_str() {
                                    if !r.is_empty() {
                                        ui.label(RichText::new(format!("{} {}", r, delta)).size(11.0).color(C_MUTED));
                                    }
                                }
                                ui.horizontal(|ui| {
                                    for b in badges {
                                        badge(ui, &b, C_VIOLET);
                                    }
                                    if ui.add(egui::Button::new(RichText::new("Uygula").size(11.0).color(C_BLUE)).fill(C_PANEL2).rounding(6.0)).clicked() {
                                        apply = Some((if side == "blue" { 0 } else { 1 }, r, c["champion"].as_str().unwrap_or("").to_string()));
                                    }
                                });
                            });
                            ui.add_space(5.0);
                        }
                    }
                });
                ui.add_space(8.0);
            }
        });
        if let Some((s, r, ch)) = apply {
            if let Ok(ci) = self.assets.champ_index_name(&ch) {
                self.picks[s][r] = Some(ci);
                self.toast(format!("{}: {ch} uygulandı", ROLE_TR[r]));
            }
        }
    }

    fn render_bans(&mut self, ui: &mut egui::Ui, data: &Value) {
        let mname = data["model"]["name"].as_str().unwrap_or("");
        let side = data["side"].as_str().unwrap_or("blue");
        let rows = data["bans"].as_array().cloned().unwrap_or_default();
        let mut apply: Option<String> = None;
        card(ui, |ui| {
            ui.label(RichText::new(format!("BAN ÖNERİLERİ · {mname} · {}", if side == "blue" { "MAVİ TARAF" } else { "KIRMIZI TARAF" })).size(12.0).strong().color(C_MUTED));
            ui.add_space(6.0);
            if rows.is_empty() {
                ui.label(RichText::new("Rakibin açık rolü olmadığı için ban önerisi üretilemedi (rakip takım tam veya tüm roller dolu).").color(C_MUTED));
                return;
            }
            egui::Grid::new("bans_grid").num_columns(7).spacing([14.0, 6.0]).striped(true).show(ui, |ui| {
                for h in ["#", "Şampiyon", "Rol", "Ban değeri", "Rakip kazancı", "Alternatif", "Gerekçe"] {
                    ui.label(RichText::new(h).size(11.0).strong().color(C_MUTED));
                }
                ui.end_row();
                for (i, b) in rows.iter().enumerate() {
                    ui.label(format!("{}", i + 1));
                    let champ = b["champion"].as_str().unwrap_or("").to_string();
                    if ui.add(egui::Button::new(RichText::new(&champ).strong().color(C_BLUE)).fill(Color32::TRANSPARENT).rounding(5.0)).on_hover_text("Panoya ban olarak ekle").clicked() {
                        apply = Some(champ.clone());
                    }
                    let role = b["role"].as_str().unwrap_or("");
                    let ri = ROLES.iter().position(|r| *r == role);
                    ui.label(ri.map(|r| ROLE_TR[r]).unwrap_or("—"));
                    ui.label(format!("{:.2}", b["ban_value"].as_f64().unwrap_or(0.0)));
                    ui.label(format!("{:.2}", b["opponent_gain"].as_f64().unwrap_or(0.0)));
                    ui.label(format!("{} ({:.2})", b["replacement"].as_str().unwrap_or("—"), b["replacement_score"].as_f64().unwrap_or(0.0)));
                    ui.label(RichText::new(b["reason"].as_str().unwrap_or("")).size(12.0).color(C_MUTED));
                    ui.end_row();
                }
            });
        });
        if let Some(ch) = apply {
            if let Ok(ci) = self.assets.champ_index_name(&ch) {
                if let Some(slot) = self.bans.iter_mut().find(|b| b.is_none()) {
                    *slot = Some(ci);
                    self.toast(format!("{ch} banlara eklendi"));
                } else {
                    self.toast("Ban listesi dolu (5) — önce birini kaldırın");
                }
            }
        }
    }

    fn render_compare(&mut self, ui: &mut egui::Ui, data: &Value) {
        let rows = data["rows"].as_array().cloned().unwrap_or_default();
        let active = self.model_id.clone();
        card(ui, |ui| {
            ui.label(RichText::new("TÜM MODELLERİN KARŞILAŞTIRMASI (aynı draft)").size(12.0).strong().color(C_MUTED));
            ui.add_space(6.0);
            egui::ScrollArea::horizontal().show(ui, |ui| {
                egui::Grid::new("compare_grid").num_columns(8).spacing([16.0, 6.0]).striped(true).show(ui, |ui| {
                    for h in ["Motor", "Tür", "Birincil metrik", "Mavi", "Kırmızı", "Mavi kalite", "Kırmızı kalite", "Mavi alt skorlar"] {
                        ui.label(RichText::new(h).size(11.0).strong().color(C_MUTED));
                    }
                    ui.end_row();
                    for r in &rows {
                        let id = r["id"].as_str().unwrap_or("");
                        if r["error"].is_string() {
                            ui.label(RichText::new(r["name"].as_str().unwrap_or("")).strong());
                            ui.label("—");
                            ui.label(RichText::new(format!("Hata: {}", r["error"].as_str().unwrap_or(""))).color(C_RED));
                            ui.end_row();
                            continue;
                        }
                        let is_win = r["primary_mode"].as_str() != Some("overall");
                        let fmt_p = |v: &Value| -> String {
                            match v.as_f64() {
                                Some(x) => if is_win { format!("%{:.1}", x) } else { format!("{:.1}", x) },
                                None => "—".to_string(),
                            }
                        };
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(r["short"].as_str().unwrap_or("")).strong().color(C_TEXT));
                            if id == active {
                                badge(ui, "aktif", C_GREEN);
                            }
                        });
                        ui.label(if r["kind"].as_str() == Some("decision") { "Karar" } else { "AI" });
                        ui.label(if is_win { "Kazanma olasılığı" } else { "Draft kalite skoru" });
                        ui.label(fmt_p(&r["blue_primary"]));
                        ui.label(fmt_p(&r["red_primary"]));
                        ui.label(r["blue_overall"].as_f64().map(|x| format!("{:.1}", x)).unwrap_or_else(|| "—".into()));
                        ui.label(r["red_overall"].as_f64().map(|x| format!("{:.1}", x)).unwrap_or_else(|| "—".into()));
                        let ss = &r["subscores"];
                        let sub_txt = if ss.is_object() && !ss.as_object().unwrap().is_empty() {
                            format!(
                                "eş {:.0} · sin {:.0} · has {:.0} · meta {:.0}",
                                ss["matchup"].as_f64().unwrap_or(0.0),
                                ss["synergy"].as_f64().unwrap_or(0.0),
                                ss["damage"].as_f64().unwrap_or(0.0),
                                ss["meta"].as_f64().unwrap_or(0.0)
                            )
                        } else {
                            "—".to_string()
                        };
                        ui.label(RichText::new(sub_txt).size(12.0).color(C_MUTED));
                        ui.end_row();
                    }
                });
            });
            ui.add_space(6.0);
            ui.label(RichText::new("Not: Birincil metrik AI modelleri için kazanma olasılığı, DraftLab v2 için draft kalite skorudur (0-100). Kalite sütunları tüm motorlar için ortak DraftLab v2 açıklama katmanından gelir.").size(11.0).color(C_MUTED));
        });
    }

    // ------------------------------------------------------------ CANLI MAÇ
    fn live_tab(&mut self, ui: &mut egui::Ui) {
        // LCU durum kopyası
        let (connected, phase, session, logs, accepted, auto_on, last_err) = {
            let st = self.lcu.state.lock().unwrap();
            (st.connected, st.phase.clone(), st.session.clone(), st.logs.clone(), st.accepted_count, st.auto_accept, st.last_error.clone())
        };
        self.live_connected = connected;

        // 1) Bağlantı + otomatik kuyruk kabulü kartı
        card(ui, |ui| {
            ui.columns(2, |cols| {
                // sol: durum
                let ui = &mut cols[0];
                ui.horizontal(|ui| {
                    if connected {
                        ui.label(RichText::new("●").size(18.0).color(C_GREEN));
                    } else {
                        ui.label(RichText::new("○").size(18.0).color(C_MUTED));
                    }
                    ui.vertical(|ui| {
                        ui.label(RichText::new(if connected { "League istemcisi bağlı" } else { "League istemcisi bekleniyor" }).size(15.0).strong().color(if connected { C_TEXT } else { C_MUTED }));
                        ui.label(RichText::new(format!("Oyun akışı: {}", lcu::phase_label(&phase))).size(12.5).color(if phase == "ChampSelect" { C_BLUE } else if phase == "ReadyCheck" { C_GOLD } else { C_MUTED }));
                    });
                });
                if let Some(e) = last_err {
                    if connected {
                        ui.label(RichText::new(format!("Son uyarı: {e}")).size(11.0).color(C_GOLD));
                    }
                }
                ui.label(RichText::new("İstemci açıkken oyun akışı saniyede birkaç kez yoklanır; şampiyon seçimi oturumu otomatik izlenir.").size(11.0).color(C_MUTED));
                // sağ: otomatik kabul
                let ui = &mut cols[1];
                let mut auto = auto_on;
                egui::Frame::none().fill(C_BG2).rounding(10.0).stroke(Stroke::new(1.0_f32, if auto_on { C_GREEN } else { C_LINE })).inner_margin(12.0).show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.vertical(|ui| {
                            ui.label(RichText::new("OTOMATİK KUYRUK KABULÜ").size(13.0).strong().color(C_TEXT));
                            ui.label(RichText::new("League istemcisi açıkken maç bulunduğunda (ReadyCheck) hazır onayı otomatik kabul edilir.").size(11.0).color(C_MUTED));
                        });
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            let btn_text = if auto_on { "AÇIK" } else { "KAPALI" };
                            let btn = egui::Button::new(RichText::new(btn_text).strong().color(if auto_on { Color32::from_rgb(11, 16, 32) } else { C_MUTED }))
                                .fill(if auto_on { C_GREEN } else { C_PANEL2 })
                                .stroke(Stroke::new(1.0_f32, if auto_on { C_GREEN } else { C_LINE }))
                                .rounding(16.0)
                                .min_size(egui::vec2(86.0, 30.0));
                            if ui.add(btn).clicked() {
                                auto = !auto_on;
                            }
                        });
                    });
                    if ui.checkbox(&mut auto, RichText::new(format!("Etkinleştir — şimdiye kadar {accepted} kez otomatik kabul edildi")).size(12.0).color(C_MUTED)).changed() {
                        // aşağıda uygulanır
                    }
                    if auto != auto_on {
                        self.lcu.set_auto_accept(auto);
                        self.toast(if auto { "Otomatik kuyruk kabulü açıldı" } else { "Otomatik kuyruk kabulü kapatıldı" });
                    }
                });
            });
        });

        // 2) Şampiyon seçimi
        ui.add_space(10.0);
        match &session {
            Some(sess) => self.live_session_ui(ui, sess),
            None => {
                card(ui, |ui| {
                    ui.vertical_centered(|ui| {
                        ui.add_space(14.0);
                        ui.label(RichText::new("Canlı şampiyon seçimi bekleniyor").size(17.0).strong().color(C_TEXT));
                        ui.add_space(4.0);
                        ui.label(RichText::new("League of Legends istemcisini açın ve bir maçın şampiyon seçimine girin.\nRakibin seçtiği şampiyonlar burada anlık görünecek; etkin AI motoru (üstteki seçici) rakip kompozisyona göre şampiyon önerecek.").size(12.5).color(C_MUTED));
                        ui.add_space(10.0);
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("Etkin öneri motoru:").size(12.0).color(C_MUTED));
                            ui.label(RichText::new(self.model_def(&self.model_id).map(|m| m["name"].as_str().unwrap_or("").to_string()).unwrap_or_default()).strong().color(C_VIOLET));
                        });
                        ui.add_space(10.0);
                    });
                });
            }
        }

        // 3) Olay günlüğü
        ui.add_space(10.0);
        card(ui, |ui| {
            ui.label(RichText::new("İSTEMCİ OLAYLARI").size(12.0).strong().color(C_MUTED));
            ui.add_space(4.0);
            egui::ScrollArea::vertical().max_height(130.0).auto_shrink([false, false]).stick_to_bottom(true).show(ui, |ui| {
                for l in logs.iter() {
                    let col = match l.kind {
                        1 => C_GREEN,
                        2 => C_GOLD,
                        _ => C_MUTED,
                    };
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(&l.time).monospace().size(11.5).color(C_MUTED));
                        ui.label(RichText::new(&l.text).size(12.0).color(col));
                    });
                }
            });
        });
    }

    fn live_session_ui(&mut self, ui: &mut egui::Ui, sess: &LiveSession) {
        let assets = self.assets.clone();
        // zamanlayıcı + sıra kartı
        let t = sess.time_left.max(0.0);
        let t_txt = format!("{}:{:02}", (t as u64) / 60, (t as u64) % 60);
        card(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(RichText::new(t_txt).size(30.0).strong().color(C_GOLD));
                ui.vertical(|ui| {
                    let ph = match sess.timer_phase.as_str() {
                        "BAN_PICK" => "Pick / Ban aşaması",
                        "PLANNING" => "Hazırlık aşaması",
                        "FINALIZATION" => "Son hazırlık",
                        "GAME_STARTING" => "Oyun başlıyor",
                        other => other,
                    };
                    ui.label(RichText::new(ph).size(13.5).strong().color(C_TEXT));
                    if sess.my_turn {
                        let typ = if sess.my_turn_type == "ban" { "Ban" } else { "Pick" };
                        if let Some(slot) = sess.my_team.iter().find(|p| p.is_local) {
                            let role = role_of(&slot.assigned);
                            ui.label(RichText::new(format!("Sıra sende: {} seçimi ({})", typ, role.map(|r| ROLE_LONG_TR[r]).unwrap_or("Rol atanmadı"))).size(13.0).strong().color(C_GOLD));
                        }
                    } else {
                        ui.label(RichText::new("Sıra sende değil — rakip seçimleri izleniyor.").size(12.0).color(C_MUTED));
                    }
                });
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if sess.is_aram {
                        badge(ui, "ARAM / özel mod algılandı", C_GOLD);
                    } else {
                        badge(ui, "5v5 Draft", C_BLUE);
                    }
                });
            });
        });

        ui.add_space(10.0);
        // takımlar
        ui.columns(2, |cols| {
            for side in 0..2usize {
                let ui = &mut cols[side];
                let team = if side == 0 { &sess.my_team } else { &sess.enemy_team };
                let bans = if side == 0 { &sess.my_bans } else { &sess.enemy_bans };
                let col = if side == 0 { C_BLUE } else { C_RED };
                egui::Frame::none().fill(C_PANEL).rounding(12.0).stroke(Stroke::new(1.0_f32, C_LINE)).inner_margin(12.0).show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(if side == 0 { "SENİN TAKIMIN" } else { "RAKİP TAKIMI" }).size(14.0).strong().color(col));
                        if side == 1 {
                            let n = team.iter().filter(|p| p.champion_id > 0 || p.hover_id > 0).count();
                            badge(ui, &format!("izleniyor · {n}/5 seçildi"), C_RED);
                        }
                    });
                    ui.add_space(6.0);
                    for r in 0..5 {
                        let slot = team.iter().find(|p| role_of(&p.assigned) == Some(r));
                        let (champ_txt, state_col, tag) = match slot {
                            Some(p) if p.champion_id > 0 => (champ_name(&assets, p.champion_id), C_TEXT, ""),
                            Some(p) if p.hover_id > 0 => (champ_name(&assets, p.hover_id), if side == 0 { C_BLUE } else { C_GOLD }, "seçiyor"),
                            _ => ("—".to_string(), C_MUTED, ""),
                        };
                        let is_local = slot.map(|p| p.is_local).unwrap_or(false);
                        let is_enemy_pick = side == 1 && champ_txt != "—";
                        egui::Frame::none().fill(if is_enemy_pick { Color32::from_rgb(44, 24, 38) } else { C_BG2 }).rounding(8.0).stroke(Stroke::new(1.0_f32, if is_enemy_pick { Color32::from_rgb(120, 50, 66) } else { C_LINE })).inner_margin(egui::Margin::symmetric(10.0, 7.0)).show(ui, |ui| {
                            ui.set_min_width(ui.available_width());
                            ui.horizontal(|ui| {
                                ui.label(RichText::new(ROLE_TR[r]).size(11.5).strong().color(C_MUTED));
                                ui.label(RichText::new(champ_txt).size(14.0).strong().color(state_col));
                                if !tag.is_empty() {
                                    ui.label(RichText::new(format!("({tag})")).size(11.0).color(C_MUTED));
                                }
                                if is_local {
                                    badge(ui, "sen", C_BLUE);
                                }
                            });
                        });
                        ui.add_space(4.0);
                    }
                    ui.add_space(4.0);
                    ui.horizontal_wrapped(|ui| {
                        ui.label(RichText::new("Banlar:").size(11.0).color(C_MUTED));
                        if bans.is_empty() {
                            ui.label(RichText::new("—").size(11.5).color(C_MUTED));
                        }
                        for &b in bans {
                            badge(ui, &champ_name(&assets, b), if side == 0 { C_BLUE } else { C_RED });
                        }
                    });
                });
            }
        });

        // 3) Canlı öneriler
        ui.add_space(10.0);
        let mdef = self.model_def(&self.model_id).cloned().unwrap_or(Value::Null);
        let local_role = sess.my_team.iter().find(|p| p.is_local).and_then(|p| role_of(&p.assigned));
        card(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new(format!("CANLI ÖNERİLER · {}", mdef["name"].as_str().unwrap_or(""))).size(12.0).strong().color(C_MUTED));
                if self.live_pending {
                    ui.spinner();
                    ui.label(RichText::new("hesaplanıyor…").size(12.0).color(C_MUTED));
                } else if self.live_rec.is_some() && self.live_rec_model == self.model_id {
                    badge(ui, &format!("güncel · {} ms", self.live_rec_ms), C_GREEN);
                }
            });
            if let Some(e) = &self.live_error {
                ui.label(RichText::new(format!("Öneri hatası: {e}")).color(C_RED));
            }
            let rec_ok = self.live_rec.is_some() && self.live_rec_model == self.model_id && self.live_rec_seq == sess.version;
            let rec = self.live_rec.clone().unwrap_or(Value::Null);
            let sugs = &rec["suggestions"];
            // bizim boş roller
            let mut empty_roles: Vec<usize> = Vec::new();
            for r in 0..5 {
                let slot = sess.my_team.iter().find(|p| role_of(&p.assigned) == Some(r));
                let picked = slot.map(|p| p.champion_id > 0).unwrap_or(false);
                if !picked {
                    empty_roles.push(r);
                }
            }
            if empty_roles.is_empty() {
                ui.add_space(4.0);
                ui.label(RichText::new("Takımın tamamlandı — rakip seçimleri izlenmeye devam ediyor. Rakibin son pick'lerine göre değerlendirme için Canlı Maç akışı sürer.").size(12.5).color(C_MUTED));
                return;
            }
            if !rec_ok {
                ui.label(RichText::new("Rakibin seçimlerine göre öneriler hazırlanıyor… (motor ilk çağrıda yükleniyor olabilir)").size(12.0).color(C_MUTED));
                return;
            }
            // öncelik: yerel oyuncunun rolü ilk
            if let Some(lr) = local_role {
                if let Some(pos) = empty_roles.iter().position(|&r| r == lr) {
                    empty_roles.remove(pos);
                    empty_roles.insert(0, lr);
                }
            }
            // sadece öneri gelen rolleri göster
            let show_roles: Vec<usize> = empty_roles.iter().copied().filter(|&r| sugs.get(ROLES[r]).map(|v| !v.is_null()).unwrap_or(false)).collect();
            if show_roles.is_empty() {
                ui.label(RichText::new("Bu draft durumu için öneri üretilemedi (rol atamaları henüz netleşmemiş olabilir).").color(C_MUTED));
                return;
            }
            ui.add_space(8.0);
            let ncols = show_roles.len().min(3);
            for chunk in show_roles.chunks(ncols) {
                ui.columns(ncols, |cols| {
                    for (i, &r) in chunk.iter().enumerate() {
                        let ui = &mut cols[i];
                        let d = &sugs[ROLES[r]];
                        let mut header = format!("{} ÖNERİLERİ", ROLE_TR[r]);
                        if local_role == Some(r) {
                            header.push_str(" · SENİN ROLÜN");
                        }
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(header).size(12.0).strong().color(if local_role == Some(r) { C_GOLD } else { C_MUTED }));
                        });
                        let cs = d["candidates"].as_array().cloned().unwrap_or_default();
                        for (idx, c) in cs.iter().enumerate() {
                            let is_win = c["win_prob"].is_number();
                            let val = if is_win { format!("%{:.1}", 100.0 * c["win_prob"].as_f64().unwrap_or(0.0)) } else { format!("{:.1}", c["score"].as_f64().unwrap_or(0.0)) };
                            let delta = c["delta"].as_f64().map(|d| format!("Δ {:+.1}", d)).unwrap_or_default();
                            let top = idx == 0;
                            egui::Frame::none()
                                .fill(if top { Color32::from_rgb(30, 42, 82) } else { C_BG2 })
                                .rounding(9.0)
                                .stroke(Stroke::new(if top { 1.5_f32 } else { 1.0_f32 }, if top { C_GOLD } else { C_LINE }))
                                .inner_margin(9.0)
                                .show(ui, |ui| {
                                    ui.set_min_width(ui.available_width());
                                    ui.horizontal(|ui| {
                                        ui.label(RichText::new(format!("{}", idx + 1)).strong().color(if top { C_GOLD } else { C_MUTED }).size(14.0));
                                        ui.label(RichText::new(c["champion"].as_str().unwrap_or("")).strong().color(if top { C_GOLD } else { C_TEXT }).size(14.5));
                                        if top {
                                            badge(ui, "ÖNERİLEN", C_GOLD);
                                        }
                                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                            ui.label(RichText::new(val).strong().color(C_GREEN).size(13.5));
                                        });
                                    });
                                    if let Some(reason) = c["reason"].as_str() {
                                        if !reason.is_empty() {
                                            ui.label(RichText::new(format!("{reason} {delta}")).size(11.0).color(C_MUTED));
                                        }
                                    }
                                });
                            ui.add_space(5.0);
                        }
                    }
                });
                ui.add_space(8.0);
            }
            ui.label(RichText::new("Öneriler, rakip takımın seçtiği (veya seçmekte olduğu) şampiyonlara göre etkin motorla anlık hesaplanır; rakip pick değiştikçe otomatik yenilenir.").size(11.0).color(C_MUTED));
        });
    }

    // ------------------------------------------------------------ MOTORLAR
    fn models_tab(&mut self, ui: &mut egui::Ui) {
        card(ui, |ui| {
            ui.label(RichText::new("GELİŞTİRİLEN TÜM YAPAY ZEKA MODELLERİ VE KARAR SİSTEMLERİ").size(12.0).strong().color(C_MUTED));
            ui.label(RichText::new("Bir karta tıklayıp \"Bu motoru kullan\" ile hem Pro Arena Draft hem Canlı Maç önerileri için etkin motoru değiştirebilirsiniz. AI modelleri kazanma olasılığı tahmin eder; karar sistemleri bu tahminleri farklı karar kurallarıyla pick/ban önerisine dönüştürür.").size(12.5).color(C_MUTED));
        });
        ui.add_space(10.0);
        let mut models = self.models.clone();
        let fam_rank = |m: &Value| -> u8 {
            if m["kind"].as_str() == Some("decision") {
                1
            } else if m["family"].as_str() == Some("old") {
                2
            } else {
                0
            }
        };
        models.sort_by_key(fam_rank);
        let mut pick: Option<String> = None;
        let ncols = 3usize;
        for chunk in models.chunks(ncols) {
            ui.columns(ncols, |cols| {
                for (i, m) in chunk.iter().enumerate() {
                    let ui = &mut cols[i];
                    let id = m["id"].as_str().unwrap_or("");
                    let active = id == self.model_id;
                    let fam_label = if m["kind"].as_str() == Some("decision") { "Karar Sistemi" } else if m["family"].as_str() == Some("old") { "Önceki AI" } else { "Yeni AI" };
                    let bcol = if m["kind"].as_str() == Some("decision") { C_VIOLET } else if m["family"].as_str() == Some("old") { C_GOLD } else { C_BLUE };
                    egui::Frame::none().fill(C_PANEL).rounding(12.0).stroke(Stroke::new(if active { 2.0_f32 } else { 1.0_f32 }, if active { C_BLUE } else { C_LINE })).inner_margin(13.0).show(ui, |ui| {
                        ui.set_min_height(210.0);
                        ui.horizontal_wrapped(|ui| {
                            badge(ui, fam_label, bcol);
                            if m["recommended"].as_bool() == Some(true) {
                                badge(ui, "ÖNERİLEN", C_GREEN);
                            }
                            if active {
                                badge(ui, "AKTİF", C_BLUE);
                            }
                        });
                        ui.add_space(4.0);
                        ui.label(RichText::new(m["name"].as_str().unwrap_or("")).size(15.0).strong().color(C_TEXT));
                        ui.label(RichText::new(m["type"].as_str().unwrap_or("")).size(11.5).color(C_MUTED));
                        ui.label(RichText::new(m["design"].as_str().unwrap_or("")).size(12.0).color(Color32::from_rgb(193, 203, 239)));
                        ui.add_space(4.0);
                        ui.horizontal_wrapped(|ui| {
                            let met = &m["metrics"];
                            if let Some(a) = met["auc"].as_f64() {
                                badge(ui, &format!("AUC {:.4}", a), C_GREEN);
                            }
                            if let Some(a) = met["log_loss"].as_f64() {
                                badge(ui, &format!("Log-loss {:.3}", a), C_GREEN);
                            }
                            if let Some(a) = met["oracle_auc"].as_f64() {
                                badge(ui, &format!("Oracle AUC {:.4}", a), C_GREEN);
                            }
                        });
                        ui.add_space(6.0);
                        if active {
                            ui.add_enabled(false, egui::Button::new("Şu an kullanılıyor").rounding(8.0));
                        } else {
                            let b = egui::Button::new(RichText::new("Bu motoru kullan").strong().color(Color32::WHITE)).fill(Color32::from_rgb(47, 126, 247)).stroke(Stroke::new(1.0_f32, C_BLUE)).rounding(8.0);
                            if ui.add(b).clicked() {
                                pick = Some(id.to_string());
                            }
                        }
                    });
                }
            });
            ui.add_space(10.0);
        }
        if let Some(id) = pick {
            self.select_model(&id);
            self.tab = Tab::Arena;
        }
    }

    // ------------------------------------------------------------ canlı tetikleme
    fn maybe_trigger_live(&mut self, ctx: &egui::Context) {
        let (sess, seq, connected) = {
            let st = self.lcu.state.lock().unwrap();
            (st.session.clone(), st.session_seq, st.connected)
        };
        if connected {
            ctx.request_repaint_after(Duration::from_millis(250));
        }
        let Some(sess) = sess else {
            if self.live_rec.is_some() {
                self.live_rec = None;
                self.live_rec_model.clear();
            }
            self.live_seq_seen = seq;
            return;
        };
        self.live_seq_seen = seq;
        let need = self.live_rec_seq != seq || self.live_rec_model != self.model_id || self.live_rec.is_none();
        if need && !self.live_pending {
            let (blue, red, bans) = live_payload(&self.assets, &sess);
            self.live_pending = true;
            self.live_pending_seq = seq;
            let _ = self.job_tx.send(Job::LiveRec { model: self.model_id.clone(), seq, blue, red, bans });
        }
    }
}

impl eframe::App for DraftApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        if let Some(mode) = self.demo.take() {
            self.tab = Tab::Arena;
            self.run_demo(&mode);
        }
        // Geliştirme/test: DRAFTSTUDIO_PICKER=<top|jungle|middle|bottom|utility|ban|all>
        // ortam değişkeniyle şampiyon seçici penceresini otomatik açar.
        if let Some(p) = self.demo_picker.take() {
            self.tab = Tab::Arena;
            match p.as_str() {
                "ban" => self.open_picker(PickerTarget::Ban { slot: 0 }),
                "all" => {
                    self.open_picker(PickerTarget::Pick { side: 0, role: 0 });
                    if let Some(st) = self.picker.as_mut() {
                        st.role_filter = None;
                    }
                }
                other => {
                    let role = ["top", "jungle", "middle", "bottom", "utility"].iter().position(|k| *k == other).unwrap_or(0);
                    self.open_picker(PickerTarget::Pick { side: 0, role });
                }
            }
        }
        self.icons.poll(ctx);
        self.poll_results();
        self.maybe_trigger_live(ctx);
        self.header(ctx);
        egui::CentralPanel::default().frame(egui::Frame::none().fill(C_BG).inner_margin(egui::Margin::symmetric(18.0, 14.0))).show(ctx, |ui| {
            egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                match self.tab {
                    Tab::Arena => self.arena_tab(ui),
                    Tab::Live => self.live_tab(ui),
                    Tab::Models => self.models_tab(ui),
                }
                ui.add_space(30.0);
            });
        });
        self.picker_modal(ctx);
        // toast
        if let Some((msg, t)) = &self.toast {
            if t.elapsed() > Duration::from_millis(2400) {
                self.toast = None;
            } else {
                ctx.request_repaint_after(Duration::from_millis(200));
                egui::Area::new(egui::Id::new("toast")).anchor(egui::Align2::CENTER_BOTTOM, egui::vec2(0.0, -22.0)).show(ctx, |ui| {
                    egui::Frame::none().fill(C_PANEL2).rounding(10.0).stroke(Stroke::new(1.0_f32, C_LINE)).inner_margin(egui::Margin::symmetric(16.0, 9.0)).show(ui, |ui| {
                        ui.label(RichText::new(msg).size(13.0).color(C_TEXT));
                    });
                });
            }
        }
    }
}

// ------------------------------------------------------------------ yardımcı çizimler
fn setup_style(ctx: &egui::Context) {
    let mut v = egui::Visuals::dark();
    v.panel_fill = C_BG;
    v.window_fill = C_PANEL;
    v.extreme_bg_color = C_BG2;
    v.faint_bg_color = Color32::from_rgb(24, 33, 66);
    v.widgets.noninteractive.bg_fill = C_PANEL;
    v.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, C_LINE);
    v.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, C_TEXT);
    v.widgets.inactive.bg_fill = C_PANEL2;
    v.widgets.inactive.weak_bg_fill = C_PANEL2;
    v.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, C_LINE);
    v.widgets.inactive.fg_stroke = Stroke::new(1.0_f32, C_TEXT);
    v.widgets.hovered.bg_fill = Color32::from_rgb(36, 50, 98);
    v.widgets.hovered.weak_bg_fill = Color32::from_rgb(36, 50, 98);
    v.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, C_BLUE);
    v.widgets.active.bg_fill = Color32::from_rgb(47, 126, 247);
    v.widgets.active.weak_bg_fill = Color32::from_rgb(47, 126, 247);
    v.selection.bg_fill = Color32::from_rgb(47, 126, 247);
    v.selection.stroke = Stroke::new(1.0_f32, C_TEXT);
    v.window_stroke = Stroke::new(1.0_f32, C_LINE);
    v.popup_shadow = egui::epaint::Shadow { offset: egui::vec2(0.0, 6.0), blur: 18.0, spread: 0.0, color: Color32::from_black_alpha(120) };
    v.window_shadow = egui::epaint::Shadow { offset: egui::vec2(0.0, 8.0), blur: 22.0, spread: 0.0, color: Color32::from_black_alpha(140) };
    ctx.set_visuals(v);

    let mut fonts = egui::FontDefinitions::default();
    let mut loaded = false;
    let candidates = [("SegoeUI", r"C:\Windows\Fonts\segoeui.ttf"), ("SegoeUIBold", r"C:\Windows\Fonts\segoeuib.ttf")];
    for (name, path) in candidates {
        if let Ok(bytes) = std::fs::read(path) {
            fonts.font_data.insert(name.to_string(), egui::FontData::from_owned(bytes));
            fonts.families.entry(FontFamily::Proportional).or_default().insert(0, name.to_string());
            loaded = true;
        }
    }
    if let Ok(bytes) = std::fs::read(r"C:\Windows\Fonts\consola.ttf") {
        fonts.font_data.insert("Consolas".to_string(), egui::FontData::from_owned(bytes));
        fonts.families.entry(FontFamily::Monospace).or_default().insert(0, "Consolas".to_string());
    }
    ctx.set_fonts(fonts);
    let _ = loaded;

    let mut style = (*ctx.style()).clone();
    style.spacing.item_spacing = egui::vec2(8.0, 6.0);
    style.spacing.button_padding = egui::vec2(12.0, 6.0);
    style.spacing.interact_size.y = 26.0;
    style.visuals.widgets.inactive.rounding = egui::Rounding::same(8.0);
    style.visuals.widgets.hovered.rounding = egui::Rounding::same(8.0);
    style.visuals.widgets.active.rounding = egui::Rounding::same(8.0);
    style.visuals.widgets.open.rounding = egui::Rounding::same(8.0);
    ctx.set_style(style);
}

fn card<R>(ui: &mut egui::Ui, add: impl FnOnce(&mut egui::Ui) -> R) -> R {
    egui::Frame::none().fill(C_PANEL).rounding(13.0).stroke(Stroke::new(1.0_f32, C_LINE)).inner_margin(egui::Margin::symmetric(14.0, 13.0)).show(ui, add).inner
}

fn badge(ui: &mut egui::Ui, text: &str, col: Color32) {
    let fill = Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 26);
    egui::Frame::none().fill(fill).rounding(10.0).stroke(Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 120))).inner_margin(egui::Margin::symmetric(8.0, 3.0)).show(ui, |ui| {
        ui.label(RichText::new(text).size(11.0).strong().color(col));
    });
}

fn metrics_summary(def: &Value) -> String {
    let m = &def["metrics"];
    let mut parts: Vec<String> = Vec::new();
    if let Some(a) = m["auc"].as_f64() {
        parts.push(format!("Test AUC {:.4}", a));
    }
    if let Some(a) = m["log_loss"].as_f64() {
        parts.push(format!("Log-loss {:.4}", a));
    }
    if let Some(a) = m["oracle_auc"].as_f64() {
        parts.push(format!("Oracle AUC {:.4}", a));
    }
    if let Some(n) = m["note"].as_str() {
        parts.push(n.to_string());
    }
    if parts.is_empty() {
        def["type"].as_str().unwrap_or("").to_string()
    } else {
        parts.join(" · ")
    }
}

fn commentary_block(ui: &mut egui::Ui, text: &str, max_h: f32) {
    egui::Frame::none().fill(C_BG2).rounding(10.0).stroke(Stroke::new(1.0_f32, C_LINE)).inner_margin(egui::Margin::symmetric(12.0, 10.0)).show(ui, |ui| {
        egui::ScrollArea::vertical().max_height(max_h).auto_shrink([false, false]).show(ui, |ui| {
            ui.add(egui::Label::new(RichText::new(text).monospace().size(11.5).color(Color32::from_rgb(200, 210, 245))).wrap_mode(egui::TextWrapMode::Wrap));
        });
    });
}

fn subscores_bars(ui: &mut egui::Ui, subs: &Value) {
    if !subs.is_object() || subs.as_object().unwrap().is_empty() {
        return;
    }
    ui.add_space(8.0);
    for (label, key, col) in [("Eşleşme", "matchup", C_BLUE), ("Sinerji", "synergy", C_VIOLET), ("Hasar", "damage", C_GOLD), ("Meta", "meta", C_GREEN)] {
        let v = subs[key].as_f64().unwrap_or(0.0).clamp(0.0, 100.0) as f32;
        ui.horizontal(|ui| {
            ui.allocate_ui_with_layout(egui::vec2(70.0, 18.0), Layout::left_to_right(Align::Center), |ui| {
                ui.label(RichText::new(label).size(11.5).color(C_MUTED));
            });
            let (rect, _) = ui.allocate_exact_size(egui::vec2((ui.available_width() - 44.0).max(60.0), 9.0), egui::Sense::hover());
            ui.painter().rect_filled(rect, 5.0, C_BG2);
            let mut fill = rect;
            fill.set_width(rect.width() * v / 100.0);
            ui.painter().rect_filled(fill, 5.0, col);
            ui.label(RichText::new(format!("{:.0}", v)).size(11.5).strong().color(C_TEXT));
        });
    }
}

fn side_card(ui: &mut egui::Ui, side: &str, blk: &Value, mode: &str) {
    let is_win = mode != "overall";
    let col = if side == "blue" { C_BLUE } else { C_RED };
    let primary = blk["primary"].as_f64().or_else(|| blk["overall"].as_f64()).unwrap_or(0.0);
    egui::Frame::none().fill(C_PANEL).rounding(12.0).stroke(Stroke::new(1.0_f32, C_LINE)).inner_margin(12.0).show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        ui.horizontal_wrapped(|ui| {
            let txt = if is_win { format!("%{:.1}", primary) } else { format!("{:.1}", primary) };
            ui.label(RichText::new(txt).size(30.0).strong().color(col));
            ui.label(RichText::new(if is_win { "Kazanma olasılığı" } else { "Draft kalite skoru (0-100)" }).size(12.0).color(C_MUTED));
            if let Some(g) = blk["grade"].as_str() {
                badge(ui, g, C_TEXT);
            }
            if is_win {
                if let Some(ov) = blk["overall"].as_f64() {
                    ui.label(RichText::new(format!("· Kalite {:.1} {}", ov, blk["grade"].as_str().unwrap_or(""))).size(12.0).color(C_MUTED));
                }
            }
        });
        // pick satırı
        ui.horizontal_wrapped(|ui| {
            for r in 0..5 {
                let nm = blk["picks"][ROLES[r]].as_str().unwrap_or("—");
                ui.label(RichText::new(format!("{} ", ROLE_TR[r])).size(10.5).strong().color(C_MUTED));
                ui.label(RichText::new(nm).size(12.5).color(C_TEXT));
                ui.add_space(4.0);
            }
        });
        subscores_bars(ui, &blk["subscores"]);
        // hasar fişleri
        if let Some(d) = blk["damage"].as_object() {
            ui.add_space(8.0);
            ui.horizontal_wrapped(|ui| {
                badge(ui, &format!("AD %{:.0}", 100.0 * d["ad"].as_f64().unwrap_or(0.0)), C_BLUE);
                badge(ui, &format!("AP %{:.0}", 100.0 * d["ap"].as_f64().unwrap_or(0.0)), C_VIOLET);
                badge(ui, &format!("True %{:.0}", 100.0 * d["true"].as_f64().unwrap_or(0.0)), C_GOLD);
                let minority = d["minority"].as_f64().unwrap_or(0.0);
                badge(ui, &format!("azınlık pay %{:.0} · {}", 100.0 * minority, d["label"].as_str().unwrap_or("")), if minority < 0.2 { C_GOLD } else { C_GREEN });
                if let Some(a) = blk["archetype"].as_str() {
                    badge(ui, &format!("arketip: {a}"), C_MUTED);
                }
                if let Some(gaps) = blk["gaps"].as_array() {
                    for g in gaps {
                        badge(ui, &format!("eksik: {}", g.as_str().unwrap_or("")), C_GOLD);
                    }
                }
            });
        }
        // motor özel ayrıntılar
        let dd = &blk["details"];
        if dd["rule_score"].is_number() && dd["rules"].is_array() {
            ui.add_space(8.0);
            ui.label(RichText::new(format!("Kural skoru: {:.0}/100", dd["rule_score"].as_f64().unwrap_or(0.0))).size(12.0).strong().color(C_GOLD));
            egui::Grid::new(format!("rules_{side}")).num_columns(3).spacing([10.0, 4.0]).striped(true).show(ui, |ui| {
                for r in dd["rules"].as_array().unwrap() {
                    let delta = r["delta"].as_f64().unwrap_or(0.0);
                    ui.label(RichText::new(format!("{} · {}", r["id"].as_str().unwrap_or(""), r["rule"].as_str().unwrap_or(""))).size(11.5).color(C_TEXT));
                    ui.label(RichText::new(format!("{:+.0}", delta)).size(11.5).strong().color(if delta >= 0.0 { C_GREEN } else { C_RED }));
                    ui.label(RichText::new(r["detail"].as_str().unwrap_or("")).size(11.5).color(C_MUTED));
                    ui.end_row();
                }
            });
        } else if dd["criteria"].is_object() && dd["weights"].is_object() {
            ui.add_space(8.0);
            let w = dd["weights"].as_object().unwrap();
            let c = dd["criteria"].as_object().unwrap();
            egui::Grid::new(format!("crit_{side}")).num_columns(3).spacing([12.0, 4.0]).striped(true).show(ui, |ui| {
                for k in ["win_prob", "matchup", "damage", "synergy", "meta", "role_fit"] {
                    if let Some(wv) = w.get(k).and_then(|v| v.as_f64()) {
                        ui.label(RichText::new(k).size(11.5).color(C_MUTED));
                        ui.label(RichText::new(format!("{:.2}", c.get(k).and_then(|v| v.as_f64()).unwrap_or(0.0))).size(11.5).color(C_TEXT));
                        ui.label(RichText::new(format!("ağırlık %{:.0}", 100.0 * wv)).size(11.5).color(C_MUTED));
                        ui.end_row();
                    }
                }
            });
        }
        if let Some(notes) = blk["notes"].as_array() {
            if !notes.is_empty() {
                ui.add_space(6.0);
                for n in notes {
                    if let Some(s) = n.as_str() {
                        ui.label(RichText::new(format!("• {s}")).size(11.5).color(C_MUTED));
                    }
                }
            }
        }
    });
}

// ------------------------------------------------------------------ şampiyon seçici
/// LoL istemcisi tarzı pick yuvası: solda şampiyon portresi (ya da "+"),
/// yanında adı ve unvanı. Tıklanınca görsel seçici penceresini açar.
/// Tıklandıysa true döner.
fn champ_slot_row(ui: &mut egui::Ui, icons: &mut IconStore, assets: &Assets, current: Option<usize>, accent: Color32, height: f32, placeholder: &str) -> bool {
    let width = ui.available_width();
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(width, height), egui::Sense::click());
    let hovered = resp.hovered();
    let painter = ui.painter().clone();
    let bg = if hovered { Color32::from_rgb(31, 43, 86) } else { C_BG2 };
    let stroke = if hovered { Stroke::new(1.5_f32, accent) } else { Stroke::new(1.0_f32, C_LINE) };
    painter.rect_filled(rect, 9.0, bg);
    painter.rect_stroke(rect, 9.0, stroke);
    let pad = 4.0;
    let icon_size = height - pad * 2.0;
    let icon_rect = egui::Rect::from_min_size(rect.min + egui::vec2(pad, pad), egui::vec2(icon_size, icon_size));
    match current {
        Some(ci) => {
            let ch = assets.champ_ref(ci);
            paint_portrait(&painter, icons, ci, &ch.name, icon_rect, false, 6.0);
            painter.rect_stroke(icon_rect, 6.0, Stroke::new(1.0_f32, accent));
            let tx = icon_rect.right() + 10.0;
            let name_pos = egui::pos2(tx, rect.center().y - if ch.title.is_empty() { 7.0 } else { 12.0 });
            painter.text(name_pos, egui::Align2::LEFT_CENTER, &ch.name, FontId::proportional(13.5), C_TEXT);
            if !ch.title.is_empty() {
                let mut job = egui::text::LayoutJob::simple_singleline(ch.title.clone(), FontId::proportional(10.5), C_MUTED);
                job.wrap = egui::text::TextWrapping { max_width: (rect.right() - tx - 48.0).max(40.0), max_rows: 1, break_anywhere: true, overflow_character: Some('…') };
                let galley = painter.layout_job(job);
                painter.galley(egui::pos2(tx, rect.center().y + 1.0), galley, C_MUTED);
            }
            // sağda "değiştir" ipucu
            painter.text(egui::pos2(rect.right() - 10.0, rect.center().y), egui::Align2::RIGHT_CENTER, "değiştir", FontId::proportional(10.0), if hovered { accent } else { C_MUTED });
        }
        None => {
            // boş yuva: "+" yer tutucu
            painter.rect_filled(icon_rect, 6.0, Color32::from_rgb(24, 34, 68));
            painter.rect_stroke(icon_rect, 6.0, Stroke::new(1.0_f32, if hovered { accent } else { C_LINE }));
            painter.text(icon_rect.center(), egui::Align2::CENTER_CENTER, "+", FontId::proportional((icon_size * 0.55).max(12.0)), if hovered { accent } else { C_MUTED });
            painter.text(egui::pos2(icon_rect.right() + 10.0, rect.center().y), egui::Align2::LEFT_CENTER, placeholder, FontId::proportional(12.5), if hovered { C_TEXT } else { C_MUTED });
        }
    }
    let resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand);
    resp.clicked()
}

/// Ban yuvası: küçük kare portre (ya da "+"). Tıklanınca seçiciyi açar.
fn ban_slot_tile(ui: &mut egui::Ui, icons: &mut IconStore, assets: &Assets, current: Option<usize>, size: f32) -> bool {
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(size, size), egui::Sense::click());
    let hovered = resp.hovered();
    let painter = ui.painter().clone();
    painter.rect_filled(rect, 8.0, if hovered { Color32::from_rgb(38, 28, 48) } else { C_BG2 });
    painter.rect_stroke(rect, 8.0, Stroke::new(if hovered { 1.5_f32 } else { 1.0_f32 }, if hovered { C_RED } else { C_LINE }));
    match current {
        Some(ci) => {
            let ch = assets.champ_ref(ci);
            let r = rect.shrink(2.0);
            paint_portrait(&painter, icons, ci, &ch.name, r, false, 6.0);
            // ban işareti: kırmızı çapraz
            painter.line_segment([r.left_top() + egui::vec2(4.0, 4.0), r.right_bottom() - egui::vec2(4.0, 4.0)], Stroke::new(1.5_f32, Color32::from_rgba_unmultiplied(255, 107, 122, 170)));
        }
        None => {
            painter.text(rect.center(), egui::Align2::CENTER_CENTER, "+", FontId::proportional(size * 0.5), if hovered { C_RED } else { C_MUTED });
        }
    }
    let resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand);
    resp.clicked()
}

// ------------------------------------------------------------------ canlı yardımcılar
fn role_of(assigned: &str) -> Option<usize> {
    let a = assigned.trim().to_lowercase();
    LCU_ROLE_KEYS.iter().position(|k| *k == a)
}

fn champ_name(assets: &Assets, champ_id: i64) -> String {
    match assets.champ_index_riot(champ_id) {
        Some(ci) => assets.champ_name(ci),
        None => format!("Şampiyon #{champ_id}"),
    }
}

/// LCU oturumundan motor girdilerini üretir: bizim takım = "blue" (kilitlenen
/// şampiyonlar), rakip = "red" (kilitlenen ya da o an üzerine gelinen şampiyon).
fn live_payload(assets: &Assets, sess: &LiveSession) -> (Value, Value, Value) {
    let mut blue = serde_json::Map::new();
    let mut red = serde_json::Map::new();
    for p in &sess.my_team {
        if let Some(r) = role_of(&p.assigned) {
            if p.champion_id > 0 {
                if let Some(ci) = assets.champ_index_riot(p.champion_id) {
                    blue.insert(ROLES[r].to_string(), Value::String(assets.champ_name(ci)));
                }
            }
        }
    }
    for p in &sess.enemy_team {
        if let Some(r) = role_of(&p.assigned) {
            let cid = if p.champion_id > 0 { p.champion_id } else { p.hover_id };
            if cid > 0 {
                if let Some(ci) = assets.champ_index_riot(cid) {
                    red.insert(ROLES[r].to_string(), Value::String(assets.champ_name(ci)));
                }
            }
        }
    }
    let mut bans: Vec<Value> = Vec::new();
    let mut seen: HashSet<usize> = HashSet::new();
    for &b in sess.bans.iter().chain(sess.my_bans.iter()).chain(sess.enemy_bans.iter()) {
        if let Some(ci) = assets.champ_index_riot(b) {
            if seen.insert(ci) {
                bans.push(Value::String(assets.champ_name(ci)));
            }
        }
    }
    (Value::Object(blue), Value::Object(red), Value::Array(bans))
}
