//! Riot League Client (LCU) köprüsü: istemciyi keşfeder, HTTPS API'siyle
//! konuşur, oyun akışını (gameflow) izler, şampiyon seçimi oturumunu canlı
//! takip eder ve açıkken "hazır" onayını otomatik kabul eder.
#![allow(dead_code)]

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use base64::Engine;
use serde_json::Value;

#[derive(Clone, Debug)]
pub struct ClientCreds {
    pub port: u16,
    pub token: String,
    pub pid: Option<u32>,
}

#[derive(Clone, Debug, Default)]
pub struct PlayerSlot {
    pub cell_id: i64,
    pub champion_id: i64, // kilitlenen şampiyon (Riot championId)
    pub hover_id: i64,    // seçim sırasında üzerine gelinen şampiyon
    pub assigned: String, // "top" | "jungle" | "middle" | "bottom" | "utility"
    pub is_local: bool,
}

#[derive(Clone, Debug, Default)]
pub struct LiveSession {
    pub local_cell: i64,
    pub my_team: Vec<PlayerSlot>,
    pub enemy_team: Vec<PlayerSlot>,
    pub bans: Vec<i64>,
    pub my_bans: Vec<i64>,
    pub enemy_bans: Vec<i64>,
    pub timer_phase: String,
    pub time_left: f64,
    pub time_total: f64,
    pub my_turn: bool,
    pub my_turn_type: String, // "pick" | "ban" | ""
    pub in_progress_champ: i64,
    pub is_aram: bool,
    pub version: u64,
}

#[derive(Clone, Debug)]
pub struct LogEntry {
    pub time: String,
    pub text: String,
    pub kind: u8, // 0 bilgi, 1 başarı, 2 uyarı
}

pub struct LcuState {
    pub connected: bool,
    pub pid: Option<u32>,
    pub phase: String,
    pub session: Option<LiveSession>,
    pub logs: Vec<LogEntry>,
    pub accepted_count: u32,
    pub session_seq: u64,
    pub auto_accept: bool,
    pub last_error: Option<String>,
    pub last_poll_ms: u128,
}

impl Default for LcuState {
    fn default() -> Self {
        LcuState {
            connected: false,
            pid: None,
            phase: String::new(),
            session: None,
            logs: Vec::new(),
            accepted_count: 0,
            session_seq: 0,
            auto_accept: false,
            last_error: None,
            last_poll_ms: 0,
        }
    }
}

impl LcuState {
    pub fn log(&mut self, text: impl Into<String>, kind: u8) {
        self.logs.push(LogEntry { time: now_hms(), text: text.into(), kind });
        let n = self.logs.len();
        if n > 80 {
            self.logs.drain(0..n - 80);
        }
    }
}

pub fn now_hms() -> String {
    let secs = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    // Türkiye saati (UTC+3) yaklaşık yerel saat gösterimi
    let s = secs + 3 * 3600;
    format!("{:02}:{:02}:{:02}", (s / 3600) % 24, (s / 60) % 60, s % 60)
}

pub fn phase_label(phase: &str) -> &'static str {
    match phase {
        "" => "İstemci bekleniyor",
        "None" => "İstemci açık — oyun yok",
        "Lobby" => "Lobi",
        "Matchmaking" => "Sıra aranıyor…",
        "ReadyCheck" => "Maç kabulü bekleniyor!",
        "ChampSelect" => "Şampiyon seçimi",
        "GameStart" => "Oyun başlıyor",
        "InProgress" => "Oyun içinde",
        "Reconnect" => "Yeniden bağlanma",
        "WaitingForStats" => "İstatistikler bekleniyor",
        "PreEndOfGame" => "Oyun sonu",
        "EndOfGame" => "Oyun bitti",
        "TerminatedInError" => "Hata ile sonlandı",
        _ => "Bilinmeyen aşama",
    }
}

// ------------------------------------------------------------------ keşif
/// Çalışan LeagueClientUx sürecinin komut satırından port + token bulur.
pub fn discover_client() -> Option<ClientCreds> {
    if let (Ok(port), Ok(token)) = (std::env::var("LCU_APP_PORT"), std::env::var("LCU_TOKEN")) {
        if let Ok(p) = port.parse::<u16>() {
            return Some(ClientCreds { port: p, token, pid: None });
        }
    }
    let mut sys = sysinfo::System::new_all();
    sys.refresh_processes();
    for (pid, proc_) in sys.processes() {
        let name = proc_.name().to_lowercase();
        if !name.contains("leagueclientux") {
            continue;
        }
        let mut port: Option<u16> = None;
        let mut token: Option<String> = None;
        let mut install_dir: Option<String> = None;
        for arg in proc_.cmd() {
            let a = arg.as_str();
            if let Some(v) = a.strip_prefix("--app-port=") {
                port = v.parse::<u16>().ok();
            } else if let Some(v) = a.strip_prefix("--remoting-auth-token=") {
                token = Some(v.to_string());
            } else if let Some(v) = a.strip_prefix("--install-directory=") {
                install_dir = Some(v.to_string());
            }
        }
        if port.is_none() || token.is_none() {
            if let Some(dir) = &install_dir {
                if let Some(lf) = read_lockfile(std::path::Path::new(dir)) {
                    port = Some(lf.port);
                    token = Some(lf.token);
                }
            }
        }
        if let (Some(p), Some(t)) = (port, token) {
            return Some(ClientCreds { port: p, token: t, pid: Some(pid.as_u32()) });
        }
        // lockfile exe dizininden
        if let Some(exe) = proc_.exe() {
            if let Some(lf) = read_lockfile(exe.parent().unwrap_or(std::path::Path::new("."))) {
                return Some(ClientCreds { port: lf.port, token: lf.token, pid: Some(pid.as_u32()) });
            }
        }
    }
    None
}

pub fn read_lockfile(dir: &std::path::Path) -> Option<ClientCreds> {
    let txt = std::fs::read_to_string(dir.join("lockfile")).ok()?;
    let parts: Vec<&str> = txt.trim().split(':').collect();
    if parts.len() >= 4 {
        let port = parts[2].parse::<u16>().ok()?;
        return Some(ClientCreds { port, token: parts[3].to_string(), pid: parts[1].parse::<u32>().ok() });
    }
    None
}

// ------------------------------------------------------------------ istemci
pub struct LcuClient {
    pub creds: ClientCreds,
    agent: ureq::Agent,
    auth: String,
}

impl LcuClient {
    pub fn new(creds: ClientCreds) -> LcuClient {
        let tls = native_tls::TlsConnector::builder()
            .danger_accept_invalid_certs(true)
            .danger_accept_invalid_hostnames(true)
            .build()
            .expect("tls");
        let agent = ureq::AgentBuilder::new()
            .tls_connector(Arc::new(tls))
            .timeout(Duration::from_millis(1500))
            .build();
        let auth = format!("Basic {}", base64::engine::general_purpose::STANDARD.encode(format!("riot:{}", creds.token)));
        LcuClient { creds, agent, auth }
    }

    fn url(&self, path: &str) -> String {
        format!("https://127.0.0.1:{}{}", self.creds.port, path)
    }

    pub fn get_json(&self, path: &str) -> Result<Value, String> {
        match self.agent.get(&self.url(path)).set("Authorization", &self.auth).call() {
            Ok(resp) => resp.into_json::<Value>().map_err(|e| e.to_string()),
            Err(ureq::Error::Status(code, _)) => Err(format!("HTTP {code}")),
            Err(e) => Err(e.to_string()),
        }
    }

    pub fn post_empty(&self, path: &str) -> Result<(), String> {
        match self.agent.post(&self.url(path)).set("Authorization", &self.auth).set("Content-Type", "application/json").send_string("{}") {
            Ok(_) => Ok(()),
            Err(ureq::Error::Status(code, _)) => Err(format!("HTTP {code}")),
            Err(e) => Err(e.to_string()),
        }
    }

    pub fn gameflow_phase(&self) -> Result<String, String> {
        let v = self.get_json("/lol-gameflow/v1/gameflow-phase")?;
        Ok(v.as_str().unwrap_or("None").to_string())
    }

    pub fn accept_ready_check(&self) -> Result<(), String> {
        self.post_empty("/lol-matchmaking/v1/ready-check/accept")
    }
}

// ------------------------------------------------------------------ oturum ayrıştırma
fn json_i64(v: &Value) -> i64 {
    v.as_i64().or_else(|| v.as_f64().map(|f| f as i64)).unwrap_or(0)
}

fn slot_from(v: &Value, local_cell: i64) -> PlayerSlot {
    let cell = json_i64(&v["cellId"]);
    PlayerSlot {
        cell_id: cell,
        champion_id: 0,
        // myTeam/theirTeam[].championId kilitlenene kadar hover'ı da taşıyabilir;
        // kilitli pick'ler yalnızca tamamlanmış "pick" aksiyonlarından doğrulanır.
        hover_id: json_i64(&v["championId"]),
        assigned: v["assignedPosition"].as_str().unwrap_or("").to_string(),
        is_local: cell == local_cell,
    }
}

pub fn parse_session(v: &Value) -> LiveSession {
    let local_cell = json_i64(&v["localPlayerCellId"]);
    let mut my_team: Vec<PlayerSlot> = v["myTeam"].as_array().map(|a| a.iter().map(|p| slot_from(p, local_cell)).collect()).unwrap_or_default();
    let mut enemy_team: Vec<PlayerSlot> = v["theirTeam"].as_array().map(|a| a.iter().map(|p| slot_from(p, local_cell)).collect()).unwrap_or_default();
    my_team.sort_by_key(|p| p.cell_id);
    enemy_team.sort_by_key(|p| p.cell_id);

    let mut bans: Vec<i64> = Vec::new();
    let mut my_bans: Vec<i64> = Vec::new();
    let mut enemy_bans: Vec<i64> = Vec::new();
    let mut my_turn = false;
    let mut my_turn_type = String::new();
    let mut in_progress_champ = 0i64;

    if let Some(groups) = v["actions"].as_array() {
        for group in groups {
            let Some(arr) = group.as_array() else { continue };
            for a in arr {
                let typ = a["type"].as_str().unwrap_or("");
                let actor = json_i64(&a["actorCellId"]);
                let champ = json_i64(&a["championId"]);
                let completed = a["completed"].as_bool().unwrap_or(false);
                let in_progress = a["isInProgress"].as_bool().unwrap_or(false);
                if typ == "ban" && completed && champ > 0 {
                    if !bans.contains(&champ) {
                        bans.push(champ);
                    }
                    if actor < 5 {
                        my_bans.push(champ);
                    } else {
                        enemy_bans.push(champ);
                    }
                }
                if typ == "pick" && champ > 0 {
                    let target: &mut Vec<PlayerSlot> = if actor < 5 { &mut my_team } else { &mut enemy_team };
                    if let Some(slot) = target.iter_mut().find(|p| p.cell_id == actor) {
                        if completed {
                            // kilitlenen pick: oturum alanındaki hover'ı geçersiz kılar
                            slot.champion_id = champ;
                            slot.hover_id = 0;
                        } else if slot.hover_id == 0 {
                            slot.hover_id = champ;
                        }
                    }
                }
                if in_progress && actor == local_cell {
                    my_turn = true;
                    my_turn_type = typ.to_string();
                    if typ == "pick" {
                        in_progress_champ = champ;
                    }
                }
            }
        }
    }
    let timer = &v["timer"];
    let infinite = timer["isInfinite"].as_bool().unwrap_or(false);
    let time_left = if infinite { 0.0 } else { (timer["adjustedTimeLeftInPhase"].as_f64().unwrap_or(0.0) / 1000.0).max(0.0) };
    let time_total = timer["totalTimeInPhase"].as_f64().unwrap_or(0.0) / 1000.0;
    let timer_phase = timer["phase"].as_str().unwrap_or("").to_string();

    LiveSession {
        local_cell,
        my_team,
        enemy_team,
        bans,
        my_bans,
        enemy_bans,
        timer_phase,
        time_left,
        time_total,
        my_turn,
        my_turn_type,
        in_progress_champ,
        is_aram: v["isAram"].as_bool().unwrap_or(false) || v["benchEnabled"].as_bool().unwrap_or(false),
        version: 0,
    }
}

fn session_fingerprint(s: &LiveSession) -> u64 {
    // oturum içeriği değişti mi? (zamanlayıcı hariç)
    let mut h: u64 = 1469598103934665603;
    let mut mix = |x: i64| {
        h ^= x as u64;
        h = h.wrapping_mul(1099511628211);
    };
    mix(s.local_cell);
    for p in &s.my_team {
        mix(p.cell_id);
        mix(p.champion_id);
        mix(p.hover_id);
    }
    for p in &s.enemy_team {
        mix(p.cell_id);
        mix(p.champion_id);
        mix(p.hover_id);
    }
    for &b in &s.bans {
        mix(b);
    }
    mix(s.my_turn as i64);
    mix(s.in_progress_champ);
    h
}

// ------------------------------------------------------------------ arka plan iş parçacığı
pub struct LcuShared {
    pub state: Mutex<LcuState>,
    pub auto_accept: AtomicBool,
}

impl LcuShared {
    pub fn new() -> Arc<LcuShared> {
        Arc::new(LcuShared { state: Mutex::new(LcuState::default()), auto_accept: AtomicBool::new(false) })
    }
    pub fn set_auto_accept(&self, on: bool) {
        self.auto_accept.store(on, Ordering::SeqCst);
        let mut st = self.state.lock().unwrap();
        st.auto_accept = on;
        st.log(if on { "Otomatik kuyruk kabulü AÇILDI — hazır onayı gelince otomatik kabul edilecek." } else { "Otomatik kuyruk kabulü kapatıldı." }, if on { 1 } else { 0 });
    }
}

pub fn spawn_lcu_thread(shared: Arc<LcuShared>, repaint: impl Fn() + Send + 'static + Clone + 'static) {
    std::thread::spawn(move || {
        let mut client: Option<LcuClient> = None;
        let mut last_phase = String::new();
        let mut last_fp: Option<u64> = None;
        let mut accepted_this_ready = false;
        let mut logged_waiting = false;
        loop {
            let t0 = std::time::Instant::now();
            if client.is_none() {
                match discover_client() {
                    Some(creds) => {
                        let c = LcuClient::new(creds);
                        let mut st = shared.state.lock().unwrap();
                        st.connected = true;
                        st.pid = c.creds.pid;
                        st.last_error = None;
                        st.log("League istemcisi bulundu ve API'ye bağlanıldı.", 1);
                        drop(st);
                        client = Some(c);
                        logged_waiting = false;
                    }
                    None => {
                        let mut st = shared.state.lock().unwrap();
                        let was = st.connected;
                        st.connected = false;
                        st.phase.clear();
                        st.session = None;
                        if was {
                            st.log("League istemcisi kapandı / bağlantı koptu.", 2);
                        } else if !logged_waiting {
                            st.log("League istemcisi bekleniyor… (LeagueClientUx.exe çalıştığında otomatik bağlanır)", 0);
                            logged_waiting = true;
                        }
                        st.last_poll_ms = t0.elapsed().as_millis();
                        last_phase.clear();
                        last_fp = None;
                        accepted_this_ready = false;
                        drop(st);
                        repaint();
                        std::thread::sleep(Duration::from_millis(1200));
                        continue;
                    }
                }
            }
            let c = client.as_ref().unwrap();
            match c.gameflow_phase() {
                Ok(phase) => {
                    if phase != last_phase {
                        {
                            let mut st = shared.state.lock().unwrap();
                            if phase == "ChampSelect" {
                                st.log("Şampiyon seçimi başladı — canlı takip aktif.", 1);
                            } else if phase == "ReadyCheck" {
                                st.log("Maç bulundu! Hazır onayı bekleniyor…", 1);
                            } else if phase == "Matchmaking" {
                                st.log("Sıra aranıyor…", 0);
                            } else if phase == "Lobby" {
                                st.log("Lobiye girildi.", 0);
                            } else if phase == "InProgress" {
                                st.log("Oyun başladı.", 0);
                            } else if phase == "EndOfGame" || phase == "None" {
                                if !last_phase.is_empty() && last_phase != "None" {
                                    st.log("Oyun akışı sona erdi.", 0);
                                }
                            }
                            st.phase = phase.clone();
                            st.last_error = None;
                        }
                        last_phase = phase.clone();
                        if phase != "ReadyCheck" {
                            accepted_this_ready = false;
                        }
                    }
                    if phase == "ReadyCheck" && shared.auto_accept.load(Ordering::SeqCst) && !accepted_this_ready {
                        accepted_this_ready = true;
                        match c.accept_ready_check() {
                            Ok(_) => {
                                let mut st = shared.state.lock().unwrap();
                                st.accepted_count += 1;
                                st.log("Hazır onayı OTOMATİK KABUL edildi.", 1);
                            }
                            Err(e) => {
                                accepted_this_ready = false;
                                let mut st = shared.state.lock().unwrap();
                                st.log(format!("Hazır onayı kabul edilemedi: {e}"), 2);
                            }
                        }
                    }
                    if phase == "ChampSelect" {
                        match c.get_json("/lol-champ-select/v1/session") {
                            Ok(v) => {
                                let mut sess = parse_session(&v);
                                let fp = session_fingerprint(&sess);
                                let mut st = shared.state.lock().unwrap();
                                if last_fp != Some(fp) {
                                    st.session_seq += 1;
                                    sess.version = st.session_seq;
                                    last_fp = Some(fp);
                                } else if let Some(prev) = &st.session {
                                    sess.version = prev.version;
                                }
                                st.session = Some(sess);
                                st.last_error = None;
                            }
                            Err(e) => {
                                // 404: seçim henüz hazır değil ya da bitti
                                let mut st = shared.state.lock().unwrap();
                                if e != "HTTP 404" {
                                    st.last_error = Some(e);
                                }
                            }
                        }
                    } else {
                        let mut st = shared.state.lock().unwrap();
                        if st.session.is_some() {
                            st.session = None;
                            st.session_seq += 1;
                        }
                        last_fp = None;
                    }
                }
                Err(e) => {
                    // bağlantı koptu → istemciyi yeniden keşfetmeyi dene
                    let mut st = shared.state.lock().unwrap();
                    st.last_error = Some(e);
                    st.connected = false;
                    st.session = None;
                    st.log("İstemci bağlantısı koptu; yeniden aranıyor…", 2);
                    drop(st);
                    client = None;
                    last_phase.clear();
                    last_fp = None;
                }
            }
            {
                let mut st = shared.state.lock().unwrap();
                st.last_poll_ms = t0.elapsed().as_millis() + 320;
            }
            repaint();
            std::thread::sleep(Duration::from_millis(320));
        }
    });
}
