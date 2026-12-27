//! Şampiyon portre simgeleri.
//!
//! Riot Data Dragon'dan indirilen 128x128 kare portreler `data/icons.bin`
//! içine gömülüdür (dosya biçimi: "LOLI" + sürüm u32 + adet u32, ardından her
//! kayıt için şampiyon dizini u32 + uzunluk u32 + PNG baytları). PNG çözme
//! arka plan iş parçacığında yapılır; hazır olanlar egui dokusu olarak
//! önbelleğe alınır, böylece arayüz açılışta donmaz.
#![allow(dead_code)]

use std::collections::{HashMap, HashSet};
use std::sync::mpsc::{channel, Receiver, Sender};

use eframe::egui::{self, Color32};

pub const ICONS_BIN: &[u8] = include_bytes!("../data/icons.bin");

pub struct IconStore {
    png: HashMap<usize, &'static [u8]>,
    textures: HashMap<usize, egui::TextureHandle>,
    requested: HashSet<usize>,
    req_tx: Sender<usize>,
    dec_rx: Receiver<(usize, egui::ColorImage)>,
}

impl IconStore {
    pub fn new(ctx: &egui::Context) -> IconStore {
        let png = parse_bin(ICONS_BIN);
        let (req_tx, req_rx) = channel::<usize>();
        let (dec_tx, dec_rx) = channel::<(usize, egui::ColorImage)>();
        // Çözücü iş parçacığı: gömülü PNG'leri RGBA'ya çevirir.
        let ctx2 = ctx.clone();
        std::thread::spawn(move || {
            let bytes: &'static [u8] = ICONS_BIN;
            let index = parse_bin(bytes);
            while let Ok(ci) = req_rx.recv() {
                let Some(data) = index.get(&ci) else { continue };
                let Ok(img) = image::load_from_memory_with_format(data, image::ImageFormat::Png) else { continue };
                let rgba = img.to_rgba8();
                let (w, h) = rgba.dimensions();
                let col = egui::ColorImage::from_rgba_unmultiplied([w as usize, h as usize], rgba.as_raw());
                if dec_tx.send((ci, col)).is_ok() {
                    ctx2.request_repaint();
                }
            }
        });
        IconStore { png, textures: HashMap::new(), requested: HashSet::new(), req_tx, dec_rx }
    }

    /// Dokusu hazırsa döner; değilse arka planda çözmeyi ister.
    pub fn get(&mut self, ci: usize) -> Option<egui::TextureHandle> {
        if let Some(t) = self.textures.get(&ci) {
            return Some(t.clone());
        }
        if self.png.contains_key(&ci) && self.requested.insert(ci) {
            let _ = self.req_tx.send(ci);
        }
        None
    }

    /// Çözülen görselleri her karede dokulara dönüştürür.
    pub fn poll(&mut self, ctx: &egui::Context) {
        while let Ok((ci, img)) = self.dec_rx.try_recv() {
            let tex = ctx.load_texture(format!("champ_icon_{ci}"), img, egui::TextureOptions::LINEAR);
            self.textures.insert(ci, tex);
        }
    }

    pub fn has_icon(&self, ci: usize) -> bool {
        self.png.contains_key(&ci)
    }
}

fn parse_bin(bin: &'static [u8]) -> HashMap<usize, &'static [u8]> {
    let mut map = HashMap::new();
    if bin.len() < 12 || &bin[0..4] != b"LOLI" {
        return map;
    }
    let count = u32::from_le_bytes([bin[8], bin[9], bin[10], bin[11]]) as usize;
    let mut off = 12usize;
    for _ in 0..count {
        if off + 8 > bin.len() {
            break;
        }
        let ci = u32::from_le_bytes([bin[off], bin[off + 1], bin[off + 2], bin[off + 3]]) as usize;
        let len = u32::from_le_bytes([bin[off + 4], bin[off + 5], bin[off + 6], bin[off + 7]]) as usize;
        off += 8;
        if off + len > bin.len() {
            break;
        }
        map.insert(ci, &bin[off..off + len]);
        off += len;
    }
    map
}

/// Portreyi belirtilen dikdörtgene çizer: doku hazır değilse baş harfli yer
/// tutucu, "soluk" ise (draftta başka yerde seçili) gri ton uygulanır.
pub fn paint_portrait(
    painter: &egui::Painter,
    icons: &mut IconStore,
    ci: usize,
    name: &str,
    rect: egui::Rect,
    dim: bool,
    rounding: f32,
) {
    // Arka plan (yüklenirken / simge yoksa görünür)
    painter.rect_filled(rect, rounding, Color32::from_rgb(28, 38, 74));
    match icons.get(ci) {
        Some(tex) => {
            let uv = egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0));
            let tint = if dim { Color32::from_rgb(105, 110, 130) } else { Color32::WHITE };
            painter.image(tex.id(), rect, uv, tint);
            if dim {
                painter.rect_filled(rect, rounding, Color32::from_black_alpha(70));
            }
        }
        None => {
            // Genişliğe sığan baş harf yer tutucu (doku gelince değişir)
            let ch = name.chars().next().map(|c| c.to_uppercase().to_string()).unwrap_or_else(|| "?".to_string());
            let col = if dim { Color32::from_rgb(110, 118, 145) } else { Color32::from_rgb(160, 176, 220) };
            painter.text(rect.center(), egui::Align2::CENTER_CENTER, ch, egui::FontId::proportional((rect.height() * 0.42).max(10.0)), col);
        }
    }
}
