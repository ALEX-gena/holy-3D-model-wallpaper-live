use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::Deserialize;

#[derive(Deserialize)]
pub struct Config {
    pub model: String,
    #[serde(default = "default_transition")]
    pub transition: f32,
    // frame rate between poses while someone is around
    #[serde(default = "default_fps", alias = "idle_fps")]
    pub fps: u32,
    // seconds without any input before dropping to sleep_fps
    #[serde(default = "default_sleep_after")]
    pub sleep_after: f32,
    #[serde(default = "default_sleep_fps")]
    pub sleep_fps: u32,
    // frame rate for a moment after the cursor moves, so the eyes follow smoothly; 0 is off
    #[serde(default)]
    pub look_fps: u32,
    // the camera rests while this program is open in a terminal
    pub still_for: Option<String>,
    // window classes that show the desktop through them, so they never count as covering her
    #[serde(default = "default_see_through")]
    pub see_through: Vec<String>,
    #[serde(default = "default_msaa")]
    pub msaa: u32,
    #[serde(default = "default_pose")]
    pub default: Poses,
    #[serde(default)]
    pub order: Order,
    pub base: Option<String>,
    #[serde(default)]
    pub look: Look,
    #[serde(default)]
    pub physics: crate::phys::PhysCfg,
    // bone name parts of the hair, skirt, jacket and cloth chains; other models name them differently
    #[serde(default)]
    pub groups: crate::phys::Groups,
    // per model overrides, keyed by a part of the model file name
    #[serde(default)]
    pub profiles: HashMap<String, Profile>,
    #[serde(default)]
    pub toon: crate::toon::Toon,
    #[serde(skip, default = "one")]
    pub shine: f32,
    #[serde(skip)]
    pub arm_down: f32,
    #[serde(skip, default = "one")]
    pub body_width: f32,
    // folders searched for models in the settings app; the folder above the current model by default
    #[serde(default)]
    pub model_dirs: Vec<String>,
    #[serde(default)]
    pub camera: CameraCfg,
    // scales torso, head and shoulder angles of every pose; arms and legs are left alone
    #[serde(default = "default_intensity")]
    pub intensity: f32,
    // poses with a fixed dramatic camera are rare: picked with this chance, at most once per gap
    #[serde(default)]
    pub special: Vec<String>,
    #[serde(default)]
    pub touch: TouchCfg,
    #[serde(default)]
    pub zones: Vec<Zone>,
    #[serde(default = "default_special_chance")]
    pub special_chance: f32,
    #[serde(default = "default_special_gap")]
    pub special_gap: f32,
    #[serde(default)]
    pub poses: HashMap<String, PoseDef>,
    // a second file next to this one whose [poses] add to these or take their place
    pub poses_from: Option<String>,
    // that file was there but could not be read
    #[serde(skip)]
    pub poses_missing: bool,
    #[serde(default)]
    pub rules: Vec<Rule>,
    #[serde(default)]
    pub desktops: Vec<DesktopRule>,
    pub desktop_default: Option<Poses>,
    #[serde(skip)]
    pub dir: PathBuf,
}

#[derive(Deserialize, Default)]
#[serde(default)]
pub struct Profile {
    // degrees added to the arm pose of every pose, for models whose rest pose holds the arms higher
    pub arm_down: f32,
    // how wide the torso and skirt are taken to be, 1 for the first model
    pub body_width: Option<f32>,
    // glossiness, 1 for the first model; lower is more matte
    pub shine: Option<f32>,
    pub groups: Option<crate::phys::Groups>,
}

#[derive(Deserialize, Clone, Copy)]
#[serde(default)]
pub struct Look {
    pub enabled: bool,
    // distance from the head, in screen heights, at which the limits are reached
    pub reach: f32,
    pub eye_speed: f32,
    pub head_speed: f32,
    // maximum yaw and pitch in degrees
    pub eye: [f32; 2],
    pub head: [f32; 2],
    pub neck: [f32; 2],
}

impl Default for Look {
    fn default() -> Self {
        Look { enabled: true, reach: 0.6, eye_speed: 14.0, head_speed: 5.0, eye: [14.0, 9.0], head: [22.0, 12.0], neck: [8.0, 4.0] }
    }
}

// per-pose camera: zoom factor, frame shifts, and angles in degrees around and above her
#[derive(Deserialize, Clone, Copy)]
#[serde(default)]
pub struct CamDef {
    pub zoom: f32,
    pub x: f32,
    pub y: f32,
    pub yaw: f32,
    pub pitch: f32,
}

impl Default for CamDef {
    fn default() -> Self {
        CamDef { zoom: 1.0, x: 0.0, y: 0.0, yaw: 0.0, pitch: 0.0 }
    }
}

// pose changes start one of their camera moves with this chance, at most once per cooldown
#[derive(Deserialize, Clone)]
#[serde(default)]
pub struct CameraCfg {
    pub enabled: bool,
    pub strength: f32,
    pub chance: f32,
    pub cooldown: f32,
    pub spin: Vec<String>,
    // seconds the camera stays in the corner it ended up in after a turn, 0 to always return
    pub hold: f32,
    // seconds a new position after a pose change is kept
    pub keep: f32,
}

impl Default for CameraCfg {
    fn default() -> Self {
        CameraCfg { enabled: true, strength: 1.0, chance: 0.4, cooldown: 6.0, spin: vec!["counter".into()], hold: 6.0, keep: 30.0 }
    }
}

#[derive(Deserialize)]
pub struct PoseDef {
    // "shy" makes the eyes and head lead and the arms follow late
    pub timing: Option<String>,
    pub duration: Option<f32>,
    // seconds to look straight out of the screen instead of at the cursor
    pub stare: Option<f32>,
    // a stronger face that shows for an instant when the pose starts and relaxes into the normal one
    #[serde(default)]
    pub accent: HashMap<String, f32>,
    pub accent_secs: Option<f32>,
    // how the head and spine ease in as the pose lands: head pitch, head tilt, spine pitch
    pub settle: Option<[f32; 3]>,
    // a quick bodily reaction as the pose starts: "flinch", "shrink" or "bounce"
    pub reaction: Option<String>,
    // restless small movements while the pose is held, 1 is normal
    pub fidget: Option<f32>,
    #[serde(default)]
    pub cam: CamDef,
    #[serde(default)]
    pub shots: Vec<String>,
    #[serde(default)]
    pub face: HashMap<String, f32>,
    // offsets in model units: the hips for weight shift, or a foot to step
    #[serde(default, rename = "move")]
    pub moves: HashMap<String, [f32; 3]>,
    #[serde(flatten)]
    pub bones: HashMap<String, [f32; 3]>,
}

// the cursor resting on her head, hands or shoulders for a moment makes her react
#[derive(Deserialize, Clone)]
#[serde(default)]
pub struct TouchCfg {
    pub enabled: bool,
    pub dwell: f32,
    pub cooldown: f32,
    pub head: Vec<String>,
    pub hand: Vec<String>,
    pub shoulder: Vec<String>,
    // a program to tell about it, called with head, hand or shoulder as the last argument
    pub run: Vec<String>,
}

impl Default for TouchCfg {
    fn default() -> Self {
        TouchCfg { enabled: true, dwell: 0.6, cooldown: 8.0, head: vec!["pat".into()], hand: vec!["hand_shy".into()], shoulder: vec!["ticklish".into()], run: Vec::new() }
    }
}

// where the cursor is when the focus changes decides which poses are used; x and y are 0..1 of the screen
#[derive(Deserialize)]
pub struct Zone {
    pub x: Option<[f32; 2]>,
    pub y: Option<[f32; 2]>,
    // within this distance of her head instead, as a fraction of the screen height
    pub near_head: Option<f32>,
    pub pose: Poses,
}

#[derive(Deserialize)]
pub struct Rule {
    pub class: String,
    pub title: Option<String>,
    pub pose: Poses,
}

#[derive(Deserialize)]
pub struct DesktopRule {
    pub index: Option<i32>,
    pub name: Option<String>,
    pub pose: Poses,
}

#[derive(Deserialize)]
#[serde(untagged)]
pub enum Poses {
    One(String),
    Many(Vec<String>),
}

impl Poses {
    pub fn names(&self) -> &[String] {
        match self {
            Poses::One(s) => std::slice::from_ref(s),
            Poses::Many(v) => v,
        }
    }
}

#[derive(Deserialize, Default, Clone, Copy, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum Order {
    #[default]
    Random,
    Sequential,
}

fn one() -> f32 {
    1.0
}

fn default_special_chance() -> f32 {
    0.12
}

fn default_special_gap() -> f32 {
    40.0
}

fn default_intensity() -> f32 {
    1.0
}

fn default_transition() -> f32 {
    0.5
}

fn default_fps() -> u32 {
    15
}

fn default_sleep_after() -> f32 {
    120.0
}

fn default_sleep_fps() -> u32 {
    5
}

fn default_see_through() -> Vec<String> {
    ["kitty", "alacritty", "foot", "ghostty", "wezterm"].map(String::from).to_vec()
}

fn default_msaa() -> u32 {
    4
}

fn default_pose() -> Poses {
    Poses::One("idle".into())
}

fn read_poses(path: &Path) -> Result<HashMap<String, PoseDef>> {
    #[derive(Deserialize)]
    struct File {
        #[serde(default)]
        poses: HashMap<String, PoseDef>,
    }
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let f: File = toml::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
    Ok(f.poses)
}

impl Config {
    pub fn load() -> Result<Self> {
        let path = std::env::var_os("HOLY_CONFIG")
            .map(PathBuf::from)
            .or_else(|| {
                let home = std::env::var_os("HOME")?;
                let p = Path::new(&home).join(".config/holy-wallpaper/config.toml");
                p.exists().then_some(p)
            })
            .unwrap_or_else(|| "config.toml".into());
        let text = std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
        let mut cfg: Config = toml::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
        cfg.dir = path.parent().map(Path::to_path_buf).unwrap_or_default();
        // HOLY_POSES tries out another file
        let more = std::env::var_os("HOLY_POSES").map(PathBuf::from).or_else(|| cfg.poses_from.as_ref().map(|p| cfg.dir.join(p)));
        if let Some(p) = more.filter(|p| p.exists()) {
            match read_poses(&p) {
                Ok(more) => cfg.poses.extend(more),
                Err(e) => {
                    eprintln!("{e:#}");
                    cfg.poses_missing = true;
                }
            }
        }
        // HOLY_MODEL is for tests and thumbnails; the settings app's choice applies to the real wallpaper only
        if let Some(m) = std::env::var_os("HOLY_MODEL") {
            cfg.model = m.to_string_lossy().into_owned();
        } else if std::env::var_os("HOLY_CONFIG").is_none() {
            if let Some(m) = crate::settings::chosen_model() {
                cfg.model = m;
            }
        }
        let stem = cfg.model_path().file_stem().map(|n| n.to_string_lossy().to_lowercase()).unwrap_or_default();
        if let Some(p) = cfg.profiles.iter().find(|(k, _)| stem.contains(&k.to_lowercase())).map(|(_, p)| p) {
            cfg.arm_down = p.arm_down;
            cfg.body_width = p.body_width.unwrap_or(1.0);
            cfg.shine = p.shine.unwrap_or(1.0);
            if let Some(g) = &p.groups {
                cfg.groups = g.clone();
            }
        }
        Ok(cfg)
    }

    pub fn model_dirs(&self) -> Vec<PathBuf> {
        if !self.model_dirs.is_empty() {
            return self.model_dirs.iter().map(|d| self.dir.join(d)).collect();
        }
        let p = self.model_path();
        p.parent().and_then(Path::parent).map(|d| vec![d.to_path_buf()]).unwrap_or_default()
    }

    pub fn model_path(&self) -> PathBuf {
        self.dir.join(&self.model)
    }

    // the index identifies the rule so each rule keeps its own place in a sequence
    pub fn rule_for(&self, class: &str, title: &str) -> (usize, &[String]) {
        let hit = self.rules.iter().position(|r| {
            r.class.eq_ignore_ascii_case(class)
                && r.title.as_ref().is_none_or(|t| title.to_lowercase().contains(&t.to_lowercase()))
        });
        match hit {
            Some(i) => (i, self.rules[i].pose.names()),
            None => (usize::MAX, self.default.names()),
        }
    }

    pub fn desktop_rule(&self, index: i32, name: &str) -> (usize, &[String]) {
        let hit = self.desktops.iter().position(|d| {
            d.index.is_none_or(|i| i == index) && d.name.as_ref().is_none_or(|n| n.eq_ignore_ascii_case(name))
                && (d.index.is_some() || d.name.is_some())
        });
        match (hit, &self.desktop_default) {
            (Some(i), _) => (100_000 + i, self.desktops[i].pose.names()),
            (None, Some(p)) => (usize::MAX - 1, p.names()),
            (None, None) => (usize::MAX - 1, &[]),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn more_poses_come_from_a_second_file() {
        let d = std::env::temp_dir().join(format!("holy-poses-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let p = d.join("more.toml");
        std::fs::write(&p, "[poses.nod]\n\"頭\" = [5, 0, 0]\n[poses.nod.face]\n\"笑い\" = 0.5\n").unwrap();
        let more = read_poses(&p).unwrap();
        assert_eq!((more["nod"].bones["頭"], more["nod"].face["笑い"]), ([5.0, 0.0, 0.0], 0.5));
        std::fs::write(&p, "[poses.nod]\n\"頭\" = 5\n").unwrap();
        assert!(read_poses(&p).is_err());
        std::fs::remove_dir_all(d).unwrap();
    }
}
