use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::f32::consts::TAU;
use std::time::Instant;

use glam::{EulerRot, Mat4, Quat, Vec3};

use crate::act::Act;
use crate::config::Config;
use crate::gfx::Cam;
use crate::pmx;
use crate::shot::Kind;
use crate::skel::{Pose, Skeleton};

const PI_F: f32 = std::f32::consts::PI;
const KICK_LEN: f32 = 1.8;
const SPIN_LEN: f32 = 1.35;
const CAM_SMOOTH: f32 = 0.7;

// zero at both ends with a flat start and finish
fn sm_fade(p: f32) -> f32 {
    smoother(p)
}

fn smoother(p: f32) -> f32 {
    let p = p.clamp(0.0, 1.0);
    p * p * p * (p * (p * 6.0 - 15.0) + 10.0)
}

// snaps up in `rise` seconds and eases back to zero over `fall`
fn jolt(t: f32, rise: f32, fall: f32) -> f32 {
    if t < 0.0 {
        0.0
    } else if t < rise {
        1.0 - (1.0 - t / rise).powi(3)
    } else {
        1.0 - smoother((t - rise) / fall)
    }
}

#[derive(Clone, Copy, PartialEq)]
pub enum Reaction {
    // startled: shoulders jump, body pulls back, arms fly up
    Flinch,
    // embarrassed: hunches, ducks the head and turns it away
    Shrink,
    // delighted: two small hops
    Bounce,
}

impl Reaction {
    pub const NAMES: [&str; 3] = ["flinch", "shrink", "bounce"];

    pub fn parse(s: &str) -> Option<Reaction> {
        match s {
            "flinch" => Some(Reaction::Flinch),
            "shrink" => Some(Reaction::Shrink),
            "bounce" => Some(Reaction::Bounce),
            _ => None,
        }
    }
}


pub struct Anim {
    skel: Skeleton,
    poses: HashMap<String, Pose>,
    faces: HashMap<String, Vec<f32>>,
    morphs: Vec<String>,
    face_from: Vec<f32>,
    face_to: Vec<f32>,
    face_start: Instant,
    blink: Option<usize>,
    micro: [Option<usize>; 3],
    accents: HashMap<String, (Vec<f32>, f32)>,
    accent: (Vec<f32>, f32),
    from: Pose,
    to: Pose,
    start: Instant,
    kick: Instant,
    duration: Cell<f32>,
    transition: f32,
    root: Option<usize>,
    t0: Instant,
    spine: Option<usize>,
    spine2: Option<usize>,
    hips: Option<usize>,
    head: Option<usize>,
    center: Option<usize>,
    arm_l: Option<usize>,
    arm_r: Option<usize>,
    eyes: Option<usize>,
    neck: Option<usize>,
    look: Cell<crate::config::Look>,
    look_target: Cell<[f32; 2]>,
    stares: HashMap<String, f32>,
    stare_until: Cell<Option<Instant>>,
    // eye x, eye y, head x, head y
    look_cur: Cell<[f32; 4]>,
    look_at: Cell<Instant>,
    spin: Cell<(Instant, f32)>,
    cams: HashMap<String, Cam>,
    cam_goal: Cell<Cam>,
    cam_cur: Cell<Cam>,
    cam_vel: Cell<[f32; 5]>,
    cam_at: Cell<Instant>,
    cam_busy: Cell<bool>,
    pub fixed_cam: bool,
    // the camera eases back to the plain view and stays there
    pub still: bool,
    shots: HashMap<String, Vec<Kind>>,
    shot: Cell<Option<(Instant, Kind, f32)>>,
    shot_prev: Cell<(Instant, [f32; 7])>,
    shot_end: Cell<Instant>,
    cam_cfg: crate::config::CameraCfg,
    seed: Cell<u32>,
    marks: [Option<usize>; 5],
    points: Cell<[Vec3; 5]>,
    last_shot: Cell<Option<Kind>>,
    delay: Vec<f32>,
    delay_shy: Vec<f32>,
    timings: HashMap<String, (bool, Option<f32>)>,
    slow: Cell<bool>,
    settles: HashMap<String, [f32; 3]>,
    settle: Cell<[f32; 3]>,
    reactions: HashMap<String, Reaction>,
    reaction: Option<Reaction>,
    react_at: Instant,
    fidgets: HashMap<String, f32>,
    fidget: f32,
    // which way a shy turn goes, -1 or 1
    side: f32,
    shoulder_l: Option<usize>,
    shoulder_r: Option<usize>,
    spin_diag: Cell<f32>,
    hold: Cell<(Instant, [f32; 3])>,
    phys: RefCell<crate::phys::Phys>,
    legs: crate::legs::Legs,
    body: crate::body::Body,
    phys_cfg: Cell<crate::phys::PhysCfg>,
    phys_at: Cell<Instant>,
}

const ARM_LIMIT: f32 = 72.0;
const DEFAULT_SETTLE: [f32; 3] = [-3.0, 0.0, 1.5];
const CORE: [&str; 7] = ["上半身", "上半身2", "下半身", "首", "頭", "左肩", "右肩"];

// the hips and eyes lead and the head and hair follow a moment later
fn bone_delay(name: &str, shy: bool) -> f32 {
    // the forearm twist has to be done before the arm moves, or the hand spins in view
    if name.contains('捩') && !name.contains('腕') {
        return 0.0;
    }
    if shy {
        return bone_delay_shy(name);
    }
    if name.contains("センター") || name.contains("下半身") || name.contains("腰") || name.contains('目') {
        0.0
    } else if name.contains("上半身") {
        0.04
    } else if name.contains('肩') || name.contains('腕') || name.contains("ひじ") || name.contains('手') {
        0.08
    } else if name.contains('首') || name.contains('頭') || name.contains('指') {
        0.12
    } else {
        0.05
    }
}

// eyes and head react first, then shoulders, the arms late, and the feet last
fn bone_delay_shy(name: &str) -> f32 {
    if name.contains('目') {
        0.0
    } else if name.contains('首') || name.contains('頭') {
        0.1
    } else if name.contains("上半身") {
        0.15
    } else if name.contains('肩') {
        0.2
    } else if name.contains('腕') || name.contains("ひじ") {
        0.35
    } else if name.contains('手') || name.contains('指') {
        0.45
    } else {
        0.3
    }
}

fn euler(d: [f32; 3]) -> Quat {
    Quat::from_euler(EulerRot::YXZ, d[1].to_radians(), d[0].to_radians(), d[2].to_radians())
}

impl Anim {
    pub fn new(bones: &[pmx::Bone], morphs: &[pmx::Morph], cfg: &Config) -> Self {
        let skel = Skeleton::new(bones);
        let n = skel.len();
        let mut poses = HashMap::new();
        let mut faces = HashMap::new();
        let mut cams = HashMap::new();
        let mut shots = HashMap::new();
        let mut settles = HashMap::new();
        let mut timings = HashMap::new();
        let mut stares = HashMap::new();
        let mut accents = HashMap::new();
        let mut reactions = HashMap::new();
        let mut fidgets = HashMap::new();
        let base = cfg.base.as_ref().and_then(|b| cfg.poses.get(b));
        for (name, def) in &cfg.poses {
            let mut p = Pose::new(n);
            let mut f = vec![0.0; morphs.len()];
            // a pose only lists what differs from the base pose
            let mut bones = base.map(|b| b.bones.clone()).unwrap_or_default();
            bones.extend(def.bones.iter().map(|(k, v)| (k.clone(), *v)));
            let mut face = base.map(|b| b.face.clone()).unwrap_or_default();
            face.extend(def.face.iter().map(|(k, v)| (k.clone(), *v)));
            for (morph, w) in &face {
                match morphs.iter().position(|m| m.name == *morph) {
                    Some(i) => f[i] = *w,
                    None => eprintln!("pose {name}: unknown morph {morph}"),
                }
            }
            let mut moves = base.map(|b| b.moves.clone()).unwrap_or_default();
            moves.extend(def.moves.iter().map(|(k, v)| (k.clone(), *v)));
            for (bone, v) in &moves {
                match skel.find(bone) {
                    Some(i) => p.pos[i] = Vec3::from(*v),
                    None => eprintln!("pose {name}: unknown bone {bone}"),
                }
            }
            shots.insert(name.clone(), def.shots.iter().filter_map(|n| Kind::parse(n).or_else(|| { eprintln!("pose {name}: unknown shot {n}"); None })).collect::<Vec<_>>());
            let c = def.cam;
            cams.insert(name.clone(), Cam { zoom: c.zoom, x: c.x, y: c.y, roll: 0.0, yaw: c.yaw.to_radians(), pitch: c.pitch.to_radians(), rise: 0.0 });
            if let Some(d) = def.stare {
                stares.insert(name.clone(), d);
            }
            timings.insert(name.clone(), (def.timing.as_deref() == Some("shy"), def.duration));
            settles.insert(name.clone(), def.settle.unwrap_or(DEFAULT_SETTLE));
            if let Some(r) = &def.reaction {
                match Reaction::parse(r) {
                    Some(r) => {
                        reactions.insert(name.clone(), r);
                    }
                    None => eprintln!("pose {name}: unknown reaction {r}"),
                }
            }
            if let Some(f) = def.fidget {
                fidgets.insert(name.clone(), f);
            }
            if !def.accent.is_empty() {
                let mut a = vec![0.0; morphs.len()];
                for (morph, w) in &def.accent {
                    match morphs.iter().position(|m| m.name == *morph) {
                        Some(i) => a[i] = *w,
                        None => eprintln!("pose {name}: unknown morph {morph}"),
                    }
                }
                accents.insert(name.clone(), (a, def.accent_secs.unwrap_or(0.9)));
            }
            faces.insert(name.clone(), f);
            for (bone, deg) in &bones {
                match skel.find(bone) {
                    Some(i) => {
                        let k = if CORE.contains(&bone.as_str()) { cfg.intensity } else { 1.0 };
                        // past this the arm pushes into the body and gets thrown outwards
                        let z = match bone.as_str() {
                            "左腕" => (deg[2] - cfg.arm_down).max(-ARM_LIMIT.max(-deg[2])),
                            "右腕" => (deg[2] + cfg.arm_down).min(ARM_LIMIT.max(deg[2])),
                            _ => deg[2],
                        };
                        p.rot[i] = euler([deg[0] * k, deg[1] * k, z]);
                    }
                    None => eprintln!("pose {name}: unknown bone {bone}"),
                }
            }
            poses.insert(name.clone(), p);
        }
        let rest = Pose::new(n);
        let to = cfg.default.names().first().and_then(|n| poses.get(n)).cloned().unwrap_or_else(|| rest.clone());
        let phys = crate::phys::Phys::new(&skel, &cfg.groups);
        let first = cfg.default.names().first();
        let face = first.and_then(|n| faces.get(n)).cloned().unwrap_or_else(|| vec![0.0; morphs.len()]);
        let now = Instant::now();
        let ago = now - std::time::Duration::from_secs(60);
        Self {
            root: skel.find("全ての親"),
            blink: morphs.iter().position(|m| m.name == "まばたき"),
            micro: ["口角上げ", "困る", "瞳大"].map(|n| morphs.iter().position(|m| m.name == n)),
            accents,
            accent: (Vec::new(), 1.0),
            faces,
            morphs: morphs.iter().map(|m| m.name.clone()).collect(),
            face_from: face.clone(),
            face_to: face,
            face_start: ago,
            spine: skel.find("上半身"),
            spine2: skel.find("上半身2"),
            hips: skel.find("下半身"),
            head: skel.find("頭"),
            center: skel.find("センター"),
            arm_l: skel.find("左腕"),
            arm_r: skel.find("右腕"),
            eyes: skel.find("両目"),
            neck: skel.find("首"),
            look: Cell::new(cfg.look),
            look_target: Cell::new([0.0; 2]),
            stares,
            stare_until: Cell::new(None),
            look_cur: Cell::new([0.0; 4]),
            look_at: Cell::new(now),
            spin: Cell::new((ago, 0.0)),
            cams,
            cam_goal: Cell::new(Cam::default()),
            cam_cur: Cell::new(Cam::default()),
            cam_vel: Cell::new([0.0; 5]),
            cam_at: Cell::new(ago),
            cam_busy: Cell::new(false),
            fixed_cam: false,
            still: false,
            shots,
            shot: Cell::new(None),
            shot_prev: Cell::new((ago, [0.0; 7])),
            shot_end: Cell::new(ago),
            cam_cfg: cfg.camera.clone(),
            marks: [skel.find("頭"), skel.find("左手首"), skel.find("右手首"), skel.find("左腕"), skel.find("右腕")],
            points: Cell::new([Vec3::ZERO; 5]),
            last_shot: Cell::new(None),
            delay: (0..n).map(|i| bone_delay(skel.name(i), false)).collect(),
            delay_shy: (0..n).map(|i| bone_delay(skel.name(i), true)).collect(),
            timings,
            slow: Cell::new(false),
            settles,
            settle: Cell::new(DEFAULT_SETTLE),
            reactions,
            reaction: None,
            react_at: ago,
            fidgets,
            fidget: 0.0,
            side: 1.0,
            shoulder_l: skel.find("左肩"),
            shoulder_r: skel.find("右肩"),
            spin_diag: Cell::new(0.78),
            hold: Cell::new((ago, [0.0; 3])),
            seed: Cell::new(0x9e3779b9 ^ (ago.elapsed().as_nanos() as u32)),
            phys: RefCell::new(phys),
            legs: crate::legs::Legs::new(&skel),
            body: crate::body::Body::new(&skel, cfg.body_width),
            phys_cfg: Cell::new(cfg.physics),
            phys_at: Cell::new(now),
            skel,
            poses,
            from: to.clone(),
            to,
            start: ago,
            kick: ago,
            duration: Cell::new(cfg.transition),
            transition: cfg.transition,
            t0: now,
        }
    }

    pub fn go(&mut self, name: &str, cur: &Pose) {
        let (slow, dur) = self.timings.get(name).copied().unwrap_or((false, None));
        self.stare_until.set(self.stares.get(name).map(|d| Instant::now() + std::time::Duration::from_secs_f32(*d)));
        self.slow.set(slow);
        self.go_for(name, cur, dur.unwrap_or(self.transition));
        self.slow.set(slow);
    }

    pub fn go_for(&mut self, name: &str, cur: &Pose, secs: f32) {
        let Some(target) = self.poses.get(name) else {
            eprintln!("no pose named {name}");
            return;
        };
        self.duration.set(secs);
        self.slow.set(self.timings.get(name).is_some_and(|t| t.0));
        self.from = cur.clone();
        self.to = target.clone();
        self.face_from = self.face_at(Instant::now());
        self.accent = self.accents.get(name).cloned().unwrap_or((Vec::new(), 1.0));
        if let Some(f) = self.faces.get(name) {
            self.face_to = f.clone();
        }
        let now = Instant::now();
        self.start = now;
        self.kick = now;
        self.face_start = now;
        self.react_at = now;
        self.settle.set(self.settles.get(name).copied().unwrap_or(DEFAULT_SETTLE));
        self.reaction = self.reactions.get(name).copied();
        self.fidget = self.fidgets.get(name).copied().unwrap_or(0.0);
        self.side = if self.rand() < 0.5 { -1.0 } else { 1.0 };
        self.cam_goal.set(self.cams.get(name).copied().unwrap_or_default());
    }

    // everything of an act except its pose, which has to be current already; the next pose change undoes it
    pub fn act(&mut self, a: &Act, pose: &str) {
        let now = Instant::now();
        if let Some(face) = &a.face {
            self.face_from = self.face_at(now);
            self.face_start = now;
            if let Some(f) = self.faces.get(pose) {
                self.face_to.clone_from(f);
            }
            for (name, w) in face {
                if let Some(i) = self.morphs.iter().position(|m| m == name) {
                    self.face_to[i] = *w;
                }
            }
        }
        if let Some(r) = a.reaction.as_deref().and_then(Reaction::parse) {
            self.reaction = Some(r);
            self.react_at = now;
        }
        if a.spin {
            self.spin(1.0);
        }
        if let Some(f) = &a.cam {
            let mut c = self.cam_goal.get();
            c.zoom = f.zoom.unwrap_or(c.zoom);
            c.x = f.x.unwrap_or(c.x);
            c.y = f.y.unwrap_or(c.y);
            c.yaw = f.yaw.map_or(c.yaw, f32::to_radians);
            c.pitch = f.pitch.map_or(c.pitch, f32::to_radians);
            self.cam_goal.set(c);
            // the random framing of the last pose change would shift the one asked for
            self.hold.set((now, [0.0; 3]));
        }
        if let Some(s) = &a.shot {
            self.play(s);
        }
        if let Some([x, y]) = a.look {
            self.stare_until.set(None);
            self.look_at(x, y);
        }
    }

    pub fn pose(&self, now: Instant) -> Pose {
        let t = (now - self.start).as_secs_f32();
        let mut out = self.from.clone();
        for i in 0..out.rot.len() {
            let delay = if self.slow.get() { self.delay_shy[i] } else { self.delay[i] };
            let e = smoother((t - delay) / self.duration.get());
            if self.from.rot[i] != self.to.rot[i] {
                out.rot[i] = self.from.rot[i].slerp(self.to.rot[i], e);
            }
            if self.from.pos[i] != self.to.pos[i] {
                out.pos[i] = self.from.pos[i].lerp(self.to.pos[i], e);
            }
        }
        out
    }

    // the face is set before the head has turned, so the reaction reads first and the body follows
    fn face_at(&self, now: Instant) -> Vec<f32> {
        let lead = (self.duration.get() * 0.5).clamp(0.22, 0.4);
        let p = ((now - self.face_start).as_secs_f32() / lead).clamp(0.0, 1.0);
        let e = 1.0 - (1.0 - p).powi(3);
        self.face_from.iter().zip(&self.face_to).map(|(a, b)| a + (b - a) * e).collect()
    }

    // body reaction as the pose starts and restless movement while it holds, added over the eased pose;
    // r is the time since the reaction started, k since the pose started, t since launch.
    // Returns how far the feet leave the floor.
    fn react(&self, pose: &mut Pose, r: f32, k: f32, t: f32) -> f32 {
        let add = |pose: &mut Pose, bone: Option<usize>, d: [f32; 3]| {
            if let Some(i) = bone {
                pose.rot[i] *= euler(d);
            }
        };
        let shrug = |pose: &mut Pose, deg: f32| {
            add(pose, self.shoulder_l, [0.0, 0.0, deg]);
            add(pose, self.shoulder_r, [0.0, 0.0, -deg]);
        };
        let mut lift = 0.0;
        match self.reaction {
            Some(Reaction::Flinch) => {
                let e = jolt(r, 0.1, 0.7);
                shrug(pose, 18.0 * e);
                add(pose, self.spine, [-8.0 * e, 0.0, 0.0]);
                add(pose, self.spine2, [-4.0 * e, 0.0, 0.0]);
                add(pose, self.neck, [4.0 * e, 0.0, 0.0]);
                add(pose, self.head, [8.0 * e, 0.0, 0.0]);
                add(pose, self.arm_l, [10.0 * e, 0.0, 26.0 * e]);
                add(pose, self.arm_r, [10.0 * e, 0.0, -26.0 * e]);
                if let Some(i) = self.center {
                    pose.pos[i].y += 0.2 * e;
                }
            }
            Some(Reaction::Shrink) => {
                let e = jolt(r, 0.2, 1.4);
                shrug(pose, 10.0 * e);
                add(pose, self.spine, [5.0 * e, 0.0, 0.0]);
                add(pose, self.neck, [-3.0 * e, 4.0 * self.side * e, 0.0]);
                add(pose, self.head, [-6.0 * e, 8.0 * self.side * e, 3.0 * self.side * e]);
                if let Some(i) = self.center {
                    pose.pos[i].y -= 0.12 * e;
                }
            }
            Some(Reaction::Bounce) => {
                // a quick dip, then two hops with the second smaller
                let dip = (PI_F * (r / 0.15).min(1.0)).sin();
                let h = r - 0.12;
                let hop = if (0.0..0.8).contains(&h) { (PI_F * h / 0.4).sin().abs() * (1.0 - h / 0.8) } else { 0.0 };
                shrug(pose, 7.0 * hop);
                add(pose, self.head, [0.0, 0.0, 5.0 * (PI_F * h.max(0.0) / 0.4).sin() * (1.0 - (h.max(0.0) / 0.8).min(1.0))]);
                if let Some(i) = self.center {
                    pose.pos[i].y += 0.6 * hop - 0.35 * dip;
                }
                lift = 0.45 * hop;
            }
            None => {}
        }
        if self.fidget > 0.0 {
            // starts once the pose has landed
            let f = self.fidget * smoother((k - self.duration.get() * 1.2) / 1.0);
            if f > 0.0 {
                let sway = (t * TAU / 2.6).sin();
                add(pose, self.spine, [0.0, 0.0, 2.5 * sway * f]);
                add(pose, self.hips, [0.0, 0.0, -1.5 * sway * f]);
                // a shrug now and then rather than all the time
                shrug(pose, 5.0 * (t * TAU / 5.0).sin().max(0.0).powi(6) * f);
                // a glance to the side and back
                add(pose, self.head, [0.0, 7.0 * self.side * (t * TAU / 7.0).sin().max(0.0).powi(3) * f, 0.0]);
            }
        }
        lift
    }

    // morph weights for this frame, with an occasional blink on top
    pub fn weights(&self, now: Instant) -> Vec<f32> {
        let mut w = self.face_at(now);
        if w.is_empty() {
            return w;
        }
        let since = (now - self.start).as_secs_f32();
        let (acc, secs) = &self.accent;
        if !acc.is_empty() {
            // up fast, then slowly into the normal face
            let env = if since < 0.12 { since / 0.12 } else { 1.0 - smoother((since - 0.12) / secs) };
            for (x, a) in w.iter_mut().zip(acc) {
                *x = (*x + a * env).min(1.0);
            }
        }
        // the face never sits perfectly still
        let t = (now - self.t0).as_secs_f32();
        let drift = [0.07 * (t * TAU / 9.0).sin(), 0.05 * (t * TAU / 13.0 + 1.0).sin().max(0.0), 0.06 * (t * TAU / 11.0 + 2.0).sin().max(0.0)];
        for (m, d) in self.micro.iter().zip(drift) {
            if let Some(i) = m {
                w[*i] = (w[*i] + d).clamp(0.0, 1.0);
            }
        }
        if let Some(i) = self.blink {
            w[i] = w[i].max(self.blink_at(now));
        }
        w
    }

    // blinks at uneven gaps, sometimes twice, and always one as the pose changes
    fn blink_at(&self, now: Instant) -> f32 {
        let lid = |x: f32| if (0.0..1.0).contains(&x) { 1.0 - (2.0 * x - 1.0).abs() } else { 0.0 };
        let since = (now - self.start).as_secs_f32();
        let mut b = lid((since - 0.45) / 0.17);
        let t = (now - self.t0).as_secs_f32();
        let slot = (t / 3.2).floor();
        let h = |k: f32| ((slot * 12.9898 + k * 78.233).sin() * 43758.547).fract().abs();
        if h(1.0) > 0.18 {
            let at = 0.3 + 2.4 * h(2.0);
            let x = t - slot * 3.2 - at;
            b = b.max(lid(x / 0.17));
            if h(3.0) < 0.22 {
                b = b.max(lid((x - 0.27) / 0.17));
            }
        }
        b
    }

    // returns true while something is moving fast enough to need a high frame rate
    pub fn update(&self, now: Instant, out: &mut Vec<Mat4>) -> bool {
        let mut pose = self.pose(now);
        let t = (now - self.t0).as_secs_f32();
        let k = (now - self.kick).as_secs_f32();

        let add = |pose: &mut Pose, bone: Option<usize>, d: [f32; 3]| {
            if let Some(i) = bone {
                pose.rot[i] *= euler(d);
            }
        };

        // slow breathing and drift
        let breath = (t * TAU / 4.2).sin();
        add(&mut pose, self.spine, [0.6 * breath, 0.0, 0.0]);
        add(&mut pose, self.spine2, [0.4 * (t * TAU / 4.2 + 0.5).sin(), 0.0, 0.0]);
        add(&mut pose, self.head, [0.5 * (t * TAU / 5.3).sin(), 1.2 * (t * TAU / 7.0).sin(), 0.0]);
        let sway = 0.8 * (t * TAU / 4.2 + 1.0).sin();
        add(&mut pose, self.arm_l, [0.0, 0.0, sway]);
        add(&mut pose, self.arm_r, [0.0, 0.0, -sway]);

        // weight slowly moves from one leg to the other, the feet stay put
        let ws = (t * TAU / 6.5).sin();
        add(&mut pose, self.hips, [0.0, 0.0, 2.4 * ws]);
        add(&mut pose, self.spine, [0.0, 2.0 * (t * TAU / 9.0).sin(), -1.8 * ws]);
        add(&mut pose, self.spine2, [0.0, 0.0, -0.9 * ws]);
        add(&mut pose, self.head, [0.0, 0.0, 1.0 * ws]);
        if let Some(i) = self.center {
            pose.pos[i].x += 0.17 * ws;
        }

        // one soft nod as the new pose lands, no oscillation
        let kb = k / 0.4;
        let nod = kb * (1.0 - kb).exp();
        let st = self.settle.get();
        add(&mut pose, self.head, [st[0] * nod, 0.0, st[1] * nod]);
        add(&mut pose, self.spine, [st[2] * nod, 0.0, 0.0]);
        let r = (now - self.react_at).as_secs_f32();
        let lift = self.react(&mut pose, r, k, t);
        // a small wind-up and dip, one full turn, then the pose settles; the head leads the body
        let (since, dir) = self.spin.get();
        let sk = (now - since).as_secs_f32();
        let sp = sk / SPIN_LEN;
        let mut flare = 0.0;
        if (0.0..1.0).contains(&sp) {
            let u = ((sp - 0.15) / 0.85).clamp(0.0, 1.0);
            // a few degrees past the front and back, like a skater stopping
            let over = smoother((sp - 0.85) / 0.08) * (1.0 - smoother((sp - 0.93) / 0.07));
            let wind = (std::f32::consts::PI * (sp / 0.3).min(1.0)).sin();
            let speed = 16.0 * u * u * (1.0 - u) * (1.0 - u);
            flare = speed;
            if let Some(i) = self.root {
                pose.rot[i] *= Quat::from_rotation_y(dir * (TAU * smoother(u) - 0.35 * wind + 0.07 * over));
            }
            add(&mut pose, self.head, [0.0, dir * 18.0 * speed, 0.0]);
            add(&mut pose, self.spine, [0.0, 0.0, -dir * 3.0 * speed]);
            add(&mut pose, self.arm_l, [0.0, 0.0, 12.0 * speed]);
            add(&mut pose, self.arm_r, [0.0, 0.0, -12.0 * speed]);
            if let Some(i) = self.center {
                pose.pos[i].y -= 0.35 * wind;
            }
        }
        self.apply_look(&mut pose, now);
        let mut g = Vec::new();
        self.body.resolve(&self.skel, &mut pose, &mut g);
        self.legs.solve(&self.skel, &mut pose, lift, &mut g);

        let dt = (now - self.phys_at.replace(now)).as_secs_f32();
        self.phys.borrow_mut().step(&self.skel, &mut pose, dt, &self.phys_cfg.get(), flare);

        self.skel.globals(&pose, &mut g);
        let mut pts = [Vec3::ZERO; 5];
        for (p, m) in pts.iter_mut().zip(&self.marks) {
            if let Some(i) = m {
                *p = g[*i].transform_point3(Vec3::ZERO);
            }
        }
        // the head bone is at the neck, the face is a little above
        pts[0].y += 0.7;
        self.points.set(pts);
        self.skel.skin(&g, out);
        // only a pose change needs the full frame rate; blinking, looking around and swaying hair look fine slower
        (now - self.start).as_secs_f32() < self.duration.get() * 1.2 + 0.5 || k < KICK_LEN || r < KICK_LEN || (now - self.face_start).as_secs_f32() < 0.5 || sk < SPIN_LEN + 0.5 || self.cam_busy.get() || now < self.shot_end.get()
    }

    // head, wrists and shoulders in model space, as of the last frame
    pub fn points(&self) -> [Vec3; 5] {
        self.points.get()
    }

    pub fn pose_names(&self) -> Vec<String> {
        let mut v: Vec<String> = self.poses.keys().cloned().collect();
        v.sort();
        v
    }

    // swaps in the poses of another one; gaze, camera and cloth go on undisturbed
    pub fn take_poses(&mut self, other: Anim) {
        self.poses = other.poses;
        self.faces = other.faces;
        self.accents = other.accents;
        self.cams = other.cams;
        self.shots = other.shots;
        self.settles = other.settles;
        self.timings = other.timings;
        self.stares = other.stares;
        self.reactions = other.reactions;
        self.fidgets = other.fidgets;
    }

    pub fn set_look_limits(&self, l: crate::config::Look) {
        self.look.set(l);
    }

    // strength, phase and direction of the streaks that circle her during the turn
    pub fn wind(&self, now: Instant) -> [f32; 3] {
        let (since, dir) = self.spin.get();
        let sk = (now - since).as_secs_f32();
        let sp = sk / SPIN_LEN;
        if !(0.1..1.0).contains(&sp) {
            return [0.0; 3];
        }
        let u = ((sp - 0.15) / 0.85).clamp(0.0, 1.0);
        let speed = 16.0 * u * u * (1.0 - u) * (1.0 - u);
        [speed.sqrt().min(1.0), dir * TAU * smoother(u) * 1.6, dir]
    }

    pub fn reseed(&self, seed: u32) {
        // xorshift never leaves zero
        self.seed.set(seed.max(1));
    }

    fn rand(&self) -> f32 {
        let mut x = self.seed.get();
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.seed.set(x);
        (x >> 8) as f32 / (1u32 << 24) as f32
    }

    fn shot_offset(&self, now: Instant) -> [f32; 7] {
        let mut o = [0.0; 7];
        if let Some((t, kind, d)) = self.shot.get() {
            let p = (now - t).as_secs_f32() / kind.len();
            if p < 1.0 {
                o = kind.off(p.max(0.0), d);
                for v in &mut o {
                    *v *= self.cam_cfg.strength;
                }
            }
        }
        // an earlier move that was cut off fades out instead of jumping
        let (at, prev) = self.shot_prev.get();
        let f = 1.0 - sm_fade((now - at).as_secs_f32() / 0.7);
        if f > 0.0 {
            for i in 0..7 {
                o[i] += prev[i] * f;
            }
        }
        o
    }

    fn start_shot(&self, kind: Kind, now: Instant) {
        if self.still {
            return;
        }
        let prev = self.shot_offset(now);
        self.shot_prev.set((now, prev));
        let d = if self.rand() < 0.5 { -1.0 } else { 1.0 };
        self.shot.set(Some((now, kind, d)));
        self.shot_end.set(now + std::time::Duration::from_secs_f32(kind.len() + 0.7));
    }

    // every pose change also settles on a slightly different camera position, kept until the next one
    fn reframe(&self, pose: &str, now: Instant) {
        if self.cam_cfg.keep <= 0.0 || self.cams.get(pose).is_some_and(|c| c.pitch.abs() > 0.2) {
            return;
        }
        let side = if self.rand() < 0.5 { -1.0 } else { 1.0 };
        let yaw = side * (0.09 + 0.17 * self.rand());
        let pitch = -0.05 + 0.14 * self.rand();
        let zoom = -0.02 + 0.06 * self.rand();
        let keep = std::time::Duration::from_secs_f32(self.cam_cfg.keep);
        self.hold.set((now + keep, [yaw, pitch, zoom]));
    }

    pub fn play(&self, name: &str) {
        if let Some(k) = Kind::parse(name) {
            self.start_shot(k, Instant::now());
        }
    }

    // a pose change sometimes gets one of the camera moves written for that pose
    pub fn cue(&self, pose: &str) {
        let now = Instant::now();
        let c = &self.cam_cfg;
        if !c.enabled {
            return;
        }
        self.reframe(pose, now);
        if now < self.shot_end.get() || self.rand() > c.chance {
            return;
        }
        let Some(list) = self.shots.get(pose).filter(|l| !l.is_empty()) else { return };
        let mut i = (self.rand() * list.len() as f32) as usize % list.len();
        // never the same move twice in a row
        if list.len() > 1 && Some(list[i]) == self.last_shot.get() {
            i = (i + 1) % list.len();
        }
        self.last_shot.set(Some(list[i]));
        self.start_shot(list[i], now);
    }

    // angle, progress and intensity of the diagonal speed lines
    pub fn slash(&self, now: Instant) -> [f32; 3] {
        let (since, _) = self.spin.get();
        let sp = (now - since).as_secs_f32() / SPIN_LEN;
        if !(0.0..1.0).contains(&sp) {
            return [0.0; 3];
        }
        let b = (PI_F * sp).sin();
        [self.spin_diag.get(), sm_fade(sp), b * b]
    }

    pub fn spin(&self, dir: f32) {
        let now = Instant::now();
        let dir = if dir < 0.0 { -1.0 } else { 1.0 };
        self.spin.set((now, dir));
        let quad = (self.rand() * 4.0) as usize % 4;
        self.spin_diag.set(std::f32::consts::FRAC_PI_4 * [1.0, 3.0, -1.0, -3.0][quad]);
        // after the big move the camera may stay up in a corner for a while
        if self.cam_cfg.hold > 0.0 {
            let side = if self.rand() < 0.5 { -1.0 } else { 1.0 };
            self.hold.set((now + std::time::Duration::from_secs_f32(self.cam_cfg.hold), [side * 0.17, 0.12, 0.03]));
        }
        let c = &self.cam_cfg;
        let list: Vec<Kind> = c.spin.iter().filter_map(|n| Kind::parse(n)).collect();
        if c.enabled && !list.is_empty() {
            self.start_shot(list[(self.rand() * list.len() as f32) as usize % list.len()], now);
            // the counter move has to run against her turn
            if let Some((t, k, _)) = self.shot.get() {
                self.shot.set(Some((t, k, dir)));
            }
        }
    }

    // the camera follows the pose's framing with a critically damped spring, so it never jumps
    // and always settles back on the goal; the turn only adds a temporary offset on top
    pub fn camera(&self, now: Instant) -> Cam {
        if self.fixed_cam {
            self.cam_busy.set(false);
            return Cam::default();
        }
        let dt = (now - self.cam_at.replace(now)).as_secs_f32().clamp(0.0, 0.1);
        let mut g = if self.still { Cam::default() } else { self.cam_goal.get() };
        let (until, h) = self.hold.get();
        if now < until && !self.still {
            g.yaw += h[0];
            g.pitch += h[1];
            g.zoom *= 1.0 + h[2];
        }
        let mut c = self.cam_cur.get();
        let mut v = self.cam_vel.get();
        let w = 2.0 / CAM_SMOOTH;
        let x = w * dt;
        let damp = 1.0 / (1.0 + x + 0.48 * x * x + 0.235 * x * x * x);
        let mut val = [c.zoom, c.x, c.y, c.yaw, c.pitch];
        let goal = [g.zoom, g.x, g.y, g.yaw, g.pitch];
        let mut off = 0.0f32;
        for i in 0..5 {
            let d = val[i] - goal[i];
            let tmp = (v[i] + w * d) * dt;
            v[i] = (v[i] - w * tmp) * damp;
            val[i] = goal[i] + (d + tmp) * damp;
            off = off.max((val[i] - goal[i]).abs() + v[i].abs() * 0.1);
        }
        c = Cam { zoom: val[0], x: val[1], y: val[2], roll: 0.0, yaw: val[3], pitch: val[4], rise: 0.0 };
        self.cam_cur.set(c);
        self.cam_vel.set(v);
        self.cam_busy.set(off > 0.002);

        let o = self.shot_offset(now);
        c.yaw += o[0];
        c.pitch += o[1];
        c.roll += o[2];
        c.x += o[3];
        c.y += o[4];
        c.rise = o[5];
        c.zoom *= o[6].exp();
        let (since, _) = self.spin.get();
        let land = ((now - since).as_secs_f32() - SPIN_LEN) / 0.7;
        if (0.0..1.0).contains(&land) && !self.still {
            c.zoom *= 1.0 + 0.05 * (PI_F * sm_fade(land)).sin();
        }
        c
    }

    // x and y are -1..1, positive to the right and downwards
    pub fn look_at(&self, x: f32, y: f32) {
        self.look_target.set([x.clamp(-1.0, 1.0), y.clamp(-1.0, 1.0)]);
    }

    fn apply_look(&self, pose: &mut Pose, now: Instant) -> bool {
        let l = self.look.get();
        if !l.enabled {
            return false;
        }
        let dt = (now - self.look_at.replace(now)).as_secs_f32().clamp(0.0, 0.25);
        let staring = self.stare_until.get().is_some_and(|u| now < u);
        let t = if staring { [0.0, 0.0] } else { self.look_target.get() };
        let mut c = self.look_cur.get();
        let ke = 1.0 - (-l.eye_speed * dt).exp();
        let kh = 1.0 - (-l.head_speed * dt).exp();
        for i in 0..2 {
            c[i] += (t[i] - c[i]) * ke;
            c[2 + i] += (t[i] - c[2 + i]) * kh;
        }
        self.look_cur.set(c);

        // pitch is negative when nodding down
        let rot = |p: &mut Pose, bone: Option<usize>, lim: [f32; 2], x: f32, y: f32| {
            if let Some(i) = bone {
                p.rot[i] *= euler([-y * lim[1], -x * lim[0], 0.0]);
            }
        };
        rot(pose, self.eyes, l.eye, c[0], c[1]);
        rot(pose, self.head, l.head, c[2], c[3]);
        rot(pose, self.neck, l.neck, c[2], c[3]);
        (0..2).any(|i| (t[i] - c[i]).abs() > 0.004 || (t[i] - c[2 + i]).abs() > 0.004)
    }

    pub fn current(&self, now: Instant) -> Pose {
        self.pose(now)
    }

    pub fn has_pose(&self, name: &str) -> bool {
        self.poses.contains_key(name)
    }

}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn anim() -> Anim {
        let cfg: Config = toml::from_str(
            r#"
            model = ""
            default = "idle"
            [poses.idle.face]
            "smile" = 0.3
            [poses.think.face]
            "frown" = 0.5
            [poses.think.cam]
            zoom = 1.1
            yaw = 20
            "#,
        )
        .unwrap();
        let bone = pmx::Bone { name: "頭".into(), pos: [0.0; 3], parent: -1, layer: 0, flags: 0, inherit: None, ik: None };
        let morphs = ["smile", "frown"].map(|n| pmx::Morph { name: n.into(), kind: pmx::MorphKind::Vertex(Vec::new()) });
        Anim::new(&[bone], &morphs, &cfg)
    }

    fn go(a: &mut Anim, name: &str) {
        let cur = a.current(Instant::now());
        a.go(name, &cur);
    }

    #[test]
    fn act_face_lies_over_the_pose_until_the_next_one() {
        let mut a = anim();
        let later = || Instant::now() + Duration::from_secs(5);
        a.act(&serde_json::from_str(r#"{"face":{"frown":0.8}}"#).unwrap(), "idle");
        assert_eq!(a.face_at(a.face_start), [0.3, 0.0]);
        assert_eq!(a.face_at(later()), [0.3, 0.8]);
        go(&mut a, "idle");
        assert_eq!(a.face_at(later()), [0.3, 0.0]);
    }

    #[test]
    fn act_cam_keeps_what_it_leaves_out() {
        let mut a = anim();
        go(&mut a, "think");
        a.act(&serde_json::from_str(r#"{"cam":{"zoom":1.5}}"#).unwrap(), "think");
        let c = a.cam_goal.get();
        assert_eq!((c.zoom, c.yaw), (1.5, 20f32.to_radians()));
        a.act(&serde_json::from_str(r#"{"cam":{"yaw":30}}"#).unwrap(), "think");
        let c = a.cam_goal.get();
        assert_eq!((c.zoom, c.yaw), (1.5, 30f32.to_radians()));
        go(&mut a, "idle");
        assert_eq!(a.cam_goal.get().zoom, 1.0);
    }

    #[test]
    fn the_camera_rests_while_still() {
        let mut a = anim();
        a.still = true;
        go(&mut a, "think");
        a.cue("think");
        a.act(&serde_json::from_str(r#"{"shot":"orbit","spin":true,"cam":{"zoom":2}}"#).unwrap(), "think");
        for i in 0..90 {
            let c = a.camera(Instant::now() + Duration::from_millis(i * 33));
            assert_eq!([c.zoom, c.x, c.y, c.roll, c.yaw, c.pitch, c.rise], [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        }
        a.still = false;
        a.camera(Instant::now() + Duration::from_secs(4));
        assert!(a.camera(Instant::now() + Duration::from_secs(5)).zoom > 1.0);
    }

    #[test]
    fn new_poses_leave_the_gaze_alone() {
        let mut a = anim();
        a.look_at(0.5, 0.2);
        let mut b = anim();
        b.poses.remove("think");
        b.faces.insert("idle".into(), vec![0.9, 0.0]);
        a.take_poses(b);
        assert!(!a.has_pose("think"));
        assert_eq!(a.look_target.get(), [0.5, 0.2]);
        go(&mut a, "idle");
        assert_eq!(a.face_at(Instant::now() + Duration::from_secs(5)), [0.9, 0.0]);
    }

    #[test]
    fn act_reaction_runs_without_a_pose_change() {
        let mut a = anim();
        a.act(&serde_json::from_str(r#"{"reaction":"flinch"}"#).unwrap(), "idle");
        assert!(a.update(Instant::now(), &mut Vec::new()));
        assert!(!a.update(Instant::now() + Duration::from_secs(10), &mut Vec::new()));
        go(&mut a, "idle");
        assert!(a.reaction.is_none());
    }
}
