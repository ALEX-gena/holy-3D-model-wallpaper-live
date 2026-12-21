use std::collections::HashMap;

use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

use crate::{anim, pmx, shot};

const DEFAULT_SECS: f32 = 20.0;
const MAX_SECS: f32 = 300.0;

// One direction from outside: whatever is left out stays as it is.
#[derive(Deserialize, Default, Debug)]
#[serde(default, deny_unknown_fields)]
pub struct Act {
    pub pose: Option<String>,
    // morph weights laid over the face of the pose, in place of those of an earlier act
    pub face: Option<HashMap<String, f32>>,
    pub reaction: Option<String>,
    pub shot: Option<String>,
    pub cam: Option<Frame>,
    // -1..1, positive to the right and downwards
    pub look: Option<[f32; 2]>,
    pub spin: bool,
    // a ceiling on the frame rate for secs, whatever else is being shown meanwhile
    pub fps: Option<u32>,
    // after this the wallpaper goes back to reacting to windows
    pub secs: Option<f32>,
}

// replaces parts of the pose's framing, angles in degrees
#[derive(Deserialize, Default, Debug)]
#[serde(default, deny_unknown_fields)]
pub struct Frame {
    pub zoom: Option<f32>,
    pub x: Option<f32>,
    pub y: Option<f32>,
    pub yaw: Option<f32>,
    pub pitch: Option<f32>,
}

// the names an act may use with the loaded model
#[derive(Serialize, Clone)]
pub struct Catalog {
    pub poses: Vec<String>,
    pub faces: Vec<String>,
    pub reactions: Vec<String>,
    pub shots: Vec<String>,
}

impl Catalog {
    pub fn new(poses: Vec<String>, morphs: &[pmx::Morph]) -> Self {
        let own = |l: &[&str]| l.iter().map(|s| s.to_string()).collect();
        Catalog {
            poses,
            faces: morphs.iter().filter(|m| !matches!(m.kind, pmx::MorphKind::Other)).map(|m| m.name.clone()).collect(),
            reactions: own(&anim::Reaction::NAMES),
            shots: own(&shot::Kind::NAMES),
        }
    }
}

fn known(what: &str, name: &str, list: &[String]) -> Result<()> {
    ensure!(list.iter().any(|n| n == name), "unknown {what} {name:?}");
    Ok(())
}

fn limit(v: &mut Option<f32>, lo: f32, hi: f32) {
    *v = v.map(|v| v.clamp(lo, hi));
}

impl Act {
    // names have to exist, numbers are pulled into range
    pub fn parse(text: &str, cat: &Catalog) -> Result<Act> {
        // a struct would also read from an array, by position
        let fields: serde_json::Map<String, serde_json::Value> = serde_json::from_str(text)?;
        ensure!(!fields.is_empty(), "empty act");
        let mut a: Act = serde_json::from_value(fields.into())?;
        if let Some(n) = &a.pose {
            known("pose", n, &cat.poses)?;
        }
        if let Some(n) = &a.reaction {
            known("reaction", n, &cat.reactions)?;
        }
        if let Some(n) = &a.shot {
            known("shot", n, &cat.shots)?;
        }
        for (n, w) in a.face.iter_mut().flatten() {
            known("face", n, &cat.faces)?;
            *w = w.clamp(0.0, 1.0);
        }
        if let Some(c) = &mut a.cam {
            limit(&mut c.zoom, 0.5, 2.5);
            limit(&mut c.x, -0.5, 0.5);
            limit(&mut c.y, -0.5, 0.5);
            limit(&mut c.yaw, -180.0, 180.0);
            limit(&mut c.pitch, -40.0, 40.0);
        }
        a.fps = a.fps.map(|f| f.clamp(1, 60));
        limit(&mut a.secs, 1.0, MAX_SECS);
        Ok(a)
    }

    pub fn secs(&self) -> f32 {
        self.secs.unwrap_or(DEFAULT_SECS)
    }

    // an act that only slows her down must not stop her reacting to windows
    pub fn only_fps(&self) -> bool {
        let shows = self.pose.is_some() || self.face.is_some() || self.reaction.is_some() || self.shot.is_some();
        self.fps.is_some() && !(shows || self.cam.is_some() || self.look.is_some() || self.spin)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cat() -> Catalog {
        let morph = |name: &str, kind| pmx::Morph { name: name.into(), kind };
        Catalog::new(
            vec!["idle".into(), "think".into()],
            &[morph("困る", pmx::MorphKind::Vertex(Vec::new())), morph("material", pmx::MorphKind::Other)],
        )
    }

    #[test]
    fn full_act() {
        let a = Act::parse(
            r#"{"pose":"think","face":{"困る":0.4},"reaction":"bounce","shot":"soft",
                "cam":{"zoom":1.2,"yaw":10},"look":[0.2,0],"spin":true,"secs":30}"#,
            &cat(),
        )
        .unwrap();
        assert_eq!(a.pose.as_deref(), Some("think"));
        assert_eq!(a.face.as_ref().unwrap()["困る"], 0.4);
        let c = a.cam.as_ref().unwrap();
        assert_eq!((c.zoom, c.yaw, c.pitch), (Some(1.2), Some(10.0), None));
        assert!(a.spin);
        assert_eq!(a.secs(), 30.0);
    }

    #[test]
    fn numbers_are_limited() {
        let a = Act::parse(r#"{"face":{"困る":7},"cam":{"zoom":90,"pitch":-1e30},"secs":1e9}"#, &cat()).unwrap();
        assert_eq!(a.face.as_ref().unwrap()["困る"], 1.0);
        assert_eq!(a.cam.as_ref().unwrap().zoom, Some(2.5));
        assert_eq!(a.cam.as_ref().unwrap().pitch, Some(-40.0));
        assert_eq!(a.secs(), MAX_SECS);
        assert_eq!(Act::parse(r#"{"spin":true}"#, &cat()).unwrap().secs(), DEFAULT_SECS);
    }

    #[test]
    fn fps_alone_shows_nothing() {
        let a = Act::parse(r#"{"fps":0,"secs":90}"#, &cat()).unwrap();
        assert_eq!(a.fps, Some(1));
        assert!(a.only_fps());
        assert!(!Act::parse(r#"{"fps":8,"pose":"think"}"#, &cat()).unwrap().only_fps());
        assert!(!Act::parse(r#"{"spin":true}"#, &cat()).unwrap().only_fps());
    }

    #[test]
    fn bad_input_is_refused() {
        for s in [
            "",
            "[]",
            "{}",
            r#"{"pose":"nope"}"#,
            r#"{"face":{"material":1}}"#,
            r#"{"reaction":"explode"}"#,
            r#"{"shot":"nope"}"#,
            r#"{"cam":{"zom":1}}"#,
            r#"{"look":[1]}"#,
            r#"{"command":"ls"}"#,
        ] {
            assert!(Act::parse(s, &cat()).is_err(), "{s}");
        }
    }

    #[test]
    fn listed_names_parse() {
        assert!(shot::Kind::NAMES.iter().all(|n| shot::Kind::parse(n).is_some()));
        assert!(anim::Reaction::NAMES.iter().all(|n| anim::Reaction::parse(n).is_some()));
    }
}
