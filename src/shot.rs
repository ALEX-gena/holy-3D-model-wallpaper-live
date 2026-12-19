use std::f32::consts::{PI, TAU};

// Short camera moves that start and end on the normal framing. Each one returns
// [yaw, pitch, roll, x, y, rise, ln zoom] added to the pose's own framing, d is the side (+1 or -1).
#[derive(Clone, Copy, PartialEq)]
pub enum Kind {
    Arc,
    SCurve,
    High,
    Low,
    Orbit,
    SpiralUp,
    SpiralDown,
    Reveal,
    Face,
    Soft,
    Flash,
    Hands,
    Counter,
    Dolly,
    Truck,
}

fn sm(p: f32) -> f32 {
    let p = p.clamp(0.0, 1.0);
    p * p * p * (p * (p * 6.0 - 15.0) + 10.0)
}

// 0 -> 1 -> 0 with flat ends
fn bump(p: f32) -> f32 {
    (PI * sm(p)).sin()
}

// rises between a and b, holds, falls between c and d
fn window(p: f32, a: f32, b: f32, c: f32, d: f32) -> f32 {
    sm((p - a) / (b - a)) * (1.0 - sm((p - c) / (d - c)))
}

impl Kind {
    pub const NAMES: [&str; 15] = [
        "arc", "s_curve", "high", "low", "orbit", "spiral_up", "spiral_down", "reveal", "face", "soft", "flash", "hands", "counter",
        "dolly", "truck",
    ];

    pub fn parse(s: &str) -> Option<Kind> {
        Some(match s {
            "arc" => Kind::Arc,
            "s_curve" => Kind::SCurve,
            "high" => Kind::High,
            "low" => Kind::Low,
            "orbit" => Kind::Orbit,
            "spiral_up" => Kind::SpiralUp,
            "spiral_down" => Kind::SpiralDown,
            "reveal" => Kind::Reveal,
            "face" => Kind::Face,
            "soft" => Kind::Soft,
            "flash" => Kind::Flash,
            "hands" => Kind::Hands,
            "counter" => Kind::Counter,
            "dolly" => Kind::Dolly,
            "truck" => Kind::Truck,
            _ => return None,
        })
    }

    pub fn len(self) -> f32 {
        match self {
            Kind::Arc => 3.2,
            Kind::SCurve => 3.6,
            Kind::High | Kind::Low => 2.8,
            Kind::Orbit | Kind::SpiralUp | Kind::SpiralDown => 4.0,
            Kind::Reveal => 3.4,
            Kind::Face => 2.6,
            Kind::Soft | Kind::Hands => 3.0,
            Kind::Flash => 2.6,
            Kind::Counter => 2.4,
            Kind::Dolly => 3.4,
            Kind::Truck => 3.2,
        }
    }

    pub fn off(self, p: f32, d: f32) -> [f32; 7] {
        let b = bump(p);
        match self {
            Kind::Arc => [d * 0.4 * b, 0.08 * b, 0.0, 0.0, 0.0, 0.0, 0.04 * b],
            Kind::SCurve => [d * 0.32 * (TAU * sm(p)).sin(), 0.06 * b, 0.0, 0.0, 0.0, 0.0, 0.03 * b],
            Kind::High => [d * 0.2 * b, 0.32 * b, 0.0, 0.0, 0.0, 0.0, 0.06 * b],
            Kind::Low => [d * 0.25 * b, -0.2 * b, 0.0, 0.0, 0.0, -0.02 * b, 0.05 * b],
            Kind::Orbit => {
                let push = window(p, 0.6, 0.8, 0.82, 1.0);
                [d * TAU * sm(p), 0.12 * b, 0.0, 0.0, 0.0, 0.0, -0.04 * b + 0.14 * push]
            }
            Kind::SpiralUp => [d * TAU * sm(p), 0.5 * b, 0.0, 0.0, 0.0, 0.0, 0.05 * b],
            Kind::SpiralDown => [d * TAU * sm(p), -0.22 * b, 0.0, 0.0, 0.0, 0.0, 0.1 * b],
            Kind::Reveal => {
                let e = window(p, 0.0, 0.2, 0.35, 1.0);
                [d * 0.25 * e, 0.05 * e, 0.0, 0.0, 0.0, 0.3 * e, 0.55 * e]
            }
            Kind::Face => {
                let e = window(p, 0.0, 0.25, 0.5, 1.0);
                [d * 0.2 * e, 0.04 * e, 0.0, 0.0, 0.0, 0.46 * e, 0.4 * e]
            }
            Kind::Soft => {
                let e = window(p, 0.0, 0.4, 0.55, 1.0);
                [d * 0.3 * e, 0.12 * e, 0.0, 0.0, 0.0, 0.08 * e, 0.1 * e]
            }
            Kind::Flash => {
                let e = window(p, 0.0, 0.12, 0.3, 1.0);
                [d * 0.6 * e, 0.2 * e, d * 0.04 * e, 0.0, 0.0, 0.0, 0.08 * e]
            }
            Kind::Hands => {
                let e = window(p, 0.0, 0.4, 0.55, 1.0);
                [d * 0.3 * e, 0.05 * e, 0.0, 0.0, 0.0, 0.12 * e, -0.03 * e]
            }
            Kind::Dolly => {
                let e = window(p, 0.0, 0.5, 0.6, 1.0);
                [d * 0.1 * e, 0.03 * e, 0.0, 0.0, 0.0, 0.08 * e, 0.1 * e]
            }
            Kind::Truck => [-d * 0.15 * b, 0.03 * b, 0.0, d * 0.07 * b, 0.0, 0.0, 0.02 * b],
            Kind::Counter => [-d * 0.7 * b, 0.15 * b, -d * 0.04 * b, 0.0, 0.0, 0.0, -0.06 * b],
        }
    }
}
