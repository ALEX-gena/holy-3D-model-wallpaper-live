use std::path::{Path, PathBuf};
use std::thread::sleep;
use std::time::{Duration, Instant};

use anyhow::{Result, ensure};

const EVERY: Duration = Duration::from_secs(3);

// Shows the model only while a program is open in a terminal, for themes that do without her otherwise.
pub struct Guest {
    name: String,
    pid: u32,
    next: Instant,
}

impl Guest {
    // returns once the program runs; nothing is loaded or drawn until then
    pub fn wait(name: &str) -> Result<Guest> {
        let socket = socket();
        loop {
            if let Some(pid) = find(name) {
                return Ok(Guest { name: name.into(), pid, next: Instant::now() + EVERY });
            }
            // the desktop that started this is gone
            ensure!(socket.as_ref().is_none_or(|s| s.exists()), "compositor closed");
            sleep(EVERY);
        }
    }

    pub fn gone(&mut self, now: Instant) -> bool {
        if now < self.next {
            return false;
        }
        self.next = now + EVERY;
        if runs(self.pid, &self.name) {
            return false;
        }
        match find(&self.name) {
            Some(pid) => {
                self.pid = pid;
                false
            }
            None => true,
        }
    }
}

fn socket() -> Option<PathBuf> {
    let dir = std::env::var_os("XDG_RUNTIME_DIR")?;
    Some(Path::new(&dir).join(std::env::var_os("WAYLAND_DISPLAY")?))
}

fn find(name: &str) -> Option<u32> {
    let dir = std::fs::read_dir("/proc").ok()?;
    dir.flatten().filter_map(|e| e.file_name().to_str()?.parse().ok()).find(|pid| runs(*pid, name))
}

fn runs(pid: u32, name: &str) -> bool {
    std::fs::read(format!("/proc/{pid}/stat")).is_ok_and(|s| matches(&String::from_utf8_lossy(&s), name))
}

// "pid (name) state ppid pgrp session tty ...", and the name may hold spaces and brackets itself
fn matches(stat: &str, name: &str) -> bool {
    let Some((head, rest)) = stat.rsplit_once(") ") else { return false };
    let Some((_, comm)) = head.split_once('(') else { return false };
    let mut f = rest.split(' ');
    let dead = matches!(f.next(), Some("Z" | "X"));
    let tty = f.nth(3).is_some_and(|t| t != "0");
    // the kernel keeps 15 bytes of a name
    comm.as_bytes() == &name.as_bytes()[..name.len().min(15)] && !dead && tty
}

#[cfg(test)]
mod tests {
    use super::matches;

    #[test]
    fn only_live_programs_in_a_terminal_count() {
        assert!(matches("20 (tool) S 1 20 20 34818 20 0", "tool"));
        assert!(!matches("20 (tool) S 1 20 20 0 -1 0", "tool"));
        assert!(!matches("20 (tool) Z 1 20 20 34818 20 0", "tool"));
        assert!(!matches("20 (tools) S 1 20 20 34818 20 0", "tool"));
        assert!(matches("20 (a) (b) S 1 20 20 34818 20 0", "a) (b"));
        assert!(matches("20 (fifteen-letters) S 1 20 20 34818 20 0", "fifteen-letters-and-more"));
        assert!(!matches("", "tool"));
    }
}
