use std::sync::{Arc, PoisonError, RwLock};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;

use anyhow::Result;
use smithay_client_toolkit::reexports::calloop::channel::Sender;
use zbus::fdo;

use crate::act::{Act, Catalog};

pub struct Focus {
    pub class: String,
    pub title: String,
    pub fullscreen: bool,
}

pub enum Event {
    Focus(Focus),
    // fractions of the whole screen area, from the top left
    Cursor(f32, f32),
    Desktop { index: i32, from: i32, count: i32, name: String },
    // visible windows on the current desktop: class and rectangle in screen fractions
    Windows(Vec<(String, [f32; 4])>),
    Act(Act),
    Release,
    Reload,
}

const SCRIPT: &str = include_str!("../kwin/focus.qml");
const SCRIPT_NAME: &str = "holy-focus";

const NAME: &str = "org.holy.Wallpaper";
const PATH: &str = "/org/holy/Wallpaper";

// what the render loop lets others know
pub struct Shared {
    // changes when the poses are read again
    pub catalog: RwLock<Catalog>,
    // a pose is pinned in the settings app
    pub held: AtomicBool,
    pub acting: AtomicBool,
    pub fullscreen: AtomicBool,
    // unix time of the last sign of someone at the desk
    pub input: AtomicU64,
}

pub fn unix_now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

struct Service {
    tx: Sender<Event>,
    shared: Arc<Shared>,
}

impl Shared {
    pub fn new(catalog: Catalog) -> Self {
        Shared {
            catalog: RwLock::new(catalog),
            held: AtomicBool::new(false),
            acting: AtomicBool::new(false),
            fullscreen: AtomicBool::new(false),
            input: AtomicU64::new(unix_now()),
        }
    }
}

impl Service {
    fn catalog(&self) -> Catalog {
        self.shared.catalog.read().unwrap_or_else(PoisonError::into_inner).clone()
    }
}

#[zbus::interface(name = "org.holy.Wallpaper")]
impl Service {
    fn focus(&self, class: String, title: String, fullscreen: bool) {
        let _ = self.tx.send(Event::Focus(Focus { class, title, fullscreen }));
    }

    // the script sends numbers as strings, DBusCall picks the wire type on its own otherwise
    fn cursor(&self, x: String, y: String) {
        if let (Ok(x), Ok(y)) = (x.parse::<f32>(), y.parse::<f32>()) {
            let _ = self.tx.send(Event::Cursor(x / 1000.0, y / 1000.0));
        }
    }

    // "class|x,y,w,h" per window joined by newlines, numbers in thousandths of the screen
    fn windows(&self, list: String) {
        let parse = |line: &str| {
            let (class, rect) = line.split_once('|')?;
            let v: Vec<f32> = rect.split(',').filter_map(|n| n.parse::<f32>().ok()).map(|n| n / 1000.0).collect();
            let [x, y, w, h] = v[..] else { return None };
            Some((class.to_string(), [x, y, x + w, y + h]))
        };
        let _ = self.tx.send(Event::Windows(list.lines().filter_map(parse).collect()));
    }

    fn desktop(&self, index: String, from: String, count: String, name: String) {
        let n = |s: &str| s.parse().unwrap_or(0);
        let _ = self.tx.send(Event::Desktop { index: n(&index), from: n(&from), count: n(&count), name });
    }

    // reads the poses again without a restart
    fn reload(&self) {
        let _ = self.tx.send(Event::Reload);
    }

    fn act(&self, json: String) -> fdo::Result<()> {
        let a = Act::parse(&json, &self.catalog()).map_err(|e| fdo::Error::InvalidArgs(e.to_string()))?;
        if self.shared.held.load(Ordering::Relaxed) {
            return Err(fdo::Error::Failed("a pose is held in the settings".into()));
        }
        self.tx.send(Event::Act(a)).map_err(|e| fdo::Error::Failed(e.to_string()))
    }

    fn release(&self) {
        let _ = self.tx.send(Event::Release);
    }

    // idle is the seconds since the cursor moved or a window changed
    fn status(&self) -> String {
        let s = &self.shared;
        serde_json::json!({
            "held": s.held.load(Ordering::Relaxed),
            "acting": s.acting.load(Ordering::Relaxed),
            "fullscreen": s.fullscreen.load(Ordering::Relaxed),
            "idle": unix_now().saturating_sub(s.input.load(Ordering::Relaxed)),
        })
        .to_string()
    }

    #[zbus(name = "Catalog")]
    fn names(&self) -> fdo::Result<String> {
        serde_json::to_string(&self.catalog()).map_err(|e| fdo::Error::Failed(e.to_string()))
    }
}

pub fn spawn(tx: Sender<Event>, shared: Arc<Shared>) -> Result<()> {
    let conn = zbus::block_on(
        zbus::connection::Builder::session()
            .name(NAME)
            .serve_at(PATH, Service { tx, shared })
            .build(),
    )?;
    if let Err(e) = zbus::block_on(load_script(&conn)) {
        eprintln!("could not load the KWin focus script: {e}");
    }
    // the connection serves requests on its own threads as long as it lives
    thread::spawn(move || {
        let _conn = conn;
        thread::park();
    });
    Ok(())
}

// sends one command to the running wallpaper and returns its answer, if it has one
pub fn call(method: &str, arg: Option<&str>) -> Result<Option<String>> {
    zbus::block_on(async {
        let conn = zbus::Connection::session().await?;
        let proxy = zbus::Proxy::new(&conn, NAME, PATH, NAME).await?;
        let reply = match arg {
            Some(a) => proxy.call_method(method, &(a,)).await?,
            None => proxy.call_method(method, &()).await?,
        };
        Ok(reply.body().deserialize().ok())
    })
}

// the script lives in the binary and is handed to KWin through a file in the runtime dir
async fn load_script(conn: &zbus::Connection) -> Result<()> {
    let dir = std::env::var_os("XDG_RUNTIME_DIR").map(std::path::PathBuf::from).unwrap_or_else(std::env::temp_dir);
    // KWin caches QML files and directory listings, so every run gets a directory it has not seen
    if let Ok(old) = std::fs::read_dir(&dir) {
        for e in old.flatten() {
            if e.file_name().to_string_lossy().starts_with("holy-wallpaper-kwin-") {
                let _ = std::fs::remove_dir_all(e.path());
            }
        }
    }
    let dir = dir.join(format!("holy-wallpaper-kwin-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let path = dir.join("focus.qml");
    std::fs::write(&path, SCRIPT)?;

    let scripting = zbus::Proxy::new(conn, "org.kde.KWin", "/Scripting", "org.kde.kwin.Scripting").await?;
    let _ = scripting.call_method("unloadScript", &(SCRIPT_NAME,)).await;
    let id: i32 = scripting
        .call_method("loadDeclarativeScript", &(path.to_string_lossy().as_ref(), SCRIPT_NAME))
        .await?
        .body()
        .deserialize()?;
    let script = zbus::Proxy::new(conn, "org.kde.KWin", format!("/Scripting/Script{id}"), "org.kde.kwin.Script").await?;
    script.call_method("run", &()).await?;
    Ok(())
}

pub fn unload() {
    let _ = zbus::block_on(async {
        let conn = zbus::Connection::session().await?;
        let scripting = zbus::Proxy::new(&conn, "org.kde.KWin", "/Scripting", "org.kde.kwin.Scripting").await?;
        scripting.call_method("unloadScript", &(SCRIPT_NAME,)).await?;
        Ok::<_, zbus::Error>(())
    });
}
