mod act;
mod anim;
mod body;
mod config;
mod dbus;
mod gfx;
mod guest;
mod legs;
mod phys;
mod shot;
mod pmx;
mod settings;
mod skel;
mod tex;
mod toon;

use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use raw_window_handle::{
    RawDisplayHandle, RawWindowHandle, WaylandDisplayHandle, WaylandWindowHandle,
};
use smithay_client_toolkit::{
    compositor::{CompositorHandler, CompositorState},
    delegate_registry,
    output::{OutputHandler, OutputState},
    reexports::calloop::{EventLoop, LoopHandle, RegistrationToken, channel, timer::{TimeoutAction, Timer}},
    reexports::calloop_wayland_source::WaylandSource,
    reexports::client::{
        Connection, Dispatch, Proxy, QueueHandle,
        globals::registry_queue_init,
        protocol::{wl_output, wl_seat, wl_surface},
    },
    reexports::protocols::wp::{
        fractional_scale::v1::client::{
            wp_fractional_scale_manager_v1::WpFractionalScaleManagerV1,
            wp_fractional_scale_v1::{self, WpFractionalScaleV1},
        },
        viewporter::client::{wp_viewport::WpViewport, wp_viewporter::WpViewporter},
    },
    registry::{ProvidesRegistryState, RegistryState},
    registry_handlers,
    seat::{Capability, SeatHandler, SeatState},
    shell::{
        WaylandSurface,
        xdg::{
            XdgShell,
            window::{Window, WindowConfigure, WindowDecorations, WindowHandler},
        },
        wlr_layer::{
            Anchor, KeyboardInteractivity, Layer, LayerShell, LayerShellHandler, LayerSurface,
            LayerSurfaceConfigure,
        },
    },
};

// kept alive for as long as the app runs
#[allow(dead_code)]
enum Shell {
    Layer(LayerSurface),
    Window(Window),
}

// an act from outside runs until its time is up; windows, desktops and the cursor do not change the pose meanwhile
struct Acting {
    until: Instant,
    look: bool,
}

struct App {
    registry: RegistryState,
    outputs: OutputState,
    seats: SeatState,
    _shell: Shell,
    clear: wgpu::Color,
    gpu: Gpu,
    cfg: config::Config,
    anim: anim::Anim,
    // what the poses are built on, for reading them again
    bones: Vec<pmx::Bone>,
    morphs: Vec<pmx::Morph>,
    head: glam::Vec3,
    desktop_until: Instant,
    watch: Option<settings::Watch>,
    mats: Vec<glam::Mat4>,
    pose_name: String,
    pointer: (f32, f32),
    hover: Option<(usize, Instant, f32, (f32, f32))>,
    touch_at: Instant,
    play_n: i64,
    hold: String,
    shared: Arc<dbus::Shared>,
    acting: Option<Acting>,
    slow: Option<(u32, Instant)>,
    guest: Option<guest::Watch>,
    still_for: Option<guest::Watch>,
    special_at: Instant,
    special_last: String,
    recent: Vec<String>,
    window: Option<(String, String)>,
    seq: std::collections::HashMap<usize, usize>,
    rng: Rng,
    // buffer size in pixels, and the size the compositor asked for in logical units
    size: (u32, u32),
    logical: (u32, u32),
    scale: f64,
    viewport: Option<WpViewport>,
    // kept alive so the compositor keeps sending preferred scales
    _fractional: Option<WpFractionalScaleV1>,
    configured: bool,
    fullscreen: bool,
    // last input of any kind; long quiet periods drop the frame rate
    active_at: Instant,
    cursor_at: Instant,
    windows: Vec<(String, [f32; 4])>,
    // set while the next frame is far off, so input has to wake the loop early
    asleep: bool,
    timer: Option<(LoopHandle<'static, App>, RegistrationToken)>,
    exit: bool,
}

struct Gpu {
    adapter: wgpu::Adapter,
    device: wgpu::Device,
    surface: wgpu::Surface<'static>,
    format: wgpu::TextureFormat,
    renderer: gfx::Renderer,
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("info") => return info(args.get(1).context("usage: info <pmx>")?),
        Some("shot") => {
            let out = args.get(1).context("usage: shot <png> [pose] [seconds]")?;
            let pose = args.get(2).map(String::as_str);
            let secs = args.get(3).and_then(|a| a.parse().ok()).unwrap_or(5.0);
            return shot(out, pose, secs);
        }
        Some("thumb") => {
            let (m, out) = (args.get(1).context("usage: thumb <pmx> <png>")?, args.get(2).context("usage: thumb <pmx> <png>")?);
            // SAFETY: nothing else runs yet
            unsafe { std::env::set_var("HOLY_MODEL", m) };
            return shot(out, None, 1.0);
        }
        Some("settings") => return settings_app(),
        Some("act") => {
            dbus::call("Act", Some(args.get(1).context("usage: act <json>")?))?;
            return Ok(());
        }
        Some("release") => {
            dbus::call("Release", None)?;
            return Ok(());
        }
        Some("reload") => {
            dbus::call("Reload", None)?;
            return Ok(());
        }
        Some("status") => {
            println!("{}", dbus::call("Status", None)?.context("empty answer")?);
            return Ok(());
        }
        Some("catalog") => {
            println!("{}", dbus::call("Catalog", None)?.context("empty answer")?);
            return Ok(());
        }
        Some("bench") => {
            let n = |i: usize, d: u32| args.get(i).and_then(|a| a.parse().ok()).unwrap_or(d);
            return bench(n(1, 2560), n(2, 1600), n(3, 60));
        }
        _ => {}
    }

    // "guest <program> window" waits for the program before it shows anything
    let guest = match args.first().map(String::as_str) {
        Some("guest") => Some(guest::Watch::wait(args.get(1).context("usage: guest <program> [window]")?)?),
        _ => None,
    };
    let mode = args.get(if guest.is_some() { 2 } else { 0 }).map(String::as_str);

    let conn = Connection::connect_to_env().context("no wayland display")?;
    let (globals, queue) = registry_queue_init(&conn)?;
    let qh = queue.handle();

    let compositor = CompositorState::bind(&globals, &qh).context("wl_compositor missing")?;
    let wl_surface = compositor.create_surface(&qh);

    // "window" runs as an ordinary xdg toplevel, which is how the Plasma plugin hosts it
    let window_mode = mode == Some("window");
    let (shell, surface, fractional, viewport, clear) = if window_mode {
        let xdg = XdgShell::bind(&globals, &qh).context("xdg shell missing")?;
        let window = xdg.create_window(wl_surface, WindowDecorations::None, &qh);
        window.set_title("holy-wallpaper");
        window.set_app_id("holy-wallpaper");
        let surface = window.wl_surface().clone();
        window.commit();
        let clear = wgpu::Color { r: 0.0, g: 0.0, b: 0.0, a: 0.0 };
        (Shell::Window(window), surface, None, None, clear)
    } else {
        let layer_shell = LayerShell::bind(&globals, &qh).context("layer shell missing")?;
        let layer = layer_shell.create_layer_surface(
            &qh,
            wl_surface,
            Layer::Background,
            Some("holy-wallpaper"),
            None,
        );
        layer.set_anchor(Anchor::TOP | Anchor::BOTTOM | Anchor::LEFT | Anchor::RIGHT);
        layer.set_exclusive_zone(-1);
        layer.set_keyboard_interactivity(KeyboardInteractivity::None);
        layer.set_size(0, 0);

        // render at the real pixel size instead of letting the compositor stretch a smaller buffer
        let fractional = globals
            .bind::<WpFractionalScaleManagerV1, _, _>(&qh, 1..=1, ())
            .ok()
            .map(|m| m.get_fractional_scale(layer.wl_surface(), &qh, ()));
        let viewport = globals
            .bind::<WpViewporter, _, _>(&qh, 1..=1, ())
            .ok()
            .map(|v| v.get_viewport(layer.wl_surface(), &qh, ()));
        let surface = layer.wl_surface().clone();
        layer.commit();
        let clear = wgpu::Color { r: 0.05, g: 0.08, b: 0.12, a: 1.0 };
        (Shell::Layer(layer), surface, fractional, viewport, clear)
    };

    let cfg = config::Config::load()?;
    let model_path = cfg.model_path();
    let model = pmx::load(&std::fs::read(&model_path)?)?;
    let anim = anim::Anim::new(&model.bones, &model.morphs, &cfg);
    settings::write_poses(&anim.pose_names());
    settings::publish_models(&cfg.model_dirs(), &model_path);
    let gpu = init_gpu(&conn, &surface, &model, model_path.parent().unwrap(), cfg.msaa, &cfg.toon)?;

    let catalog = act::Catalog::new(anim.pose_names(), &model.morphs);
    let shared = Arc::new(dbus::Shared::new(catalog));
    let still_for = cfg.still_for.as_deref().map(guest::Watch::new);
    let mut app = App {
        registry: RegistryState::new(&globals),
        outputs: OutputState::new(&globals, &qh),
        seats: SeatState::new(&globals, &qh),
        _shell: shell,
        clear,
        gpu,
        pose_name: cfg.default.names().first().cloned().unwrap_or_default(),
        pointer: (0.5, 0.5),
        hover: None,
        touch_at: Instant::now() - Duration::from_secs(60),
        play_n: -1,
        hold: String::new(),
        shared: shared.clone(),
        acting: None,
        slow: None,
        guest,
        still_for,
        special_at: Instant::now(),
        special_last: String::new(),
        recent: Vec::new(),
        window: None,
        seq: Default::default(),
        rng: Rng::new(),
        cfg,
        anim,
        desktop_until: Instant::now(),
        watch: settings::Watch::new(),
        head: model.bones.iter().find(|b| b.name == "頭").map(|b| glam::Vec3::from(b.pos)).unwrap_or_default(),
        bones: model.bones,
        // the vertices are on the GPU by now, only the names are still of use
        morphs: model.morphs.into_iter().map(|m| pmx::Morph { name: m.name, kind: if matches!(m.kind, pmx::MorphKind::Other) { m.kind } else { pmx::MorphKind::Group(Vec::new()) } }).collect(),
        mats: Vec::new(),
        size: (0, 0),
        logical: (0, 0),
        scale: 1.0,
        viewport,
        _fractional: fractional,
        configured: false,
        fullscreen: false,
        active_at: Instant::now(),
        cursor_at: Instant::now() - Duration::from_secs(60),
        windows: Vec::new(),
        asleep: false,
        timer: None,
        exit: false,
    };

    let mut event_loop: EventLoop<App> = EventLoop::try_new()?;
    WaylandSource::new(conn.clone(), queue)
        .insert(event_loop.handle())
        .map_err(|e| anyhow::anyhow!("{e}"))?;

    let (tx, rx) = channel::channel();
    event_loop
        .handle()
        .insert_source(rx, |ev, _, app| {
            if let channel::Event::Msg(e) = ev {
                app.event(e);
            }
        })
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    dbus::spawn(tx, shared)?;

    let handle = event_loop.handle();
    app.timer = Some((handle.clone(), schedule(&handle)?));

    let mut res = Ok(());
    while !app.exit {
        if let Err(e) = event_loop.dispatch(None, &mut app) {
            res = Err(e.into());
            break;
        }
    }
    dbus::unload();
    res
}

fn schedule(handle: &LoopHandle<'static, App>) -> Result<RegistrationToken> {
    handle
        .insert_source(Timer::immediate(), |_, _, app| TimeoutAction::ToDuration(app.tick()))
        .map_err(|e| anyhow::anyhow!("{e}"))
}

// the settings window is a Qt Quick app, started through the qml6 runner
fn settings_app() -> Result<()> {
    let data = std::env::var_os("XDG_DATA_HOME")
        .map(std::path::PathBuf::from)
        .or_else(|| Some(std::path::PathBuf::from(std::env::var_os("HOME")?).join(".local/share")))
        .context("no data directory")?;
    let page = data.join("holy-wallpaper/settings/main.qml");
    anyhow::ensure!(page.exists(), "{} not found, run scripts/install.sh", page.display());
    let status = std::process::Command::new("qml6")
        .env("QML_XHR_ALLOW_FILE_READ", "1")
        .env("QML_XHR_ALLOW_FILE_WRITE", "1")
        .arg(page)
        .status()
        .context("could not run qml6")?;
    anyhow::ensure!(status.success(), "settings window failed");
    Ok(())
}

fn info(path: &str) -> Result<()> {
    let m = pmx::load(&std::fs::read(path)?)?;
    println!("{}: {} verts, {} tris, {} textures, {} materials, {} bones",
        m.name, m.vertices.len(), m.indices.len() / 3, m.textures.len(), m.materials.len(), m.bones.len());
    for mat in &m.materials {
        println!("  {} idx={} tex={} edge={}/{:.2} {:?} toon={}", mat.name, mat.index_count, mat.texture, mat.flags & 0x10 != 0, mat.edge_size, mat.edge_color,
            match mat.toon { pmx::Toon::Texture(i) => format!("tex{i}"), pmx::Toon::Shared(i) => format!("shared{i}") });
    }
    let dir = std::path::Path::new(path).parent().unwrap();
    for (i, t) in m.textures.iter().enumerate() {
        match tex::find(dir, t).and_then(|p| Ok(image::open(p)?)) {
            Ok(img) => {
                let c = tex::companions(dir, t);
                let n = |p: &Option<std::path::PathBuf>| p.as_ref().and_then(|p| p.file_name()).map(|f| f.to_string_lossy().into_owned()).unwrap_or("-".into());
                println!("  tex{i} {t} {}x{}  n={} rmo={} spc={}", img.width(), img.height(), n(&c.normal), n(&c.rmo), n(&c.spec));
            }
            Err(e) => println!("  tex{i} {t} FAILED: {e}"),
        }
    }
    if std::env::var("BONES").is_ok() {
        for (i, b) in m.bones.iter().enumerate() {
            println!("  b{i} {} parent={} layer={} flags={:#x} inherit={:?} pos={:.2?}", b.name, b.parent, b.layer, b.flags, b.inherit, b.pos);
        }
    }
    if std::env::var("MORPHS").is_ok() {
        for (i, mo) in m.morphs.iter().enumerate() {
            let k = match &mo.kind {
                pmx::MorphKind::Vertex(v) => format!("vertex x{}", v.len()),
                pmx::MorphKind::Group(v) => format!("group x{}", v.len()),
                pmx::MorphKind::Other => "other".into(),
            };
            println!("  m{i} {} {k}", mo.name);
        }
    }
    let ik = m.bones.iter().filter(|b| b.ik.is_some()).count();
    println!("ik bones: {ik}");
    Ok(())
}

fn init_gpu(conn: &Connection, wl: &wl_surface::WlSurface, model: &pmx::Model, dir: &std::path::Path, msaa: u32, toon: &toon::Toon) -> Result<Gpu> {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = wgpu::Backends::VULKAN;
    let instance = wgpu::Instance::new(desc);

    let display = RawDisplayHandle::Wayland(WaylandDisplayHandle::new(
        NonNull::new(conn.backend().display_ptr() as *mut _).context("null display")?,
    ));
    let window = RawWindowHandle::Wayland(WaylandWindowHandle::new(
        NonNull::new(wl.id().as_ptr() as *mut _).context("null surface")?,
    ));
    let surface = unsafe {
        instance.create_surface_unsafe(wgpu::SurfaceTargetUnsafe::RawHandle {
            raw_display_handle: Some(display),
            raw_window_handle: window,
        })?
    };

    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::LowPower,
        compatible_surface: Some(&surface),
        ..Default::default()
    }))
    .context("no adapter")?;
    let (device, queue) = gfx::device(&adapter)?;

    let caps = surface.get_capabilities(&adapter);
    eprintln!("surface formats {:?} alpha {:?}", caps.formats, caps.alpha_modes);
    let format = caps
        .formats
        .into_iter()
        .find(|f| matches!(f, wgpu::TextureFormat::Bgra8UnormSrgb | wgpu::TextureFormat::Rgba8UnormSrgb))
        .context("no sRGB surface format")?;
    let renderer = gfx::Renderer::new(device.clone(), queue, format, model, dir, msaa, toon)?;

    Ok(Gpu { adapter, device, surface, format, renderer })
}

fn bench(w: u32, h: u32, frames: u32) -> Result<()> {
    let cfg = config::Config::load()?;
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = wgpu::Backends::VULKAN;
    let instance = wgpu::Instance::new(desc);
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::LowPower,
        ..Default::default()
    }))?;
    println!("adapter: {}", adapter.get_info().name);
    let (device, queue) = gfx::device(&adapter)?;

    let msaa = std::env::var("MSAA").ok().and_then(|v| v.parse().ok()).unwrap_or(cfg.msaa);
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let model_path = cfg.model_path();
    let model = pmx::load(&std::fs::read(&model_path)?)?;
    let mut renderer = gfx::Renderer::new(device.clone(), queue.clone(), format, &model, model_path.parent().unwrap(), msaa, &cfg.toon)?;

    let anim = anim::Anim::new(&model.bones, &model.morphs, &cfg);
    let mut mats = Vec::new();
    anim.update(Instant::now(), &mut mats);
    renderer.set_skin(&mats);
    renderer.set_morphs(&anim.weights(Instant::now()));

    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = tex.create_view(&Default::default());
    let clear = wgpu::Color { r: 0.05, g: 0.08, b: 0.12, a: 1.0 };
    for _ in 0..5 {
        renderer.draw(&view, (w, h), clear);
        device.poll(wgpu::PollType::wait_indefinitely())?;
    }
    let t = Instant::now();
    for _ in 0..frames {
        renderer.draw(&view, (w, h), clear);
        device.poll(wgpu::PollType::wait_indefinitely())?;
    }
    let ms = t.elapsed().as_secs_f64() * 1000.0 / frames as f64;
    println!("{w}x{h} msaa={msaa}: {ms:.2} ms/frame ({:.0} fps max)", 1000.0 / ms);
    Ok(())
}

fn shot(out: &str, pose: Option<&str>, secs: f32) -> Result<()> {
    let cfg = config::Config::load()?;
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = wgpu::Backends::VULKAN;
    let instance = wgpu::Instance::new(desc);
    let adapter = pollster::block_on(instance.request_adapter(&Default::default()))?;
    let (device, queue) = gfx::device(&adapter)?;

    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let model_path = cfg.model_path();
    let model = pmx::load(&std::fs::read(&model_path)?)?;
    let dir = model_path.parent().unwrap();
    let mut renderer = gfx::Renderer::new(device.clone(), queue.clone(), format, &model, dir, cfg.msaa, &cfg.toon)?;

    let mut anim = anim::Anim::new(&model.bones, &model.morphs, &cfg);
    // a fixed seed gives the same framing every run, for before and after comparisons
    if let Some(s) = std::env::var("SEED").ok().and_then(|s| s.parse().ok()) {
        anim.reseed(s);
    }
    let t0 = Instant::now();
    // ACT takes the same JSON as the act command
    let act = match std::env::var("ACT") {
        Ok(v) => Some(act::Act::parse(&v, &act::Catalog::new(anim.pose_names(), &model.morphs))?),
        Err(_) => None,
    };
    let pose = act.as_ref().and_then(|a| a.pose.as_deref()).or(pose);
    if let Some(name) = pose {
        let cur = anim.current(t0);
        anim.go(name, &cur);
    }
    if let Some(a) = &act {
        let first = cfg.default.names().first().map_or("", String::as_str);
        anim.act(a, pose.unwrap_or(first));
    }
    let mut mats = Vec::new();
    if let Ok(v) = std::env::var("LOOK") {
        let v: Vec<f32> = v.split(',').filter_map(|x| x.trim().parse().ok()).collect();
        if let [x, y] = v[..] {
            anim.look_at(x, y);
        }
    }
    if let Ok(n) = std::env::var("SHOT") {
        anim.play(&n);
    }
    if std::env::var("SPIN").is_ok() {
        anim.spin(1.0);
    }
    // step through time so the cloth and hair have settled like they would on screen
    let steps = (secs * 30.0) as u32;
    let mut start_head = None;
    for i in 0..steps {
        let at = t0 + Duration::from_secs_f32(i as f32 / 30.0);
        anim.update(at, &mut mats);
        anim.camera(at);
        start_head.get_or_insert(anim.points()[0]);
    }
    anim.update(t0 + Duration::from_secs_f32(secs), &mut mats);
    renderer.set_skin(&mats);
    renderer.set_morphs(&anim.weights(t0 + Duration::from_secs_f32(secs)));
    renderer.cam = anim.camera(t0 + Duration::from_secs_f32(secs));
    // a straight close-up of the face, for checking expressions; a number sets the zoom.
    // It aims where the head was when the pose started, so shots at different times line up.
    if let Ok(v) = std::env::var("FACE") {
        let head = start_head.unwrap_or(anim.points()[0]);
        let zoom = v.parse().unwrap_or(6.0);
        // wider shots aim lower so the shoulders and arms stay in
        let aim = head.y - 3.0 / zoom;
        renderer.cam = gfx::Cam { zoom, rise: renderer.rise_to(aim), ..Default::default() };
    }
    renderer.wind = anim.wind(t0 + Duration::from_secs_f32(secs));
    renderer.slash = anim.slash(t0 + Duration::from_secs_f32(secs));
    renderer.shine = cfg.shine;

    let (w, h) = (1080u32, 1350u32);
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    renderer.draw(&tex.create_view(&Default::default()), (w, h), wgpu::Color { r: 0.05, g: 0.08, b: 0.12, a: 1.0 });

    let row = w * 4;
    let padded = row.div_ceil(256) * 256;
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: (padded * h) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(
        tex.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buf,
            layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(padded), rows_per_image: Some(h) },
        },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
    queue.submit(Some(enc.finish()));
    buf.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely())?;

    let data = buf.slice(..).get_mapped_range()?;
    let mut pixels = Vec::with_capacity((row * h) as usize);
    for y in 0..h {
        pixels.extend_from_slice(&data[(y * padded) as usize..(y * padded + row) as usize]);
    }
    let mut img = image::RgbaImage::from_raw(w, h, pixels).unwrap();
    // CROP=x,y,w,h cuts a region and enlarges it, handy for checking details
    if let Ok(c) = std::env::var("CROP") {
        let v: Vec<u32> = c.split(',').filter_map(|x| x.trim().parse().ok()).collect();
        if let [x, y, cw, ch] = v[..] {
            let part = image::imageops::crop_imm(&img, x, y, cw, ch).to_image();
            img = image::imageops::resize(&part, cw * 3, ch * 3, image::imageops::FilterType::Lanczos3);
        }
    }
    img.save(out)?;
    Ok(())
}

fn tell(run: &[String], part: &'static str) {
    let [program, args @ ..] = run else { return };
    let mut cmd = std::process::Command::new(program);
    cmd.args(args).arg(part).stdin(std::process::Stdio::null());
    // waited for elsewhere, so drawing goes on and no zombie stays
    std::thread::spawn(move || {
        if let Err(e) = cmd.status() {
            eprintln!("touch: {e}");
        }
    });
}

struct Rng(u64);

impl Rng {
    fn new() -> Self {
        let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(1, |d| d.as_nanos() as u64);
        Rng(t | 1)
    }

    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 >> 11
    }
}

impl App {
    fn event(&mut self, e: dbus::Event) {
        self.active_at = Instant::now();
        if matches!(e, dbus::Event::Focus(_) | dbus::Event::Cursor(..) | dbus::Event::Desktop { .. }) {
            self.shared.input.store(dbus::unix_now(), Ordering::Relaxed);
        }
        if self.asleep {
            self.asleep = false;
            if let Some((h, t)) = self.timer.take() {
                h.remove(t);
                self.timer = schedule(&h).ok().map(|t| (h, t));
            }
        }
        match e {
            dbus::Event::Windows(w) => self.windows = w,
            dbus::Event::Focus(f) => self.focus(f),
            dbus::Event::Cursor(x, y) => self.cursor(x, y),
            dbus::Event::Desktop { index, from, count, name } => self.desktop(index, from, count, &name),
            dbus::Event::Act(a) => self.act(a),
            dbus::Event::Release => self.end_act(),
            dbus::Event::Reload => self.reload_poses(),
        }
    }

    fn act(&mut self, a: act::Act) {
        if let Some(fps) = a.fps {
            self.slow = Some((fps, Instant::now() + Duration::from_secs_f32(a.secs())));
        }
        if a.only_fps() || !self.hold.is_empty() {
            return;
        }
        if let Some(name) = &a.pose {
            let cur = self.anim.current(Instant::now());
            self.anim.go(name, &cur);
            if a.shot.is_none() && a.cam.is_none() {
                self.anim.cue(name);
            }
            self.pose_name = name.clone();
        }
        self.anim.act(&a, &self.pose_name);
        let look = a.look.is_some() || self.acting.as_ref().is_some_and(|s| s.look);
        self.acting = Some(Acting { until: Instant::now() + Duration::from_secs_f32(a.secs()), look });
    }

    fn reload_poses(&mut self) {
        match config::Config::load() {
            // half an edit must not cost her the poses she has
            Ok(c) if c.poses_missing => return,
            Ok(c) => self.cfg.poses = c.poses,
            Err(e) => {
                eprintln!("{e:#}");
                return;
            }
        }
        let cur = self.anim.current(Instant::now());
        self.anim.take_poses(anim::Anim::new(&self.bones, &self.morphs, &self.cfg));
        if !self.anim.has_pose(&self.pose_name) {
            self.pose_name = self.cfg.default.names().first().cloned().unwrap_or_default();
        }
        self.anim.go(&self.pose_name, &cur);
        self.acting = None;
        let names = self.anim.pose_names();
        settings::write_poses(&names);
        *self.shared.catalog.write().unwrap_or_else(std::sync::PoisonError::into_inner) = act::Catalog::new(names, &self.morphs);
    }

    // back to a pose that fits the window in front
    fn end_act(&mut self) {
        if self.acting.take().is_none() {
            return;
        }
        self.active_at = Instant::now();
        let name = if self.hold.is_empty() {
            let (class, title) = self.window.clone().unwrap_or_default();
            let (key, names) = self.choices(&class, &title);
            self.pick(key, &names)
        } else {
            None
        };
        let name = name.unwrap_or_else(|| self.pose_name.clone());
        // even the same pose has to start over to drop the face and framing of the act
        self.pose_name.clear();
        self.set_pose(name);
        let (x, y) = self.pointer;
        self.aim(x, y);
    }

    fn aim(&mut self, x: f32, y: f32) {
        let (w, h) = self.logical;
        if h == 0 {
            return;
        }
        let aspect = w as f32 / h as f32;
        let [hx, hy] = self.gpu.renderer.project(self.head, aspect);
        let reach = self.cfg.look.reach.max(0.05);
        self.anim.look_at((x - hx) * aspect / reach, (y - hy) / reach);
    }

    fn cursor(&mut self, x: f32, y: f32) {
        let (w, h) = self.logical;
        if h == 0 {
            return;
        }
        let aspect = w as f32 / h as f32;
        if !self.acting.as_ref().is_some_and(|s| s.look) {
            self.aim(x, y);
        }
        self.pointer = (x, y);
        self.cursor_at = Instant::now();
        self.touch(x, y, aspect);
    }

    // stroking: the cursor stays on one part for a moment and keeps moving there
    fn touch(&mut self, x: f32, y: f32, aspect: f32) {
        let t = &self.cfg.touch;
        if !t.enabled || self.fullscreen || self.acting.is_some() || !self.hold.is_empty() {
            return;
        }
        let pts = self.anim.points();
        let r = &self.gpu.renderer;
        // part: 0 head, 1 hand, 2 shoulder, with the radius in screen heights
        let parts = [(0, pts[0], 0.07), (1, pts[1], 0.045), (1, pts[2], 0.045), (2, pts[3], 0.05), (2, pts[4], 0.05)];
        let hit = parts.iter().find(|(_, p, rad)| {
            let [px, py] = r.project(*p, aspect);
            ((x - px) * aspect).hypot(y - py) < *rad
        });
        let now = Instant::now();
        let Some((part, _, _)) = hit else {
            self.hover = None;
            return;
        };
        let (start, moved, last) = match self.hover {
            Some((p, s, m, l)) if p == *part => (s, m + ((x - l.0) * aspect).hypot(y - l.1), l),
            _ => (now, 0.0, (x, y)),
        };
        self.hover = Some((*part, start, moved, (x, y)));
        let _ = last;
        if now.duration_since(start).as_secs_f32() < t.dwell || moved < 0.04 || self.touch_at.elapsed().as_secs_f32() < t.cooldown {
            return;
        }
        let names = match part {
            0 => t.head.clone(),
            1 => t.hand.clone(),
            _ => t.shoulder.clone(),
        };
        tell(&t.run, ["head", "hand", "shoulder"][*part]);
        self.touch_at = now;
        self.hover = None;
        if let Some(name) = self.pick(1000 + *part, &names) {
            self.set_pose(name);
        }
    }

    fn focus(&mut self, f: dbus::Focus) {
        self.fullscreen = f.fullscreen;
        let window = (f.class, f.title);
        if self.window.as_ref() == Some(&window) {
            return;
        }
        let (key, names) = self.choices(&window.0, &window.1);
        self.window = Some(window);
        // switching desktops also activates a window there, which must not override the desktop pose
        if Instant::now() < self.desktop_until || self.acting.is_some() || !self.hold.is_empty() {
            return;
        }
        if let Some(name) = self.pick(key, &names) {
            self.set_pose(name);
        }
    }

    // the poses for a window, unless the cursor is in a zone with its own
    fn choices(&self, class: &str, title: &str) -> (usize, Vec<String>) {
        if let Some((i, names)) = self.zone() {
            return (2000 + i, names);
        }
        let (key, names) = self.cfg.rule_for(class, title);
        (key, names.to_vec())
    }

    fn zone(&self) -> Option<(usize, Vec<String>)> {
        let (x, y) = self.pointer;
        let (w, h) = self.logical;
        let aspect = w as f32 / h.max(1) as f32;
        let [hx, hy] = self.gpu.renderer.project(self.anim.points()[0], aspect);
        self.cfg.zones.iter().enumerate().find_map(|(i, z)| {
            let inside = z.x.is_none_or(|r| (r[0]..=r[1]).contains(&x))
                && z.y.is_none_or(|r| (r[0]..=r[1]).contains(&y))
                && z.near_head.is_none_or(|d| ((x - hx) * aspect).hypot(y - hy) < d);
            (inside && (z.x.is_some() || z.y.is_some() || z.near_head.is_some())).then(|| (i, z.pose.names().to_vec()))
        })
    }

    fn desktop(&mut self, index: i32, from: i32, count: i32, name: &str) {
        if self.acting.is_some() || !self.hold.is_empty() {
            return;
        }
        let mut dir = (index - from).signum();
        // wrapping around the ends is still one step
        if count > 2 && (index - from).abs() == count - 1 {
            dir = -dir;
        }
        self.desktop_until = Instant::now() + Duration::from_millis(900);
        let (key, names) = self.cfg.desktop_rule(index, name);
        let names = names.to_vec();
        if let Some(n) = self.pick(key, &names) {
            let cur = self.anim.current(Instant::now());
            self.anim.go_for(&n, &cur, 1.4);
            self.pose_name = n;
        }
        self.anim.spin(dir as f32);
    }

    fn pick(&mut self, key: usize, names: &[String]) -> Option<String> {
        let c = &self.cfg;
        if !c.special.is_empty() && self.special_at.elapsed().as_secs_f32() > c.special_gap && (self.rng.next() % 1000) as f32 / 1000.0 < c.special_chance {
            let left: Vec<&String> = c.special.iter().filter(|n| **n != self.pose_name && **n != self.special_last).collect();
            if !left.is_empty() {
                let name = left[self.rng.next() as usize % left.len()].clone();
                self.special_at = Instant::now();
                self.special_last = name.clone();
                return Some(name);
            }
        }
        let n = names.len();
        Some(match n {
            0 => return None,
            1 => names[0].clone(),
            _ => {
                let i = match self.cfg.order {
                    config::Order::Sequential => {
                        let c = self.seq.entry(key).or_insert(n - 1);
                        *c = (*c + 1) % n;
                        *c
                    }
                    config::Order::Random => {
                        // skip the last few poses so the same few do not keep coming back
                        let keep = (n / 2).min(5);
                        let fresh: Vec<usize> = (0..n).filter(|i| !self.recent.iter().rev().take(keep).any(|r| *r == names[*i]) && names[*i] != self.pose_name).collect();
                        match fresh.len() {
                            0 => (self.rng.next() as usize) % n,
                            m => fresh[self.rng.next() as usize % m],
                        }
                    }
                };
                names[i].clone()
            }
        })
    }

    fn play(&mut self, name: &str) {
        self.active_at = Instant::now();
        if name == "@spin" {
            self.desktop_until = Instant::now() + Duration::from_millis(900);
            self.anim.spin(1.0);
        } else if self.anim.has_pose(name) {
            self.acting = None;
            self.pose_name.clear();
            self.set_pose(name.to_string());
        }
    }

    fn set_pose(&mut self, name: String) {
        if name == self.pose_name {
            return;
        }
        let cur = self.anim.current(Instant::now());
        self.anim.go(&name, &cur);
        self.anim.cue(&name);
        self.recent.push(name.clone());
        self.recent.truncate(0.max(self.recent.len()).min(64));
        self.pose_name = name;
    }

    fn on_configure(&mut self, w: u32, h: u32) {
        if w == 0 || h == 0 {
            return;
        }
        self.logical = (w, h);
        self.apply_size();
        self.configured = true;
    }

    fn apply_size(&mut self) {
        let (lw, lh) = self.logical;
        self.size = match &self.viewport {
            Some(vp) => {
                vp.set_destination(lw as i32, lh as i32);
                ((lw as f64 * self.scale).round() as u32, (lh as f64 * self.scale).round() as u32)
            }
            None => (lw, lh),
        };
        println!("surface {lw}x{lh} at scale {:.2}, rendering {}x{}", self.scale, self.size.0, self.size.1);
        self.configure_surface();
    }

    fn configure_surface(&mut self) {
        let (w, h) = self.size;
        let g = &self.gpu;
        let caps = g.surface.get_capabilities(&g.adapter);
        let alpha = if caps.alpha_modes.contains(&wgpu::CompositeAlphaMode::PreMultiplied) {
            wgpu::CompositeAlphaMode::PreMultiplied
        } else {
            wgpu::CompositeAlphaMode::Auto
        };
        g.surface.configure(
            &g.device,
            &wgpu::SurfaceConfiguration {
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                format: g.format,
                color_space: wgpu::SurfaceColorSpace::Auto,
                width: w,
                height: h,
                present_mode: wgpu::PresentMode::Fifo,
                desired_maximum_frame_latency: 2,
                alpha_mode: alpha,
                view_formats: vec![],
            },
        );
    }

    // advances the animation, draws a frame and returns the delay until the next one
    fn reload_settings(&mut self) {
        let Some(s) = self.watch.as_mut().and_then(|w| w.poll()) else {
            return;
        };
        self.gpu.renderer.view = gfx::View { x: s.view.x, y: s.view.y, zoom: s.view.zoom.clamp(0.2, 4.0) };
        if let Some(l) = s.look {
            self.cfg.look = l;
            self.anim.set_look_limits(l);
        }
        if let Some(o) = s.order {
            self.cfg.order = o;
        }
        if let Some(m) = s.model {
            // the plugin starts the renderer again, which then loads the chosen model
            if m != self.cfg.model && std::path::Path::new(&m).exists() {
                self.exit = true;
            }
        }
        if let Some(t) = s.touch {
            self.cfg.touch.enabled = t;
        }
        if let Some(p) = s.play {
            if p.n != self.play_n {
                // the first read after a start only records the counter
                if self.play_n >= 0 {
                    self.play(&p.pose);
                }
                self.play_n = p.n;
            }
        }
        if let Some(h) = s.hold {
            if h != self.hold {
                self.hold = h;
                self.shared.held.store(!self.hold.is_empty(), Ordering::Relaxed);
                if !self.hold.is_empty() {
                    let name = self.hold.clone();
                    self.play(&name);
                }
            }
        }
        if let Some(c) = s.fix_camera {
            self.anim.fixed_cam = c;
        }
        if let Some(f) = s.fps {
            self.cfg.fps = f.clamp(1, 60);
        }
        if let Some(t) = s.sleep_after {
            self.cfg.sleep_after = t.max(5.0);
        }
        if let Some(f) = s.sleep_fps {
            self.cfg.sleep_fps = f.clamp(1, 60);
        }
        if let Some(f) = s.look_fps {
            self.cfg.look_fps = f.min(60);
        }
    }

    fn tick(&mut self) -> Duration {
        // the plugin starts the renderer again, which then waits for the next time
        if self.guest.as_mut().is_some_and(|g| !g.open(Instant::now())) {
            self.exit = true;
        }
        self.anim.still = self.still_for.as_mut().is_some_and(|c| c.open(Instant::now()));
        self.reload_settings();
        if self.acting.as_ref().is_some_and(|s| Instant::now() >= s.until) {
            self.end_act();
        }
        self.shared.acting.store(self.acting.is_some(), Ordering::Relaxed);
        self.shared.fullscreen.store(self.fullscreen, Ordering::Relaxed);
        let idle = Duration::from_secs_f32(1.0 / self.cfg.fps.max(1) as f32);
        if !self.configured {
            return idle;
        }
        // nothing of the wallpaper is visible behind a fullscreen window
        if self.fullscreen || self.covered() {
            self.asleep = true;
            return Duration::from_secs(1);
        }
        let now = Instant::now();
        let busy = self.anim.update(now, &mut self.mats);
        self.gpu.renderer.set_skin(&self.mats);
        self.gpu.renderer.set_morphs(&self.anim.weights(now));
        self.gpu.renderer.cam = self.anim.camera(now);
        self.gpu.renderer.wind = self.anim.wind(now);
        self.gpu.renderer.slash = self.anim.slash(now);
        self.gpu.renderer.shine = self.cfg.shine;

        let frame = match self.gpu.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(f) | wgpu::CurrentSurfaceTexture::Suboptimal(f) => f,
            _ => return idle,
        };
        let view = frame.texture.create_view(&Default::default());
        self.gpu.renderer.draw(&view, self.size, self.clear);
        self.gpu.renderer.present(frame);

        let resting = self.active_at.elapsed().as_secs_f32() > self.cfg.sleep_after;
        let wait = if resting {
            Duration::from_secs_f32(1.0 / self.cfg.sleep_fps.max(1) as f32)
        } else if busy || self.cfg.fps >= 60 {
            // presenting waits for the display, which paces these frames
            Duration::from_millis(1)
        } else if self.cfg.look_fps > self.cfg.fps && self.cursor_at.elapsed() < Duration::from_millis(800) {
            Duration::from_secs_f32(1.0 / self.cfg.look_fps as f32)
        } else {
            idle
        };
        // input wakes only the slow resting rate; at the normal rate it would add frames on every cursor move
        self.asleep = resting;
        self.slow = self.slow.filter(|s| now < s.1);
        self.slow.map_or(wait, |s| wait.max(Duration::from_secs_f32(1.0 / s.0 as f32)))
    }

    // true when opaque windows hide every part of the model's screen box
    fn covered(&self) -> bool {
        let (w, h) = self.logical;
        let aspect = w as f32 / h.max(1) as f32;
        let b = self.gpu.renderer.screen_box(aspect);
        let see = |class: &str| self.cfg.see_through.iter().any(|s| class.to_lowercase().contains(&s.to_lowercase()));
        let rects: Vec<[f32; 4]> = self.windows.iter().filter(|(c, _)| !see(c)).map(|w| w.1).collect();
        const N: usize = 12;
        (0..N * N).all(|i| {
            let x = b[0] + (b[2] - b[0]) * ((i % N) as f32 + 0.5) / N as f32;
            let y = b[1] + (b[3] - b[1]) * ((i / N) as f32 + 0.5) / N as f32;
            !(0.0..=1.0).contains(&x) || !(0.0..=1.0).contains(&y) || rects.iter().any(|r| x >= r[0] && x <= r[2] && y >= r[1] && y <= r[3])
        })
    }
}

impl LayerShellHandler for App {
    fn closed(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &LayerSurface) {
        self.exit = true;
    }

    fn configure(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: &LayerSurface,
        configure: LayerSurfaceConfigure,
        _: u32,
    ) {
        let (w, h) = configure.new_size;
        self.on_configure(w, h);
    }
}

impl WindowHandler for App {
    fn request_close(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &Window) {
        self.exit = true;
    }

    fn configure(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: &Window,
        configure: WindowConfigure,
        _: u32,
    ) {
        let (w, h) = configure.new_size;
        self.on_configure(w.map_or(1280, |v| v.get()), h.map_or(800, |v| v.get()));
    }
}

impl CompositorHandler for App {
    fn scale_factor_changed(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &wl_surface::WlSurface, _: i32) {}
    fn transform_changed(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &wl_surface::WlSurface, _: wl_output::Transform) {}
    fn frame(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &wl_surface::WlSurface, _: u32) {}
    fn surface_enter(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &wl_surface::WlSurface, _: &wl_output::WlOutput) {}
    fn surface_leave(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &wl_surface::WlSurface, _: &wl_output::WlOutput) {}
}

impl OutputHandler for App {
    fn output_state(&mut self) -> &mut OutputState {
        &mut self.outputs
    }
    fn new_output(&mut self, _: &Connection, _: &QueueHandle<Self>, _: wl_output::WlOutput) {}
    fn update_output(&mut self, _: &Connection, _: &QueueHandle<Self>, _: wl_output::WlOutput) {}
    fn output_destroyed(&mut self, _: &Connection, _: &QueueHandle<Self>, _: wl_output::WlOutput) {}
}

impl SeatHandler for App {
    fn seat_state(&mut self) -> &mut SeatState {
        &mut self.seats
    }
    fn new_seat(&mut self, _: &Connection, _: &QueueHandle<Self>, _: wl_seat::WlSeat) {}
    fn new_capability(&mut self, _: &Connection, _: &QueueHandle<Self>, _: wl_seat::WlSeat, _: Capability) {}
    fn remove_capability(&mut self, _: &Connection, _: &QueueHandle<Self>, _: wl_seat::WlSeat, _: Capability) {}
    fn remove_seat(&mut self, _: &Connection, _: &QueueHandle<Self>, _: wl_seat::WlSeat) {}
}

delegate_registry!(App);

impl ProvidesRegistryState for App {
    fn registry(&mut self) -> &mut RegistryState {
        &mut self.registry
    }
    registry_handlers![OutputState];
}

smithay_client_toolkit::delegate_dispatch2!(App);

impl Dispatch<WpFractionalScaleV1, ()> for App {
    fn event(
        app: &mut Self,
        _: &WpFractionalScaleV1,
        event: wp_fractional_scale_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let wp_fractional_scale_v1::Event::PreferredScale { scale } = event {
            app.scale = scale as f64 / 120.0;
            if app.configured {
                app.apply_size();
            }
        }
    }
}

impl Dispatch<WpFractionalScaleManagerV1, ()> for App {
    fn event(_: &mut Self, _: &WpFractionalScaleManagerV1, _: <WpFractionalScaleManagerV1 as Proxy>::Event, _: &(), _: &Connection, _: &QueueHandle<Self>) {}
}

impl Dispatch<WpViewporter, ()> for App {
    fn event(_: &mut Self, _: &WpViewporter, _: <WpViewporter as Proxy>::Event, _: &(), _: &Connection, _: &QueueHandle<Self>) {}
}

impl Dispatch<WpViewport, ()> for App {
    fn event(_: &mut Self, _: &WpViewport, _: <WpViewport as Proxy>::Event, _: &(), _: &Connection, _: &QueueHandle<Self>) {}
}
