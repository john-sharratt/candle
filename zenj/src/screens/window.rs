//! The screens' windows (§8): one borderless window per output, each
//! drawing a MilkDrop scene with lactea from the visual feed
//! ([`crate::visual`]) and the beat, and ZenJ's own layer over it with glyphon. One GPU device for
//! all of them; every window redraws each frame the display gives it.
//!
//! **A fault of the picture's is the picture's alone.** The process has the
//! decks too, so a frame that panics or a device the driver took away closes
//! the windows and opens them again on a new device ([`super::again`]).

use std::fs;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use arc_swap::ArcSwap;
use chrono::{DateTime, Local, TimeDelta};

use glyphon::{
    Attrs, Buffer, Cache, Color, Family, FontSystem, Metrics, Resolution, Shaping, SwashCache,
    TextArea, TextAtlas, TextBounds, TextRenderer, Viewport,
};
use lactea::{Engine, EngineConfig, FrameClock, Transition};
use rtrb::Consumer;
use wgpu::{
    Adapter, Color as Fill, CommandEncoderDescriptor, CompositeAlphaMode, CurrentSurfaceTexture,
    Device, DeviceDescriptor, Instance, InstanceDescriptor, LoadOp, MultisampleState, Operations,
    PresentMode, Queue, RenderPassColorAttachment, RenderPassDescriptor, RequestAdapterOptions,
    StoreOp, Surface, SurfaceColorSpace, SurfaceConfiguration, TextureFormat, TextureUsages,
    TextureViewDescriptor,
};
use winit::application::ApplicationHandler;
use winit::dpi::{PhysicalPosition, PhysicalSize};
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, ControlFlow};
use winit::window::{Fullscreen, Window, WindowId};

use super::again::Again;
use super::ahead::{LoadTime, Prefetch};
use super::catalogue::{scenes, Scene};
use super::dark::Dark;
use super::idle::{named, Rest, Turn, COMES_S};
use super::midnight::Midnight;
use super::overlay::{overlay, Overlay};
use super::pictures::Pictures;
use super::place::{halves, work, Place};
use super::scene::{next_change, How, Scenes};
use crate::beat::{reading, BeatClock};
use crate::clock;
use crate::config::ScreensCfg;
use crate::deck::reader::EXE;
use crate::deck::Snapshot;
use crate::live::Live;
use crate::mixer::Mixer;
use crate::rekordbox::screen::stand::keep;
use crate::rekordbox::screen::Rect;
use crate::visual::hush::dark;
use crate::visual::mix;
use crate::visual::moment::{moment, Moment};
use crate::visual::playing::Playing;
use crate::visual::tone::Tone;

/// The most sound a frame is given: one drawn later than this is behind.
const LONGEST_FRAME: Duration = Duration::from_millis(100);

/// What every window reads.
pub struct Shared {
    pub live: Arc<ArcSwap<Live>>,
    /// The deck reader's, read each frame for the beat: the live view's is a
    /// half-second old by the time it is published.
    pub snapshot: Arc<ArcSwap<Snapshot>>,
    /// What the decks' tracks sound like and how the mixer stands, which move
    /// the scenes.
    pub playing: Arc<ArcSwap<Vec<Arc<Playing>>>>,
    pub mixer: Arc<ArcSwap<Mixer>>,
    pub midnight: DateTime<Local>,
    pub sample_rate: u32,
    /// Set as ZenJ stops.
    pub stop: Arc<AtomicBool>,
}

struct Gpu {
    instance: Instance,
    device: Device,
    queue: Queue,
    adapter: Adapter,
    /// Set when the driver takes the device away.
    lost: Arc<AtomicBool>,
}

/// How often each window is seen to fill its monitor still.
const FIT: Duration = Duration::from_secs(2);
/// The least between two fittings of a surface to its display.
const FRESHEN: Duration = Duration::from_millis(500);
/// How long a window shows nothing before its surface is made again.
const STUCK: Duration = Duration::from_secs(2);

struct Screen {
    /// Which of the outputs it is.
    output: usize,
    /// The monitor it has the whole of, when it has.
    fills: Option<usize>,
    /// Whether the surface no longer suits the display, and when it was last
    /// fitted to it.
    stale: bool,
    freshened: Instant,
    /// When a frame was last had to draw on.
    shown: Instant,
    surface: Surface<'static>,
    config: SurfaceConfiguration,
    engine: Option<Engine>,
    scenes: Scenes,
    rest: Rest,
    latency_ms: f64,
    /// The beat, predicted between the reader's readings and through a gap.
    clock: BeatClock,
    /// The next scene's file, read ahead.
    prefetch: Option<Prefetch>,
    /// How long this screen's loads take.
    load_time: LoadTime,
    pcm: Consumer<f32>,
    pcm_buf: Vec<f32>,
    tone: Tone,
    /// When its last frame was drawn.
    drawn: Instant,
    atlas: TextAtlas,
    text: TextRenderer,
    viewport: Viewport,
    corner: Buffer,
    midnight: Midnight,
    black: Dark,
    frame: u32,
    // Dropped last: the surface borrows it.
    window: Arc<Window>,
}

impl Screen {
    /// Its surface, its scene and its words made `size`.
    fn sized(&mut self, gpu: &Gpu, size: PhysicalSize<u32>) {
        // A window put away has no size, and keeps what it had.
        if size.width == 0 || size.height == 0 {
            return;
        }
        let changed = (size.width, size.height) != (self.config.width, self.config.height);
        (self.config.width, self.config.height) = (size.width, size.height);
        self.surface.configure(&gpu.device, &self.config);
        self.stale = false;
        if changed {
            if let Some(e) = self.engine.as_mut() {
                let _ = e.resize(size.width, size.height);
            }
            self.corner
                .set_size(Some(size.width as f32 - 80.0), Some(size.height as f32));
        }
    }

    /// Another surface for its window; none for a window put away, which could
    /// not be fitted to it.
    fn resurface(&mut self, gpu: &Gpu) {
        let size = self.window.inner_size();
        if size.width == 0 || size.height == 0 {
            return;
        }
        match gpu.instance.create_surface(self.window.clone()) {
            Ok(surface) => {
                self.surface = surface;
                self.fit_surface(gpu);
            }
            Err(e) => tracing::warn!("screens: no surface: {e}"),
        }
    }

    fn fit_surface(&mut self, gpu: &Gpu) {
        self.sized(gpu, self.window.inner_size());
    }

    /// The surface fitted to its window and display again when a frame said it
    /// is not, at most once every [`FRESHEN`]: a driver may say so for good.
    fn freshen(&mut self, gpu: &Gpu, now: Instant) {
        if self.stale && now.duration_since(self.freshened) >= FRESHEN {
            self.freshened = now;
            self.fit_surface(gpu);
        }
    }
}

/// Load `scenes`' current preset from `library` into `engine` — from the
/// bytes read ahead when they are there — timing the load into `took`; one
/// that does not load is passed over for another that suits `m`, a few at
/// most.
fn load(
    library: &[Scene],
    engine: &mut Engine,
    scenes: &mut Scenes,
    m: &Moment,
    transition: Transition,
    prefetch: &mut Option<Prefetch>,
    took: &mut LoadTime,
) {
    for _ in 0..library.len().min(8) {
        let Some(i) = scenes.current() else { return };
        let path = &library[i].path;
        let name = path
            .file_stem()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let ahead = prefetch.as_mut().and_then(|p| p.take(i));
        let started = Instant::now();
        let loaded = ahead
            .map_or_else(|| fs::read(path), Ok)
            .map_err(|e| e.to_string())
            .and_then(|b| {
                engine
                    .load_preset(&b, &name, transition)
                    .map(|_| ())
                    .map_err(|e| e.to_string())
            });
        match loaded {
            Ok(()) => {
                took.took(started.elapsed());
                tracing::info!(
                    scene = name,
                    family = library[i].family,
                    lively = library[i].lively,
                    hue = library[i].look.hue,
                    section = ?m.kind,
                    strength = m.strength,
                    high = m.high,
                    key_hue = m.palette.map(|p| p.a),
                    genre = ?m.genre,
                    into = m.into,
                    load_ms = started.elapsed().as_millis() as u64,
                    "screens: a scene"
                );
                return;
            }
            Err(e) => {
                tracing::debug!("screens: {name}: {e}");
                if scenes.failed(library, m).is_none() {
                    return;
                }
            }
        }
    }
}

/// Load the scene shown while nothing plays into `engine`; one that does not
/// load leaves what is there.
fn load_idle(scene: &Scene, engine: &mut Engine, transition: Transition) {
    let loaded = fs::read(&scene.path)
        .map_err(|e| e.to_string())
        .and_then(|b| {
            engine
                .load_preset(&b, "idle", transition)
                .map(|_| ())
                .map_err(|e| e.to_string())
        });
    match loaded {
        Ok(()) => tracing::info!("screens: at rest"),
        Err(e) => tracing::warn!("screens: {}: {e}", scene.path.display()),
    }
}

pub struct Screens {
    cfg: ScreensCfg,
    shared: Shared,
    pcm: Vec<Option<Consumer<f32>>>,
    gpu: Option<Gpu>,
    screens: Vec<(WindowId, Screen)>,
    fonts: FontSystem,
    swash: SwashCache,
    library: Vec<Scene>,
    /// The scene of [`Self::library`] shown while nothing plays.
    idle: Option<usize>,
    pictures: Pictures,
    start: Instant,
    /// When the windows were last seen to fill their monitors.
    fitted: Instant,
    again: Again,
    /// Whether rekordbox is being kept in its half.
    decks_kept: bool,
}

impl Screens {
    /// The screens `cfg` names, each fed by its own of `pcm`.
    pub fn new(cfg: ScreensCfg, shared: Shared, pcm: Vec<Consumer<f32>>) -> Screens {
        let text = |of: &Path| {
            fs::read_to_string(of).unwrap_or_else(|e| {
                tracing::warn!("screens: {}: {e}", of.display());
                String::new()
            })
        };
        let library = scenes(&cfg.presets, &text(&cfg.list), &text(&cfg.figures));
        let idle = cfg.idle.as_ref().and_then(|name| {
            let found = named(&library, name);
            if found.is_none() {
                tracing::warn!("screens: no scene is called `{name}`: none is kept for rest");
            }
            found
        });
        let pictures = Pictures::read(&cfg.textures);
        tracing::info!(
            presets = library.len(),
            pictures = pictures.count(),
            "screens: scene library read"
        );
        Screens {
            cfg,
            shared,
            pcm: pcm.into_iter().map(Some).collect(),
            gpu: None,
            screens: Vec::new(),
            fonts: FontSystem::new(),
            swash: SwashCache::new(),
            library,
            idle,
            pictures,
            start: Instant::now(),
            fitted: Instant::now(),
            again: Again::new(Instant::now()),
            decks_kept: false,
        }
    }

    /// `act`, and the screens closed to be opened again when it panics or the
    /// device is gone.
    fn guarded(&mut self, el: &ActiveEventLoop, act: impl FnOnce(&mut Screens)) {
        let whole = catch_unwind(AssertUnwindSafe(|| act(self))).is_ok();
        let lost = self
            .gpu
            .as_ref()
            .is_some_and(|g| g.lost.load(Ordering::Relaxed));
        if whole && !lost {
            return;
        }
        let why = if lost {
            "the device was lost"
        } else {
            "a frame failed"
        };
        self.close(el, why);
    }

    /// Every window and the device let go, to be opened again in a while.
    fn close(&mut self, el: &ActiveEventLoop, why: &str) {
        let wait = self.again.fault(Instant::now());
        tracing::error!(?wait, "screens: {why}; opened again in a while");
        for (_, s) in self.screens.drain(..) {
            let Screen { output, pcm, .. } = s;
            self.pcm[output] = Some(pcm);
        }
        self.gpu = None;
        el.set_control_flow(ControlFlow::wait_duration(wait));
    }

    /// The windows opened; when none could be, that is a fault like another.
    fn begin(&mut self, el: &ActiveEventLoop) {
        self.again.opening(Instant::now());
        el.set_control_flow(ControlFlow::Poll);
        self.guarded(el, |s| s.open(el));
        if self.screens.is_empty() && self.again.due().is_none() {
            self.close(el, "none could be opened");
        }
    }

    /// How many scenes the library holds.
    pub fn scenes(&self) -> usize {
        self.library.len()
    }

    /// Each window that has the whole of a monitor put back over it where it
    /// is not: a television switched on after this began, or off and on
    /// again, comes back at another size and place.
    fn fit(&mut self, el: &ActiveEventLoop) {
        let monitors: Vec<_> = el.available_monitors().collect();
        for (_, s) in &self.screens {
            let Some(m) = s.fills.and_then(|n| monitors.get(n)) else {
                continue;
            };
            let at = s.window.outer_position().ok();
            if s.window.inner_size() == m.size() && at == Some(m.position()) {
                continue;
            }
            tracing::info!(size = ?m.size(), "screens: a monitor is filled again");
            s.window.set_fullscreen(None);
            s.window
                .set_fullscreen(Some(Fullscreen::Borderless(Some(m.clone()))));
        }
    }

    fn open(&mut self, el: &ActiveEventLoop) {
        let monitors: Vec<_> = el.available_monitors().collect();
        for (n, out) in self.cfg.outputs.clone().into_iter().enumerate() {
            let Some(monitor) = monitors.get(out.monitor).cloned() else {
                tracing::warn!(
                    monitor = out.monitor,
                    found = monitors.len(),
                    "screens: no such monitor"
                );
                continue;
            };
            let (at, size) = (monitor.position(), monitor.size());
            let whole = Place {
                x: at.x,
                y: at.y,
                w: size.width,
                h: size.height,
            };
            let attrs = Window::default_attributes().with_title("ZenJ");
            let shared = out.beside_decks.then(|| halves(work(whole)));
            if let Some((left, _)) = shared {
                let left = Rect::new(left.x, left.y, left.w as i32, left.h as i32);
                if !self.decks_kept {
                    keep(EXE, left, self.shared.stop.clone());
                    self.decks_kept = true;
                }
            }
            let attrs = match shared {
                Some((_, p)) => attrs
                    .with_decorations(false)
                    .with_resizable(false)
                    .with_position(PhysicalPosition::new(p.x, p.y))
                    .with_inner_size(PhysicalSize::new(p.w, p.h)),
                None => attrs.with_fullscreen(Some(Fullscreen::Borderless(Some(monitor)))),
            };
            let window = match el.create_window(attrs) {
                Ok(w) => Arc::new(w),
                Err(e) => {
                    tracing::warn!("screens: a window could not open: {e}");
                    continue;
                }
            };
            window.set_cursor_visible(out.beside_decks);
            if self.gpu.is_none() {
                let instance = Instance::new(InstanceDescriptor::new_with_display_handle(
                    Box::new(el.owned_display_handle()),
                ));
                let adapter = match pollster::block_on(
                    instance.request_adapter(&RequestAdapterOptions::default()),
                ) {
                    Ok(a) => a,
                    Err(e) => {
                        tracing::warn!("screens: no GPU adapter: {e}");
                        return;
                    }
                };
                let (device, queue) = match pollster::block_on(
                    adapter.request_device(&DeviceDescriptor::default()),
                ) {
                    Ok(dq) => dq,
                    Err(e) => {
                        tracing::warn!("screens: no GPU device: {e}");
                        return;
                    }
                };
                let lost = Arc::new(AtomicBool::new(false));
                let told = lost.clone();
                device.set_device_lost_callback(move |why, what| {
                    tracing::warn!("screens: the device is lost: {why:?}: {what}");
                    told.store(true, Ordering::Relaxed);
                });
                self.gpu = Some(Gpu {
                    instance,
                    device,
                    queue,
                    adapter,
                    lost,
                });
            }
            let gpu = self.gpu.as_ref().expect("made above");
            let surface = match gpu.instance.create_surface(window.clone()) {
                Ok(s) => s,
                Err(e) => {
                    tracing::warn!("screens: no surface: {e}");
                    continue;
                }
            };
            let caps = surface.get_capabilities(&gpu.adapter);
            let format = caps
                .formats
                .iter()
                .copied()
                .find(|f| *f == TextureFormat::Bgra8UnormSrgb)
                .or_else(|| caps.formats.first().copied())
                .unwrap_or(TextureFormat::Bgra8UnormSrgb);
            let size = window.inner_size();
            let config = SurfaceConfiguration {
                usage: TextureUsages::RENDER_ATTACHMENT,
                format,
                width: size.width.max(1),
                height: size.height.max(1),
                present_mode: PresentMode::Fifo,
                alpha_mode: CompositeAlphaMode::Opaque,
                view_formats: vec![],
                desired_maximum_frame_latency: 2,
                color_space: SurfaceColorSpace::Auto,
            };
            surface.configure(&gpu.device, &config);
            let mut scenes = Scenes::new(n);
            let mut prefetch = None;
            let mut load_time = LoadTime::default();
            let mut engine = Engine::new(
                &gpu.device,
                &gpu.queue,
                EngineConfig {
                    width: config.width,
                    height: config.height,
                    output_format: format,
                    sample_rate: self.shared.sample_rate,
                    seed: n as u64 + 1,
                    ..EngineConfig::default()
                },
            )
            .map_err(|e| tracing::warn!("screens: the scene engine could not start: {e}"))
            .ok();
            if let Some(e) = engine.as_mut() {
                e.set_texture_provider(Box::new(self.pictures.clone()));
                let m = moment(None, 0.0);
                scenes.at(&self.library, &m, 0.0, 0.0);
                load(
                    &self.library,
                    e,
                    &mut scenes,
                    &m,
                    Transition::Cut,
                    &mut prefetch,
                    &mut load_time,
                );
                if let Some(i) = self.idle {
                    load_idle(&self.library[i], e, Transition::Cut);
                }
            }
            let cache = Cache::new(&gpu.device);
            let viewport = Viewport::new(&gpu.device, &cache);
            let mut atlas = TextAtlas::new(&gpu.device, &gpu.queue, &cache, format);
            let text =
                TextRenderer::new(&mut atlas, &gpu.device, MultisampleState::default(), None);
            let mut corner = Buffer::new(&mut self.fonts, Metrics::new(34.0, 44.0));
            corner.set_size(Some(config.width as f32 - 80.0), Some(config.height as f32));
            let midnight = Midnight::new(&gpu.device, format);
            let black = Dark::new(&gpu.device, format);
            let pcm = self.pcm.get_mut(n).and_then(Option::take);
            let Some(pcm) = pcm else {
                tracing::warn!(screen = n, "screens: no audio for this screen");
                continue;
            };
            self.screens.push((
                window.id(),
                Screen {
                    output: n,
                    fills: (!out.beside_decks).then_some(out.monitor),
                    stale: false,
                    freshened: Instant::now(),
                    shown: Instant::now(),
                    surface,
                    config,
                    engine,
                    scenes,
                    rest: self.idle.map_or_else(Rest::default, |_| Rest::resting()),
                    latency_ms: out.latency_ms,
                    clock: BeatClock::new(),
                    prefetch,
                    load_time,
                    pcm,
                    pcm_buf: Vec::new(),
                    tone: Tone::default(),
                    drawn: Instant::now(),
                    atlas,
                    text,
                    viewport,
                    corner,
                    midnight,
                    black,
                    frame: 0,
                    window,
                },
            ));
        }
        tracing::info!(open = self.screens.len(), "screens: open");
    }

    fn draw(&mut self, id: WindowId) {
        let Some(gpu) = self.gpu.as_ref() else { return };
        let Some(i) = self.screens.iter().position(|(w, _)| *w == id) else {
            return;
        };
        let live = self.shared.live.load_full();
        let now = clock::now();
        // Said as it is when the screen shows it: a television is late.
        let late = TimeDelta::microseconds((self.screens[i].1.latency_ms * 1_000.0) as i64);
        let ov = overlay(&live, now + late, self.shared.midnight);
        let (read, mixer) = (self.shared.snapshot.load(), self.shared.mixer.load());
        let snap = mixer.led(&read);
        let instant = Instant::now();
        let time = self.start.elapsed().as_secs_f64();
        let library = &self.library;
        let s = &mut self.screens[i].1;

        // The scene: fed, changed with the music, drawn.
        s.pcm_buf.clear();
        while let Ok(x) = s.pcm.pop() {
            s.pcm_buf.push(x);
        }
        s.clock.read(instant, reading(&snap));
        // What the decks play moves the scenes, as it will be when the screen
        // shows it; with nothing on them, the room's sound as captured does.
        let since = instant.duration_since(s.drawn).min(LONGEST_FRAME);
        s.drawn = instant;
        let playing = self.shared.playing.load();
        let parts = mix::parts(&snap, &mixer, &playing);
        let beat = s.clock.beat_at(instant).zip(s.clock.bpm());
        if let Some((b, bpm)) = beat.filter(|_| !parts.is_empty()) {
            let rate = self.shared.sample_rate;
            let n = (since.as_secs_f64() * f64::from(rate)).round() as usize;
            let ahead = b + s.latency_ms * bpm / 60_000.0;
            s.pcm_buf.clear();
            s.tone.sound(
                (ahead, bpm),
                rate,
                n,
                |b| mix::at(&parts, b),
                &mut s.pcm_buf,
            );
        }
        if let Some(e) = s.engine.as_mut() {
            if !s.pcm_buf.is_empty() {
                e.push_pcm_f32(&s.pcm_buf, 1);
            }
        }
        // To black before a drop, but not under midnight's own picture.
        let down = beat
            .filter(|_| !matches!(ov, Overlay::Midnight { .. }))
            .map_or(0.0, |(b, bpm)| {
                let seen = b + s.latency_ms * bpm / 60_000.0;
                dark(&snap, &mixer, &playing, seen)
            });
        // The change begins early by the screen's lag and by how long its
        // loads take, so the new scene is up when the section is.
        let lead_ms = s.latency_ms + s.load_time.lead_ms();
        let on_air = beat.zip(snap.on_air());
        let turn = match self.idle {
            Some(_) => s.rest.look(on_air.is_some(), time),
            None => Turn::None,
        };
        let idle = self.idle.filter(|_| turn == Turn::Rest);
        if let Some((i, e)) = idle.zip(s.engine.as_mut()) {
            load_idle(&library[i], e, Transition::Soft { seconds: COMES_S });
        }
        if let Some(((b, bpm), air)) = on_air {
            let track = playing
                .iter()
                .find(|p| Some(&p.track) == air.track.as_ref());
            let track = track.map(Arc::as_ref);
            let (beat_s, seen) = (60.0 / bpm, b + lead_ms * bpm / 60_000.0);
            let m = moment(track, seen);
            let change = s.scenes.at(library, &m, time, beat_s);
            let change = change.or((turn == Turn::Wake).then_some(How::Fade(4.0)));
            if let Some((how, e)) = change.zip(s.engine.as_mut()) {
                let transition = match how {
                    How::Cut => Transition::Cut,
                    How::Fade(beats) => Transition::Soft {
                        seconds: beats * beat_s,
                    },
                };
                load(
                    library,
                    e,
                    &mut s.scenes,
                    &m,
                    transition,
                    &mut s.prefetch,
                    &mut s.load_time,
                );
                s.prefetch = next_change(&m, seen).and_then(|then| {
                    let at = time + (then - seen) * beat_s;
                    let n = s.scenes.next(library, &moment(track, then), at, beat_s)?;
                    Some(Prefetch::start(n, library[n].path.clone()))
                });
            }
        }

        // ZenJ's layer.
        let (w, h) = (s.config.width as f32, s.config.height as f32);
        let attrs = Attrs::new().family(Family::SansSerif);
        let lines: &[String] = match &ov {
            Overlay::Corner(lines) => lines,
            Overlay::Midnight { words, to_s } => {
                s.midnight.prepare(
                    (&gpu.device, &gpu.queue),
                    (&mut self.fonts, &mut self.swash),
                    words,
                    *to_s,
                    (s.config.width, s.config.height),
                );
                &[]
            }
        };
        s.corner
            .set_text(&lines.join("\n"), &attrs, Shaping::Advanced, None);
        s.corner.shape_until_scroll(&mut self.fonts, false);
        s.viewport.update(
            &gpu.queue,
            Resolution {
                width: s.config.width,
                height: s.config.height,
            },
        );

        if let Err(e) = s.text.prepare(
            &gpu.device,
            &gpu.queue,
            &mut self.fonts,
            &mut s.atlas,
            &s.viewport,
            [TextArea {
                buffer: &s.corner,
                left: 40.0,
                top: h - 44.0 * lines.len() as f32 - 48.0,
                scale: 1.0,
                bounds: TextBounds {
                    left: 0,
                    top: 0,
                    right: w as i32,
                    bottom: h as i32,
                },
                default_color: Color::rgb(255, 255, 255),
                custom_glyphs: &[],
            }],
            &mut self.swash,
        ) {
            tracing::debug!("screens: text: {e}");
        }

        s.freshen(gpu, instant);
        let got = match s.surface.get_current_texture() {
            CurrentSurfaceTexture::Success(f) => Ok(f),
            // Shown as it is: the surface is fitted to the display after it.
            CurrentSurfaceTexture::Suboptimal(f) => {
                s.stale = true;
                Ok(f)
            }
            CurrentSurfaceTexture::Outdated => {
                s.stale = true;
                Err("outdated")
            }
            CurrentSurfaceTexture::Lost => Err("lost"),
            CurrentSurfaceTexture::Timeout => Err("timed out"),
            CurrentSurfaceTexture::Occluded => Err("occluded"),
            CurrentSurfaceTexture::Validation => Err("not valid"),
        };
        let frame = match got {
            Ok(f) => {
                s.shown = instant;
                f
            }
            Err(why) => {
                // A window that has shown nothing for a while is given
                // another surface, whatever is said to be wrong with this one.
                if instant.duration_since(s.shown) >= STUCK {
                    tracing::warn!(
                        why,
                        "screens: a window shows nothing; its surface is made again"
                    );
                    s.shown = instant;
                    s.resurface(gpu);
                }
                return;
            }
        };
        let view = frame.texture.create_view(&TextureViewDescriptor::default());
        let mut enc = gpu
            .device
            .create_command_encoder(&CommandEncoderDescriptor {
                label: Some("zenj-screen"),
            });
        let scene_drawn = match s.engine.as_mut() {
            Some(e) => {
                e.render(
                    &mut enc,
                    &view,
                    FrameClock {
                        time,
                        frame: s.frame,
                    },
                );
                true
            }
            None => false,
        };
        s.frame = s.frame.wrapping_add(1);
        {
            let mut pass = enc.begin_render_pass(&RenderPassDescriptor {
                label: Some("zenj-overlay"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Operations {
                        load: if scene_drawn {
                            LoadOp::Load
                        } else {
                            LoadOp::Clear(Fill::BLACK)
                        },
                        store: StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            if matches!(ov, Overlay::Midnight { .. }) {
                s.midnight.render(&mut pass);
            }
            if let Err(e) = s.text.render(&s.atlas, &s.viewport, &mut pass) {
                tracing::debug!("screens: text: {e}");
            }
            s.black.render(&mut pass, down);
        }
        gpu.queue.submit(Some(enc.finish()));
        gpu.queue.present(frame);
        s.atlas.trim();
    }
}

impl ApplicationHandler for Screens {
    fn resumed(&mut self, el: &ActiveEventLoop) {
        if self.screens.is_empty() {
            self.begin(el);
        }
    }

    fn window_event(&mut self, el: &ActiveEventLoop, id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::RedrawRequested => self.guarded(el, |s| s.draw(id)),
            WindowEvent::Resized(size) => self.guarded(el, |all| {
                let Some(gpu) = all.gpu.as_ref() else { return };
                if let Some((_, s)) = all.screens.iter_mut().find(|(w, _)| *w == id) {
                    s.sized(gpu, size);
                }
            }),
            // The screens close only with the process: a stray close on the
            // party's monitors is not obeyed.
            WindowEvent::CloseRequested => {}
            _ => {}
        }
    }

    fn about_to_wait(&mut self, el: &ActiveEventLoop) {
        if let Some(due) = self.again.due() {
            if Instant::now() < due {
                el.set_control_flow(ControlFlow::WaitUntil(due));
                return;
            }
            self.begin(el);
        }
        if self.fitted.elapsed() >= FIT {
            self.fitted = Instant::now();
            self.fit(el);
        }
        for (_, s) in &self.screens {
            s.window.request_redraw();
        }
    }
}

#[cfg(all(test, windows))]
mod tests {
    use std::path::PathBuf;

    use winit::event_loop::EventLoop;
    use winit::platform::windows::EventLoopBuilderExtWindows;

    use super::*;
    use crate::config::ScreenCfg;

    /// The device taken away, then a frame that panics; it ends once frames
    /// are drawn again after each.
    struct Faults {
        screens: Screens,
        done: usize,
        began: Instant,
    }

    impl ApplicationHandler for Faults {
        fn resumed(&mut self, el: &ActiveEventLoop) {
            self.screens.resumed(el);
        }

        fn window_event(&mut self, el: &ActiveEventLoop, id: WindowId, event: WindowEvent) {
            self.screens.window_event(el, id, event);
        }

        fn about_to_wait(&mut self, el: &ActiveEventLoop) {
            self.screens.about_to_wait(el);
            assert!(self.began.elapsed().as_secs() < 120, "never drawn again");
            if self
                .screens
                .screens
                .first()
                .is_none_or(|(_, s)| s.frame < 20)
            {
                return;
            }
            match self.done {
                0 => self.screens.gpu.as_ref().unwrap().device.destroy(),
                1 => self.screens.guarded(el, |_| panic!("a frame's fault")),
                _ => return el.exit(),
            }
            // Drawn again is a new window's frames, not the old one's.
            for (_, s) in &mut self.screens.screens {
                s.frame = 0;
            }
            self.done += 1;
        }
    }

    /// **The screens come back on a new device after the driver takes theirs
    /// away, and after a frame that panics**, and the process goes on.
    ///
    /// Covers the first monitor for some seconds; needs a display and a card.
    #[test]
    #[ignore]
    fn the_screens_come_back_after_a_fault() {
        let cfg = ScreensCfg {
            presets: PathBuf::new(),
            list: PathBuf::new(),
            figures: PathBuf::new(),
            textures: PathBuf::new(),
            idle: None,
            outputs: vec![ScreenCfg {
                monitor: 0,
                latency_ms: 0.0,
                beside_decks: false,
            }],
        };
        let shared = Shared {
            live: Arc::default(),
            snapshot: Arc::new(ArcSwap::from_pointee(Snapshot::blind("none"))),
            playing: Arc::default(),
            mixer: Arc::default(),
            midnight: Local::now(),
            sample_rate: 48_000,
            stop: Arc::default(),
        };
        let pcm = vec![rtrb::RingBuffer::new(1).1];
        let mut faults = Faults {
            screens: Screens::new(cfg, shared, pcm),
            done: 0,
            began: Instant::now(),
        };
        let el = EventLoop::builder().with_any_thread(true).build().unwrap();
        el.run_app(&mut faults).unwrap();
        assert_eq!(faults.done, 2);
        assert!(faults.screens.again.due().is_none());
    }
}
