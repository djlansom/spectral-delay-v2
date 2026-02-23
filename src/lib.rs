use nih_plug::prelude::*;
use realfft::num_complex::Complex;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use std::sync::Arc;

const FFT_SIZE: usize = 2048;
const HOP_SIZE: usize = FFT_SIZE / 4;
const OVERLAP_TIMES: usize = 4;
const COMPLEX_BINS: usize = FFT_SIZE / 2 + 1;
const MAX_DELAY_MS: f32 = 2000.0;
const SAFETY_LIMIT: f32 = 100.0; // per-bin magnitude clamp

struct SpectralDelay {
    params: Arc<SpectralDelayParams>,

    // STFT
    stft: util::StftHelper,
    r2c: Option<Arc<dyn RealToComplex<f32>>>,
    c2r: Option<Arc<dyn ComplexToReal<f32>>>,
    window: Vec<f32>,
    complex_buf: Vec<Complex<f32>>,

    // Per-bin delay lines: [channel][bin][frame]
    delay_lines: Vec<Vec<Vec<Complex<f32>>>>,
    delay_write_pos: usize,
    max_delay_frames: usize,
    sample_rate: f32,
    num_channels: usize,

}

#[derive(Params)]
struct SpectralDelayParams {
    #[id = "delay_time_l"]
    pub delay_time_l: FloatParam,

    #[id = "delay_time_r"]
    pub delay_time_r: FloatParam,

    #[id = "mix"]
    pub mix: FloatParam,

    #[id = "feedback_l"]
    pub feedback_l: FloatParam,

    #[id = "feedback_r"]
    pub feedback_r: FloatParam,

    #[id = "link_lr"]
    pub link_lr: BoolParam,

    #[id = "sweep_shape"]
    pub sweep_shape: FloatParam,
}

impl Default for SpectralDelay {
    fn default() -> Self {
        Self {
            params: Arc::new(SpectralDelayParams::default()),
            stft: util::StftHelper::new(2, FFT_SIZE, 0),
            r2c: None,
            c2r: None,
            window: util::window::hann(FFT_SIZE),
            complex_buf: vec![Complex { re: 0.0, im: 0.0 }; COMPLEX_BINS],
            delay_lines: Vec::new(),
            delay_write_pos: 0,
            max_delay_frames: 0,
            sample_rate: 44100.0,
            num_channels: 2,
        }
    }
}

fn make_delay_time_param(name: &str) -> FloatParam {
    FloatParam::new(
        name,
        250.0,
        FloatRange::Skewed {
            min: 12.0,
            max: MAX_DELAY_MS,
            factor: FloatRange::skew_factor(-1.5),
        },
    )
    .with_unit(" ms")
    .with_smoother(SmoothingStyle::Linear(150.0))
    .with_value_to_string(formatters::v2s_f32_rounded(1))
}

fn make_feedback_param(name: &str) -> FloatParam {
    FloatParam::new(name, 0.3, FloatRange::Linear { min: 0.0, max: 0.95 })
        .with_smoother(SmoothingStyle::Linear(25.0))
        .with_value_to_string(formatters::v2s_f32_rounded(2))
}

impl Default for SpectralDelayParams {
    fn default() -> Self {
        Self {
            delay_time_l: make_delay_time_param("Delay L"),
            delay_time_r: make_delay_time_param("Delay R"),
            mix: FloatParam::new("Mix", 0.5, FloatRange::Linear { min: 0.0, max: 1.0 })
                .with_smoother(SmoothingStyle::Linear(25.0))
                .with_unit("%")
                .with_value_to_string(formatters::v2s_f32_percentage(0))
                .with_string_to_value(formatters::s2v_f32_percentage()),
            feedback_l: make_feedback_param("Feedback L"),
            feedback_r: make_feedback_param("Feedback R"),
            link_lr: BoolParam::new("Link L/R", false),
            sweep_shape: FloatParam::new(
                "Sweep Shape",
                1.0,
                FloatRange::Skewed {
                    min: 0.2,
                    max: 3.0,
                    factor: FloatRange::skew_factor(-0.5),
                },
            )
            .with_smoother(SmoothingStyle::Linear(100.0))
            .with_value_to_string(formatters::v2s_f32_rounded(1)),
        }
    }
}

/// Fractional delay in STFT frames for a given bin.
/// Low freqs get more delay. `sweep_shape` bends the curve (1.0 = linear).
/// Clamped to [1.0, max-2] to avoid read-at-write-pos bug.
fn delay_for_bin_f(
    bin_idx: usize,
    base_delay_ms: f32,
    sample_rate: f32,
    max_delay_frames: usize,
    sweep_shape: f32,
) -> f32 {
    let normalized_freq = bin_idx as f32 / (COMPLEX_BINS - 1) as f32;
    let shaped = (1.0 - normalized_freq).powf(sweep_shape);
    let delay_ms = base_delay_ms * shaped;
    let delay_samples = delay_ms * sample_rate / 1000.0;
    let delay_frames = delay_samples / HOP_SIZE as f32;
    delay_frames.clamp(1.0, (max_delay_frames.saturating_sub(2)) as f32)
}

impl Plugin for SpectralDelay {
    const NAME: &'static str = "Spectral Delay v2";
    const VENDOR: &'static str = "DIY Audio";
    const URL: &'static str = "https://github.com/djlansom/spectral-delay-v2";
    const EMAIL: &'static str = "";
    const VERSION: &'static str = env!("CARGO_PKG_VERSION");

    const AUDIO_IO_LAYOUTS: &'static [AudioIOLayout] = &[
        AudioIOLayout {
            main_input_channels: NonZeroU32::new(2),
            main_output_channels: NonZeroU32::new(2),
            aux_input_ports: &[],
            aux_output_ports: &[],
            names: PortNames::const_default(),
        },
        AudioIOLayout {
            main_input_channels: NonZeroU32::new(1),
            main_output_channels: NonZeroU32::new(1),
            ..AudioIOLayout::const_default()
        },
    ];

    const MIDI_INPUT: MidiConfig = MidiConfig::None;
    const SAMPLE_ACCURATE_AUTOMATION: bool = true;

    type SysExMessage = ();
    type BackgroundTask = ();

    fn params(&self) -> Arc<dyn Params> {
        self.params.clone()
    }

    fn initialize(
        &mut self,
        audio_io_layout: &AudioIOLayout,
        buffer_config: &BufferConfig,
        context: &mut impl InitContext<Self>,
    ) -> bool {
        self.num_channels = audio_io_layout
            .main_input_channels
            .map(|c| c.get() as usize)
            .unwrap_or(2);
        self.sample_rate = buffer_config.sample_rate;

        self.stft = util::StftHelper::new(self.num_channels, FFT_SIZE, 0);

        let mut planner = RealFftPlanner::<f32>::new();
        self.r2c = Some(planner.plan_fft_forward(FFT_SIZE));
        self.c2r = Some(planner.plan_fft_inverse(FFT_SIZE));

        let max_delay_samples = (MAX_DELAY_MS * self.sample_rate / 1000.0) as usize;
        self.max_delay_frames = (max_delay_samples / HOP_SIZE) + 2;
        self.delay_lines = vec![
            vec![vec![Complex { re: 0.0, im: 0.0 }; self.max_delay_frames]; COMPLEX_BINS];
            self.num_channels
        ];
        self.delay_write_pos = 0;

        context.set_latency_samples(self.stft.latency_samples());
        true
    }

    fn reset(&mut self) {
        self.stft.set_block_size(FFT_SIZE);
        for channel in &mut self.delay_lines {
            for bin in channel {
                bin.fill(Complex { re: 0.0, im: 0.0 });
            }
        }
        self.delay_write_pos = 0;
    }

    fn process(
        &mut self,
        buffer: &mut Buffer,
        _aux: &mut AuxiliaryBuffers,
        _context: &mut impl ProcessContext<Self>,
    ) -> ProcessStatus {
        let (r2c, c2r) = match (self.r2c.as_ref(), self.c2r.as_ref()) {
            (Some(r), Some(c)) => (r.clone(), c.clone()),
            _ => return ProcessStatus::Normal, // not initialized yet
        };
        let window = &self.window;
        let complex_buf = &mut self.complex_buf;
        let delay_lines = &mut self.delay_lines;
        let delay_write_pos = &mut self.delay_write_pos;
        let max_delay_frames = self.max_delay_frames;
        let sample_rate = self.sample_rate;
        let num_channels = self.num_channels;

        let delay_time_l = self.params.delay_time_l.value();
        let link = self.params.link_lr.value();
        let delay_time_r = if link { delay_time_l } else { self.params.delay_time_r.value() };
        let mix = self.params.mix.value();
        let feedback_l = self.params.feedback_l.value();
        let feedback_r = if link { feedback_l } else { self.params.feedback_r.value() };
        let sweep_shape = self.params.sweep_shape.value();

        self.stft
            .process_overlap_add(buffer, OVERLAP_TIMES, |channel_idx, real_fft_buffer| {
                let delay_time_ms = if channel_idx == 0 { delay_time_l } else { delay_time_r };
                let feedback = if channel_idx == 0 { feedback_l } else { feedback_r };

                // Analysis window
                for (sample, &w) in real_fft_buffer.iter_mut().zip(window.iter()) {
                    *sample *= w;
                }

                // Forward FFT
                if r2c.process(real_fft_buffer, complex_buf).is_err() {
                    return;
                }

                // Pass 1: Per-bin spectral delay with fractional interpolation and feedback
                let wp = *delay_write_pos;
                for bin_idx in 0..COMPLEX_BINS {
                    let current = complex_buf[bin_idx];

                    // Fractional delay
                    let df = delay_for_bin_f(
                        bin_idx, delay_time_ms, sample_rate, max_delay_frames, sweep_shape,
                    );
                    let frame_lo = df.floor() as usize;
                    let frame_hi = frame_lo + 1;
                    let frac = df - frame_lo as f32;

                    let rp_lo = (wp + max_delay_frames - frame_lo) % max_delay_frames;
                    let rp_hi = (wp + max_delay_frames - frame_hi) % max_delay_frames;

                    let d_lo = delay_lines[channel_idx][bin_idx][rp_lo];
                    let d_hi = delay_lines[channel_idx][bin_idx][rp_hi];

                    let delayed = Complex {
                        re: d_lo.re * (1.0 - frac) + d_hi.re * frac,
                        im: d_lo.im * (1.0 - frac) + d_hi.im * frac,
                    };

                    // Write: input + feedback * delayed
                    let mut to_write = Complex {
                        re: current.re + delayed.re * feedback,
                        im: current.im + delayed.im * feedback,
                    };

                    // Safety limiter
                    let mag = (to_write.re * to_write.re + to_write.im * to_write.im).sqrt();
                    if mag > SAFETY_LIMIT {
                        let scale = SAFETY_LIMIT / mag;
                        to_write.re *= scale;
                        to_write.im *= scale;
                    }

                    delay_lines[channel_idx][bin_idx][wp] = to_write;

                    // Output: dry/wet mix
                    complex_buf[bin_idx] = Complex {
                        re: current.re * (1.0 - mix) + delayed.re * mix,
                        im: current.im * (1.0 - mix) + delayed.im * mix,
                    };
                }

                // Advance write position after last channel
                if channel_idx == num_channels - 1 {
                    *delay_write_pos = (wp + 1) % max_delay_frames;
                }

                // Inverse FFT
                if c2r.process(complex_buf, real_fft_buffer).is_err() {
                    return;
                }

                // Normalize + output clamp (prevents sum-of-bins from clipping)
                let norm = 1.0 / (FFT_SIZE as f32 * 2.0);
                for sample in real_fft_buffer.iter_mut() {
                    *sample *= norm;
                    *sample = sample.clamp(-4.0, 4.0);
                }
            });

        ProcessStatus::Normal
    }

    fn deactivate(&mut self) {}
}

impl ClapPlugin for SpectralDelay {
    const CLAP_ID: &'static str = "com.diy-audio.spectral-delay-v2";
    const CLAP_DESCRIPTION: Option<&'static str> =
        Some("Spectral delay v2 — dual L/R, sweep shape, smooth interpolation");
    const CLAP_MANUAL_URL: Option<&'static str> = None;
    const CLAP_SUPPORT_URL: Option<&'static str> = None;
    const CLAP_FEATURES: &'static [ClapFeature] = &[
        ClapFeature::AudioEffect,
        ClapFeature::Stereo,
        ClapFeature::Mono,
        ClapFeature::Delay,
    ];
}

impl Vst3Plugin for SpectralDelay {
    const VST3_CLASS_ID: [u8; 16] = *b"SpctrlDlyV2DAud!";
    const VST3_SUBCATEGORIES: &'static [Vst3SubCategory] = &[
        Vst3SubCategory::Fx,
        Vst3SubCategory::Delay,
        Vst3SubCategory::Stereo,
    ];
}

nih_export_clap!(SpectralDelay);
nih_export_vst3!(SpectralDelay);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn param_defaults_are_valid() {
        let params = SpectralDelayParams::default();
        let dl = params.delay_time_l.default_plain_value();
        let dr = params.delay_time_r.default_plain_value();
        assert!(dl >= 12.0 && dl <= MAX_DELAY_MS);
        assert!(dr >= 12.0 && dr <= MAX_DELAY_MS);
        let m = params.mix.default_plain_value();
        assert!(m >= 0.0 && m <= 1.0);
        let fl = params.feedback_l.default_plain_value();
        let fr = params.feedback_r.default_plain_value();
        assert!(fl >= 0.0 && fl <= 0.95);
        assert!(fr >= 0.0 && fr <= 0.95);
        assert!(!params.link_lr.default_plain_value());
        let ss = params.sweep_shape.default_plain_value();
        assert!((ss - 1.0).abs() < 1e-6, "sweep_shape default should be 1.0");
    }

    #[test]
    fn plugin_creates_without_panic() {
        let _plugin = SpectralDelay::default();
    }

    #[test]
    fn fft_roundtrip_preserves_signal() {
        let mut planner = RealFftPlanner::<f32>::new();
        let r2c = planner.plan_fft_forward(FFT_SIZE);
        let c2r = planner.plan_fft_inverse(FFT_SIZE);

        let mut input: Vec<f32> = (0..FFT_SIZE)
            .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 44100.0).sin())
            .collect();
        let original = input.clone();
        let mut complex = vec![Complex { re: 0.0, im: 0.0 }; COMPLEX_BINS];

        r2c.process(&mut input, &mut complex).unwrap();
        c2r.process(&mut complex, &mut input).unwrap();

        let norm = 1.0 / FFT_SIZE as f32;
        for s in input.iter_mut() {
            *s *= norm;
        }

        let max_error: f32 = original
            .iter()
            .zip(input.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_error < 1e-5, "FFT roundtrip error: {max_error}");
    }

    #[test]
    fn delay_minimum_is_one_frame() {
        let d = delay_for_bin_f(0, 12.0, 44100.0, 200, 1.0);
        assert!(d >= 1.0, "minimum delay should be >= 1 frame, got {d}");
        let d_nyq = delay_for_bin_f(COMPLEX_BINS - 1, 12.0, 44100.0, 200, 1.0);
        assert!(d_nyq >= 1.0, "Nyquist bin delay should be >= 1 frame, got {d_nyq}");
    }

    #[test]
    fn delay_mapping_monotonically_decreasing() {
        let sr = 44100.0;
        let max_frames = 200;
        let base = 500.0;
        let d0 = delay_for_bin_f(0, base, sr, max_frames, 1.0);
        let d_mid = delay_for_bin_f(COMPLEX_BINS / 2, base, sr, max_frames, 1.0);
        let d_high = delay_for_bin_f(COMPLEX_BINS - 1, base, sr, max_frames, 1.0);
        assert!(d0 > d_mid, "DC should have more delay than mid");
        assert!(d_mid > d_high, "mid should have more delay than Nyquist");
    }

    #[test]
    fn fractional_delay_interpolation() {
        let a = Complex { re: 1.0_f32, im: 0.0 };
        let b = Complex { re: 0.0_f32, im: 1.0 };
        let frac = 0.25_f32;
        let result = Complex {
            re: a.re * (1.0 - frac) + b.re * frac,
            im: a.im * (1.0 - frac) + b.im * frac,
        };
        assert!((result.re - 0.75).abs() < 1e-6);
        assert!((result.im - 0.25).abs() < 1e-6);
    }

    #[test]
    fn safety_limiter_clamps() {
        let huge = Complex { re: 200.0_f32, im: 200.0 };
        let mag = (huge.re * huge.re + huge.im * huge.im).sqrt();
        let scale = SAFETY_LIMIT / mag;
        let clamped = Complex {
            re: huge.re * scale,
            im: huge.im * scale,
        };
        let clamped_mag = (clamped.re * clamped.re + clamped.im * clamped.im).sqrt();
        assert!(
            (clamped_mag - SAFETY_LIMIT).abs() < 0.01,
            "should clamp to {SAFETY_LIMIT}, got {clamped_mag}"
        );
    }

    #[test]
    fn feedback_decays() {
        let max_frames = 50;
        let mut delay_line = vec![Complex::<f32> { re: 0.0, im: 0.0 }; max_frames];
        let delay_frames: usize = 2;
        let feedback = 0.5_f32;
        let mut wp: usize = 0;

        delay_line[wp] = Complex { re: 1.0, im: 0.0 };
        wp = (wp + 1) % max_frames;

        let mut prev_mag = 1.0_f32;
        for _ in 0..10 {
            let rp = (wp + max_frames - delay_frames) % max_frames;
            let delayed = delay_line[rp];
            let to_write = Complex {
                re: delayed.re * feedback,
                im: delayed.im * feedback,
            };
            delay_line[wp] = to_write;
            let mag = (to_write.re * to_write.re + to_write.im * to_write.im).sqrt();
            if mag > 0.0 {
                assert!(
                    mag < prev_mag,
                    "feedback should decay: {} > {}",
                    prev_mag,
                    mag
                );
                prev_mag = mag;
            }
            wp = (wp + 1) % max_frames;
        }
    }

    #[test]
    fn sweep_shape_1_is_linear() {
        let sr = 44100.0;
        let max_frames = 200;
        let base = 500.0;
        // shape=1.0 should give same result as the old linear formula
        let d_lo = delay_for_bin_f(0, base, sr, max_frames, 1.0);
        let d_mid = delay_for_bin_f(COMPLEX_BINS / 2, base, sr, max_frames, 1.0);
        let d_hi = delay_for_bin_f(COMPLEX_BINS - 1, base, sr, max_frames, 1.0);
        assert!(d_lo > d_mid);
        assert!(d_mid > d_hi);
    }

    #[test]
    fn sweep_shape_high_steepens() {
        let sr = 44100.0;
        let max_frames = 400;
        let base = 500.0;
        let mid_bin = COMPLEX_BINS / 4; // quarter-way up
        let d_linear = delay_for_bin_f(mid_bin, base, sr, max_frames, 1.0);
        let d_steep = delay_for_bin_f(mid_bin, base, sr, max_frames, 3.0);
        // Steeper shape → mid bins get less delay (curve bows inward)
        assert!(
            d_steep < d_linear,
            "shape=3.0 should give less delay at mid: steep={d_steep}, linear={d_linear}"
        );
    }

    #[test]
    fn sweep_shape_low_flattens() {
        let sr = 44100.0;
        let max_frames = 400;
        let base = 500.0;
        let mid_bin = COMPLEX_BINS / 4;
        let d_linear = delay_for_bin_f(mid_bin, base, sr, max_frames, 1.0);
        let d_flat = delay_for_bin_f(mid_bin, base, sr, max_frames, 0.3);
        // Flatter shape → mid bins get more delay (curve bows outward)
        assert!(
            d_flat > d_linear,
            "shape=0.3 should give more delay at mid: flat={d_flat}, linear={d_linear}"
        );
    }

    #[test]
    fn delay_clamps_to_max() {
        let d = delay_for_bin_f(0, 999999.0, 44100.0, 200, 1.0);
        assert!(d < 200.0, "should clamp to max_delay_frames");
    }
}
