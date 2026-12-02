#include "spatial.hpp"
#include "hrir_ku100.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <unistd.h>

namespace ally {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr float kSilence = 1e-5f;
constexpr double kSurroundHold = 1.0;
constexpr float kAmbienceDelaySec = 0.015f;
constexpr float kRoomSeconds = 0.45f;
constexpr float kSurroundTrim = 0.65313055f;       // 10^(-3.7/20)
constexpr float kStereoTrim = 1.6595869f;          // 10^(+4.4/20)
constexpr float kSpeakerTrimStereo = 0.7762471f;   // 10^(-2.2/20)
constexpr float kSpeakerTrimSurround = 0.3981072f; // 10^(-8.0/20)

#ifdef ALLY_ENABLE_NPU
// /data/adb is 0700 root:root so audiohalservice (uid=audioserver) cannot traverse it.
// post-fs-data.sh stages the model into the already bind-mounted /vendor/lib64/soundfx
// directory alongside liballysoundaidl.so and libonnxruntime.so. The module ships the
// split form (vocals_backbone.onnx + vocals_dsp.bin, see tools/make_cpu_model.py);
// PipelinedVocals picks it up next to this path, a full vocals.onnx works as well.
const char* vocals_model_path() {
    return "/vendor/lib64/soundfx/vocals.onnx";
}
// Podcast / audiobook model. A speech model can be dropped in as speech.onnx without
// touching the code; until then the vocal separator does the job.
const char* speech_model_path() {
    static const char* cached = nullptr;
    if (cached == nullptr) {
        // /data/adb is not traversable by audioserver, so only the staged copy counts.
        cached = (access("/vendor/lib64/soundfx/speech.onnx", R_OK) == 0)
                     ? "/vendor/lib64/soundfx/speech.onnx"
                     : vocals_model_path();
    }
    return cached;
}
#endif
constexpr float kGlassesBassGain = 0.2589254f;     // 10^(2.0/20) - 1
// The coherence upmix conserves energy, while the passive matrix adds extra side
// copies; this makeup keeps the toggle loudness-matched (music, all presets and
// devices within about +-1 dB).
constexpr float kUpmixMakeup = 1.3182567f;  // 10^(2.4/20)

struct ProfileParams {
    float dialogue;
    float room;
    float rt60;
    bool compress;
    float side_gain;
    float rear_gain;
};

ProfileParams get_profile_params(Profile p) {
    switch (p) {
        case Profile::Movie:
            // Listener in the middle of a warm cinema hall (0.40s, 0.21 mix): clear
            // forward dialogue and front stage seamlessly wrapped in theater acoustics.
            return {1.2589254f, 0.21f, 0.40f, true, 0.44f, 0.36f};
        case Profile::Music:
            // Smooth, enveloping concert hall (0.42s, 0.24 mix). Center (0°) is trimmed
            // to 0.80 (-1.9 dB) to compensate for binaural 0° summation and frontal pinna
            // gain so lead vocals sit naturally with the band instead of spiking on high notes.
            return {0.80f, 0.24f, 0.42f, false, 0.34f, 0.24f};
        case Profile::Speech:
            // Podcast / audiobook: dry by default (reverb_podcast off), subtle studio
            // room only if the user explicitly enables podcast reverb.
            return {1.32f, 0.05f, 0.16f, true, 0.16f, 0.08f};
        case Profile::Game:
        default:
            // Tight, natural 3D room (0.28s, 0.17 mix) for out-of-head spatial awareness.
            return {1.0f, 0.17f, 0.28f, false, 0.40f, 0.32f};
    }
}

std::vector<float> convolve_poly(const std::vector<float>& a, const std::vector<float>& b) {
    std::vector<float> out(a.size() + b.size() - 1, 0.0f);
    for (size_t i = 0; i < a.size(); ++i) {
        for (size_t j = 0; j < b.size(); ++j) {
            out[i + j] += a[i] * b[j];
        }
    }
    return out;
}

// Deterministic xorshift32 PRNG + Box-Muller for synthetic room tail.
class Rng {
public:
    explicit Rng(uint32_t seed) : state_(seed ? seed : 1) {}
    uint32_t next_u32() {
        uint32_t x = state_;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        state_ = x;
        return x;
    }
    float uniform(float lo, float hi) {
        float t = static_cast<float>(next_u32() & 0xFFFFFF) / static_cast<float>(0x1000000);
        return lo + t * (hi - lo);
    }
    float normal() {
        float u1 = std::max(1e-7f, uniform(0.0f, 1.0f));
        float u2 = uniform(0.0f, 1.0f);
        return std::sqrt(-2.0f * std::log(u1)) * std::cos(2.0f * static_cast<float>(kPi) * u2);
    }

private:
    uint32_t state_;
};

std::vector<float> generate_room_response(float rt60, float sample_rate, uint32_t seed, int& out_length) {
    // Trim the impulse where the tail drops ~45 dB below peak (~0.75 * rt60, capped
    // at kRoomSeconds). Saves 30-65% of partitioned-convolution CPU with no audible change.
    const float secs = std::clamp(rt60 * 0.75f, 0.14f, kRoomSeconds);
    const int length = static_cast<int>(secs * sample_rate);
    out_length = length;
    std::vector<float> resp(4 * length, 0.0f); // (2 sends, 2 ears, length)

    BiquadFilter low_f, air_f;
    low_f.configure_lowpass_2nd(2500.0f, sample_rate, 1);
    // 2nd-order warm roll-off (3.8 kHz, -12 dB/oct) keeps direct >4 kHz treble 100%
    // pure and natural with zero comb-filter / plastic coloration from room reflections.
    air_f.configure_lowpass_2nd(3800.0f, sample_rate, 1);

    Rng rng(seed);
    std::vector<float> noise(length);
    std::vector<float> low(length);
    std::vector<float> tail(length);

    // Physically paired front-room early reflections (floor, front-side walls, ceiling,
    // back wall). Consistent ITD and ILD across both ears project the soundstage out in
    // front of the listener instead of sounding like uncorrelated diffuse noise.
    struct EarlyRef {
        float delay_s;
        float itd_s;       // positive = arrives at same-side ear first
        float near_gain;
        float far_gain;
        float sign;
    };
    constexpr EarlyRef kEarlyRefs[] = {
        {0.0052f, 0.00000f, 0.78f, 0.78f,  1.0f}, // stage floor bounce (natural front-distance cue)
        {0.0080f, 0.00036f, 0.68f, 0.44f, -1.0f}, // front near side wall
        {0.0110f, 0.00004f, 0.62f, 0.60f,  1.0f}, // front ceiling / canopy
        {0.0140f, -0.00038f, 0.42f, 0.58f, -1.0f}, // front opposite side wall
        {0.0180f, 0.00030f, 0.40f, 0.32f,  1.0f}, // front-side 2nd bounce
        {0.0235f, -0.00024f, 0.28f, 0.32f, -1.0f}, // mid-hall side bounce
        {0.0290f, 0.00008f, 0.24f, 0.22f,  1.0f}, // distant back wall
    };

    double energy_sum = 0.0;
    for (int send = 0; send < 2; ++send) {
        for (int ear = 0; ear < 2; ++ear) {
            low_f.reset();
            air_f.reset();
            for (int i = 0; i < length; ++i) {
                noise[i] = rng.normal();
            }
            low_f.process(noise.data(), low.data(), 0, length);
            for (int i = 0; i < length; ++i) {
                float t = static_cast<float>(i) / sample_rate;
                float high = noise[i] - low[i];
                float d_low = std::exp(-6.91f * t / rt60);
                float d_high = std::exp(-6.91f * t / (rt60 * 0.45f));
                tail[i] = low[i] * d_low + high * d_high;
            }
            for (int i = 0; i < length; ++i) {
                float t = static_cast<float>(i) / sample_rate;
                float onset = std::clamp((t - 0.012f) / 0.022f, 0.0f, 1.0f);
                tail[i] *= onset;
            }
            const bool same_side = (send == ear);
            for (const auto& r : kEarlyRefs) {
                const float ear_delay = r.delay_s + (same_side ? 0.0f : r.itd_s) -
                                        (same_side && r.itd_s < 0.0f ? r.itd_s : 0.0f);
                const float gain = same_side ? r.near_gain : r.far_gain;
                const int idx = std::clamp(static_cast<int>(ear_delay * sample_rate), 1, length - 2);
                // Soft 3-tap micro-diffused early reflection avoids sharp comb-filter spikes.
                const float amp = gain * r.sign * 4.2f;
                tail[idx - 1] += amp * 0.25f;
                tail[idx]     += amp * 0.50f;
                tail[idx + 1] += amp * 0.25f;
            }
            // Filter the complete impulse (including early reflections) so reflections
            // sound warm and acoustic rather than raw unfiltered Dirac clicks.
            air_f.process_inplace(tail.data(), 0, length);
            float* dst = &resp[(send * 2 + ear) * length];
            double path_e = 0.0;
            for (int i = 0; i < length; ++i) {
                dst[i] = tail[i];
                path_e += static_cast<double>(tail[i]) * tail[i];
            }
            energy_sum += path_e;
        }
    }
    float norm = static_cast<float>(std::sqrt(energy_sum / 4.0 + 1e-12));
    for (float& v : resp) {
        v /= norm;
    }
    return resp;
}

// acc += a * b over n complex bins. Written out by hand: std::complex<float>'s
// operator* carries the C99 Annex G NaN/Inf recovery path (__mulsc3), which blocks
// vectorisation and made the partitioned convolution twice as slow.
inline void complex_mac(std::complex<float>* acc, const std::complex<float>* a,
                        const std::complex<float>* b, size_t n) {
    float* __restrict o = reinterpret_cast<float*>(acc);
    const float* __restrict x = reinterpret_cast<const float*>(a);
    const float* __restrict y = reinterpret_cast<const float*>(b);
    for (size_t i = 0; i < n; ++i) {
        const float xr = x[2 * i], xi = x[2 * i + 1];
        const float yr = y[2 * i], yi = y[2 * i + 1];
        o[2 * i] += xr * yr - xi * yi;
        o[2 * i + 1] += xr * yi + xi * yr;
    }
}

} // namespace

// --- BiquadFilter ---

void BiquadFilter::configure_lowpass_2nd(float cutoff_hz, float sample_rate, int channels) {
    double w0 = 2.0 * kPi * cutoff_hz / sample_rate;
    double c = std::cos(w0);
    double s = std::sin(w0);
    double alpha = s / std::sqrt(2.0);
    double a0 = 1.0 + alpha;
    b_ = {
        static_cast<float>(((1.0 - c) * 0.5) / a0),
        static_cast<float>((1.0 - c) / a0),
        static_cast<float>(((1.0 - c) * 0.5) / a0),
    };
    a_ = {1.0f, static_cast<float>((-2.0 * c) / a0), static_cast<float>((1.0 - alpha) / a0)};
    channels_ = channels;
    order_ = 2;
    state_.assign(channels_ * order_, 0.0f);
}

void BiquadFilter::configure_highpass_2nd(float cutoff_hz, float sample_rate, int channels) {
    double w0 = 2.0 * kPi * cutoff_hz / sample_rate;
    double c = std::cos(w0);
    double s = std::sin(w0);
    double alpha = s / std::sqrt(2.0);
    double a0 = 1.0 + alpha;
    b_ = {
        static_cast<float>(((1.0 + c) * 0.5) / a0),
        static_cast<float>(-(1.0 + c) / a0),
        static_cast<float>(((1.0 + c) * 0.5) / a0),
    };
    a_ = {1.0f, static_cast<float>((-2.0 * c) / a0), static_cast<float>((1.0 - alpha) / a0)};
    channels_ = channels;
    order_ = 2;
    state_.assign(channels_ * order_, 0.0f);
}

void BiquadFilter::configure_high_shelf(float freq_hz, float gain_db, float sample_rate,
                                       int channels) {
    const double A = std::pow(10.0, gain_db / 40.0);
    const double w0 = 2.0 * kPi * freq_hz / sample_rate;
    const double c = std::cos(w0);
    const double s = std::sin(w0);
    const double alpha = s / 2.0 * std::sqrt(2.0);
    const double two_sqrt_a_alpha = 2.0 * std::sqrt(A) * alpha;
    const double a0 = (A + 1.0) - (A - 1.0) * c + two_sqrt_a_alpha;
    b_ = {
        static_cast<float>((A * ((A + 1.0) + (A - 1.0) * c + two_sqrt_a_alpha)) / a0),
        static_cast<float>((-2.0 * A * ((A - 1.0) + (A + 1.0) * c)) / a0),
        static_cast<float>((A * ((A + 1.0) + (A - 1.0) * c - two_sqrt_a_alpha)) / a0),
    };
    a_ = {
        1.0f,
        static_cast<float>((2.0 * ((A - 1.0) - (A + 1.0) * c)) / a0),
        static_cast<float>(((A + 1.0) - (A - 1.0) * c - two_sqrt_a_alpha) / a0),
    };
    channels_ = channels;
    order_ = 2;
    state_.assign(channels_ * order_, 0.0f);
}

void BiquadFilter::configure_lowpass_1st(float cutoff_hz, float sample_rate, int channels) {
    double k = std::tan(kPi * cutoff_hz / sample_rate);
    double a0 = 1.0 + k;
    b_ = {static_cast<float>(k / a0), static_cast<float>(k / a0)};
    a_ = {1.0f, static_cast<float>((k - 1.0) / a0)};
    channels_ = channels;
    order_ = 1;
    state_.assign(channels_ * order_, 0.0f);
}

void BiquadFilter::configure_highpass_1st(float cutoff_hz, float sample_rate, int channels) {
    double k = std::tan(kPi * cutoff_hz / sample_rate);
    double a0 = 1.0 + k;
    b_ = {static_cast<float>(1.0 / a0), static_cast<float>(-1.0 / a0)};
    a_ = {1.0f, static_cast<float>((k - 1.0) / a0)};
    channels_ = channels;
    order_ = 1;
    state_.assign(channels_ * order_, 0.0f);
}

void BiquadFilter::reset() {
    std::fill(state_.begin(), state_.end(), 0.0f);
}

void BiquadFilter::process(const float* in, float* out, int ch, int frames) {
    float* z = &state_[ch * order_];
    const int nb = static_cast<int>(b_.size());
    const int na = static_cast<int>(a_.size());
    for (int i = 0; i < frames; ++i) {
        float x = in[i];
        float y = b_[0] * x + (order_ > 0 ? z[0] : 0.0f);
        for (int k = 1; k < order_; ++k) {
            float bk = (k < nb) ? b_[k] : 0.0f;
            float ak = (k < na) ? a_[k] : 0.0f;
            z[k - 1] = z[k] + bk * x - ak * y;
        }
        if (order_ > 0) {
            float blast = (order_ < nb) ? b_[order_] : 0.0f;
            float alast = (order_ < na) ? a_[order_] : 0.0f;
            z[order_ - 1] = blast * x - alast * y;
        }
        out[i] = y;
    }
}

void BiquadFilter::process_inplace(float* buf, int ch, int frames) {
    process(buf, buf, ch, frames);
}

// --- DelayLine ---

void DelayLine::init(int channels, int delay_samples) {
    channels_ = channels;
    delay_ = std::max(1, delay_samples);
    pos_ = 0;
    buffer_.assign(channels_ * delay_, 0.0f);
}

void DelayLine::reset() {
    pos_ = 0;
    std::fill(buffer_.begin(), buffer_.end(), 0.0f);
}

void DelayLine::process(const float* in, float* out, int frames) {
    for (int i = 0; i < frames; ++i) {
        for (int c = 0; c < channels_; ++c) {
            float& slot = buffer_[c * delay_ + pos_];
            float delayed = slot;
            slot = in[c * frames + i];
            out[c * frames + i] = delayed;
        }
        pos_ = (pos_ + 1) % delay_;
    }
}

// --- Convolver ---

void Convolver::init(int sources, int ears, int length, const float* responses, bool diagonal) {
    sources_ = sources;
    ears_ = ears;
    diagonal_ = diagonal;
    parts_ = (length + kHop - 1) / kHop;
    history_head_ = 0;
    const size_t bins = fft_.bins();
    spectra_.assign(parts_ * sources_ * ears_ * bins, {0.0f, 0.0f});
    history_.assign(parts_ * sources_ * bins, {0.0f, 0.0f});
    previous_.assign(sources_ * kHop, 0.0f);
    accum_.assign(ears_ * bins, {0.0f, 0.0f});
    frame_buf_.assign(2 * kHop, 0.0f);
    set_responses(length, responses);
}

void Convolver::set_responses(int length, const float* responses) {
    const size_t bins = fft_.bins();
    std::vector<float> part_buf(2 * kHop, 0.0f);
    for (int s = 0; s < sources_; ++s) {
        for (int e = 0; e < ears_; ++e) {
            const float* src = &responses[(s * ears_ + e) * length];
            for (int p = 0; p < parts_; ++p) {
                std::fill(part_buf.begin(), part_buf.end(), 0.0f);
                int start = p * kHop;
                int count = std::min(kHop, length - start);
                if (count > 0) {
                    std::memcpy(part_buf.data(), src + start, count * sizeof(float));
                }
                std::complex<float>* dst = &spectra_[((p * sources_ + s) * ears_ + e) * bins];
                fft_.forward(part_buf.data(), dst);
            }
        }
    }
}

void Convolver::reset() {
    history_head_ = 0;
    std::fill(history_.begin(), history_.end(), std::complex<float>{0.0f, 0.0f});
    std::fill(previous_.begin(), previous_.end(), 0.0f);
}

void Convolver::process(const float* in, float* out) {
    const size_t bins = fft_.bins();
    // Write the newest FFT into the ring and read older partitions in delay order.
    if (--history_head_ < 0) history_head_ = parts_ - 1;
    const auto history_slot = [&](int part) {
        const int index = history_head_ + part;
        return history_.data() + (index < parts_ ? index : index - parts_) * sources_ * bins;
    };
    auto* newest = history_slot(0);
    for (int s = 0; s < sources_; ++s) {
        std::memcpy(frame_buf_.data(), &previous_[s * kHop], kHop * sizeof(float));
        std::memcpy(frame_buf_.data() + kHop, &in[s * kHop], kHop * sizeof(float));
        std::memcpy(&previous_[s * kHop], &in[s * kHop], kHop * sizeof(float));
        fft_.forward(frame_buf_.data(), newest + s * bins);
    }

    std::fill(accum_.begin(), accum_.end(), std::complex<float>{0.0f, 0.0f});
    if (diagonal_) {
        for (int p = 0; p < parts_; ++p) {
            const auto* history = history_slot(p);
            for (int s = 0; s < sources_; ++s) {
                const auto* h = history + s * bins;
                const auto* sp = &spectra_[((p * sources_ + s) * ears_ + 0) * bins];
                complex_mac(&accum_[s * bins], h, sp, bins);
            }
        }
    } else {
        for (int p = 0; p < parts_; ++p) {
            const auto* history = history_slot(p);
            for (int s = 0; s < sources_; ++s) {
                const auto* h = history + s * bins;
                for (int e = 0; e < ears_; ++e) {
                    const auto* sp = &spectra_[((p * sources_ + s) * ears_ + e) * bins];
                    complex_mac(&accum_[e * bins], h, sp, bins);
                }
            }
        }
    }

    for (int e = 0; e < ears_; ++e) {
        fft_.inverse(&accum_[e * bins], frame_buf_.data());
        std::memcpy(&out[e * kHop], frame_buf_.data() + kHop, kHop * sizeof(float));
    }
}

// --- Dynamics ---

void Dynamics::init(float sample_rate) {
    sample_rate_ = sample_rate;
    k_high_.configure_highpass_2nd(100.0f, sample_rate, 2);
    k_shelf_.configure_highpass_1st(2000.0f, sample_rate, 2);
    lookahead_.init(2, kHop);
    momentary_ = std::exp(-static_cast<float>(kHop) / (sample_rate * 0.4f));
    grow_ = std::exp(-static_cast<float>(kHop) / (sample_rate * 10.0f));
    fall_ = std::exp(-static_cast<float>(kHop) / (sample_rate * 8.0f));
    relax_ = std::exp(-static_cast<float>(kHop) / (sample_rate * 0.5f));
    attack_ = std::exp(-static_cast<float>(kHop) / (sample_rate * 0.003f));
    release_ = std::exp(-static_cast<float>(kHop) / (sample_rate * 0.120f));
    reset();
}

void Dynamics::reset() {
    k_high_.reset();
    k_shelf_.reset();
    lookahead_.reset();
    mean_square_ = std::pow(10.0f, -20.0f / 10.0f);
    level_gain_db_ = 0.0f;
    envelope_db_ = -90.0f;
    pending_ = 1.0f;
    gain_ = 1.0f;
}

void Dynamics::update_leveler(const float* left, const float* right, bool enabled) {
    if (!enabled) {
        level_gain_db_ *= relax_;
        return;
    }
    k_high_.process(left, w_left_.data(), 0, kHop);
    k_high_.process(right, w_right_.data(), 1, kHop);
    k_shelf_.process(w_left_.data(), s_left_.data(), 0, kHop);
    k_shelf_.process(w_right_.data(), s_right_.data(), 1, kHop);

    double sum_l = 0.0, sum_r = 0.0;
    for (int i = 0; i < kHop; ++i) {
        float wl = w_left_[i] + 0.585f * s_left_[i];
        float wr = w_right_[i] + 0.585f * s_right_[i];
        sum_l += wl * wl;
        sum_r += wr * wr;
    }
    float power = static_cast<float>((sum_l + sum_r) / static_cast<double>(kHop));
    mean_square_ = momentary_ * mean_square_ + (1.0f - momentary_) * power;
    float loudness = -0.691f + 10.0f * std::log10(mean_square_ + 1e-12f);
    if (loudness <= -50.0f) {
        return;
    }
    float wanted = std::clamp(-20.0f - loudness, -12.0f, 12.0f);
    float coeff = (wanted > level_gain_db_) ? grow_ : fall_;
    level_gain_db_ = coeff * level_gain_db_ + (1.0f - coeff) * wanted;
}

float Dynamics::compute_compressor(const float* left, const float* right, float gain_db) {
    double sum = 0.0;
    for (int i = 0; i < kHop; ++i) {
        sum += left[i] * left[i] + right[i] * right[i];
    }
    float ms = static_cast<float>(sum / (2.0 * kHop));
    float level = 10.0f * std::log10(ms + 1e-12f) + gain_db;
    float coeff = (level > envelope_db_) ? attack_ : release_;
    envelope_db_ = coeff * envelope_db_ + (1.0f - coeff) * level;
    constexpr float kThresholdDb = -14.0f;
    constexpr float kRatio = 3.0f;
    constexpr float kKneeDb = 6.0f;
    float over = envelope_db_ - kThresholdDb;
    float half = kKneeDb * 0.5f;
    float slope = 1.0f - 1.0f / kRatio;
    if (over <= -half) return 0.0f;
    if (over < half) return slope * (over + half) * (over + half) / (2.0f * kKneeDb);
    return slope * over;
}

void Dynamics::process(float* left, float* right, bool leveler, bool compress) {
    update_leveler(left, right, leveler);
    float gain_db = level_gain_db_;
    if (compress) {
        gain_db -= compute_compressor(left, right, gain_db);
    }
    float incoming = std::pow(10.0f, gain_db / 20.0f);

    std::memcpy(del_in_.data(), left, kHop * sizeof(float));
    std::memcpy(del_in_.data() + kHop, right, kHop * sizeof(float));
    lookahead_.process(del_in_.data(), del_out_.data(), kHop);

    float own_peak = 1e-12f;
    float next_peak = 1e-12f;
    for (int i = 0; i < 2 * kHop; ++i) {
        own_peak = std::max(own_peak, std::abs(del_out_[i]));
        next_peak = std::max(next_peak, std::abs(del_in_[i]));
    }
    constexpr float kCeiling = 0.89f;
    float end = std::min({pending_, kCeiling / own_peak, kCeiling / next_peak});
    if (end > gain_) {
        end = gain_ + (end - gain_) * 0.05f;
    }
    float step = (end - gain_) / static_cast<float>(std::max(1, kHop - 1));
    for (int i = 0; i < kHop; ++i) {
        float g = gain_ + step * static_cast<float>(i);
        float l = del_out_[i] * g;
        float r = del_out_[kHop + i] * g;
        auto softclip = [](float x) {
            float ax = std::abs(x);
            if (ax > 0.95f) {
                float s = (x >= 0.0f) ? 1.0f : -1.0f;
                return s * (0.95f + 0.05f * std::tanh((ax - 0.95f) / 0.05f));
            }
            return x;
        };
        left[i] = softclip(l);
        right[i] = softclip(r);
    }
    gain_ = end;
    pending_ = incoming;
}

// --- CoherenceUpmix ---

void CoherenceUpmix::init(float sample_rate) {
    sample_rate_ = sample_rate;
    constexpr double kTwoPi = 2.0 * kPi;
    window_.resize(kN);
    for (int i = 0; i < kN; ++i) {
        window_[i] = static_cast<float>(std::sqrt(0.5 - 0.5 * std::cos(kTwoPi * i / kN)));
    }
    // ~60 ms statistics: long enough for a stable coherence estimate, short enough
    // to follow a mix.
    alpha_ = std::exp(-static_cast<float>(kHop) / (sample_rate * 0.06f));
    for (auto& h : history_) h.assign(kN, 0.0f);
    for (auto& s : spec_) s.assign(kBins, {0.0f, 0.0f});
    for (auto& s : out_spec_) s.assign(kBins, {0.0f, 0.0f});
    for (auto& o : ola_) o.assign(kN, 0.0f);
    frame_.assign(kN, 0.0f);
    pll_.assign(kBins, 0.0f);
    prr_.assign(kBins, 0.0f);
    plr_.assign(kBins, {0.0f, 0.0f});
}

void CoherenceUpmix::reset() {
    for (auto& h : history_) std::fill(h.begin(), h.end(), 0.0f);
    for (auto& o : ola_) std::fill(o.begin(), o.end(), 0.0f);
    std::fill(pll_.begin(), pll_.end(), 0.0f);
    std::fill(prr_.begin(), prr_.end(), 0.0f);
    std::fill(plr_.begin(), plr_.end(), std::complex<float>{0.0f, 0.0f});
}

void CoherenceUpmix::process(const float* l, const float* r, float* front_l, float* front_r,
                             float* centre, float* amb_l, float* amb_r) {
    const float* in[2] = {l, r};
    for (int c = 0; c < 2; ++c) {
        auto& h = history_[c];
        std::memmove(h.data(), h.data() + kHop, (kN - kHop) * sizeof(float));
        std::memcpy(h.data() + kN - kHop, in[c], kHop * sizeof(float));
        for (int i = 0; i < kN; ++i) frame_[i] = h[i] * window_[i];
        fft_.forward(frame_.data(), spec_[c].data());
    }
    const float a = alpha_;
    for (int k = 0; k < kBins; ++k) {
        const std::complex<float> L = spec_[0][k], R = spec_[1][k];
        pll_[k] = a * pll_[k] + (1.0f - a) * std::norm(L);
        prr_[k] = a * prr_[k] + (1.0f - a) * std::norm(R);
        plr_[k] = a * plr_[k] + (1.0f - a) * (L * std::conj(R));
        const float total = pll_[k] + prr_[k];
        const float coherence = std::min(1.0f, std::abs(plr_[k]) / std::sqrt(pll_[k] * prr_[k] + 1e-24f));
        const float pan = (pll_[k] - prr_[k]) / (total + 1e-24f);       // +1 left .. -1 right
        const float centred = (1.0f - std::abs(pan)) * (1.0f - std::abs(pan));
        // Content in one channel only has no coherence to measure yet is clearly a
        // direct, panned source: only balanced, decorrelated energy counts as ambience.
        const float ambient = (1.0f - coherence) * (1.0f - std::abs(pan));
        const float direct = 1.0f - ambient;
        const std::complex<float> dl = direct * L, dr = direct * R;
        const std::complex<float> mid = 0.5f * centred * (dl + dr);
        out_spec_[0][k] = dl - mid;
        out_spec_[1][k] = dr - mid;
        out_spec_[2][k] = mid;
        out_spec_[3][k] = ambient * L;
        out_spec_[4][k] = ambient * R;
    }
    float* outs[5] = {front_l, front_r, centre, amb_l, amb_r};
    for (int o = 0; o < 5; ++o) {
        fft_.inverse(out_spec_[o].data(), frame_.data());
        auto& acc = ola_[o];
        // sqrt-Hann analysis x synthesis = Hann, which sums to 2 at 75% overlap.
        for (int i = 0; i < kN; ++i) acc[i] += frame_[i] * window_[i] * 0.5f;
        std::memcpy(outs[o], acc.data(), kHop * sizeof(float));
        std::memmove(acc.data(), acc.data() + kHop, (kN - kHop) * sizeof(float));
        std::fill(acc.end() - kHop, acc.end(), 0.0f);
    }
}

void CoherenceUpmix::process_scene(const float* l, const float* r, Profile profile,
                                   float* front_l, float* front_r, float* centre,
                                   float* side_l, float* side_r, float* rear_l, float* rear_r) {
    const float* in[2] = {l, r};
    for (int c = 0; c < 2; ++c) {
        auto& h = history_[c];
        std::memmove(h.data(), h.data() + kHop, (kN - kHop) * sizeof(float));
        std::memcpy(h.data() + kN - kHop, in[c], kHop * sizeof(float));
        for (int i = 0; i < kN; ++i) frame_[i] = h[i] * window_[i];
        fft_.forward(frame_.data(), spec_[c].data());
    }
    const float a = alpha_;
    const float bin_hz = sample_rate_ / static_cast<float>(kN);
    const bool is_speech = (profile == Profile::Speech);
    const bool is_movie = (profile == Profile::Movie);
    const bool is_music = (profile == Profile::Music);
    const float max_side_send = is_speech ? 0.08f : (is_music ? 0.16f : (is_movie ? 0.26f : 0.24f));
    const float amb_side_gain = is_speech ? 0.14f : (is_music ? 0.46f : (is_movie ? 0.52f : 0.48f));
    const float front_edge_gain = is_speech ? 1.0f : (is_music ? 1.06f : 1.08f);

    for (int k = 0; k < kBins; ++k) {
        const std::complex<float> L = spec_[0][k], R = spec_[1][k];
        const float nl = std::norm(L), nr = std::norm(R);
        pll_[k] = a * pll_[k] + (1.0f - a) * nl;
        prr_[k] = a * prr_[k] + (1.0f - a) * nr;
        plr_[k] = a * plr_[k] + (1.0f - a) * (L * std::conj(R));

        const float total = pll_[k] + prr_[k];
        const float coherence = std::min(1.0f, std::abs(plr_[k]) / std::sqrt(pll_[k] * prr_[k] + 1e-24f));
        const float pan = (pll_[k] - prr_[k]) / (total + 1e-24f);
        const float abs_pan = std::abs(pan);
        const float centred = (1.0f - abs_pan) * (1.0f - abs_pan);
        const float ambient = (1.0f - coherence) * (1.0f - abs_pan);
        const float direct = 1.0f - ambient;

        const float freq = k * bin_hz;
        const float sub_w = std::clamp((130.0f - freq) / 50.0f, 0.0f, 1.0f);
        const float inst_lo = std::clamp((freq - 180.0f) / 140.0f, 0.0f, 1.0f);
        // Roll off STFT side/wrap routing smoothly above 3.2-5.0 kHz so upper treble
        // stays phase-pure and natural on the front stage with zero watery artifacts.
        const float inst_hi = std::clamp((5000.0f - freq) / 1800.0f, 0.0f, 1.0f);
        const float inst_w = inst_lo * inst_hi;

        const std::complex<float> dl = direct * L;
        const std::complex<float> dr = direct * R;

        float centre_w = centred;
        if (is_speech) {
            centre_w = 0.65f + 0.35f * centred;
        } else if (is_movie && freq >= 200.0f && freq <= 4500.0f) {
            centre_w = 1.0f - abs_pan;
        } else if (is_music) {
            // Keep ~65% of centered lead vocal in 0° and ~35% across FL/FR (±30°) so
            // the front-left/right stage is full and continuous around the singer.
            centre_w = 0.65f * centred;
        }
        const std::complex<float> mid = 0.5f * (1.0f - sub_w) * centre_w * (dl + dr);
        const std::complex<float> fl_base = dl - mid;
        const std::complex<float> fr_base = dr - mid;
        // Compensate KU100 0° frontal mid/pinna emphasis (600 Hz - 5 kHz) on Music centre
        // so both mid-range vocals and high vocal notes sit smoothly in the mix.
        float centre_pinna_trim = 1.0f;
        if (is_music && freq > 600.0f && freq < 5000.0f) {
            const float mid_up = std::clamp((freq - 600.0f) / 600.0f, 0.0f, 1.0f);
            const float hi_up  = std::clamp((freq - 1600.0f) / 800.0f, 0.0f, 1.0f);
            const float dn     = std::clamp((5000.0f - freq) / 1000.0f, 0.0f, 1.0f);
            centre_pinna_trim = 1.0f - (0.10f * mid_up + 0.09f * hi_up) * dn; // -0.9 dB mid, -1.8 dB 2.2-4k
        }

        // Smooth time-averaged routing (no per-frame flux chatter) keeps treble natural.
        const float send = max_side_send * abs_pan * inst_w;
        const float keep = std::sqrt(std::max(0.0f, 1.0f - send * send));

        const float amb_scale = is_speech ? 0.12f : (1.0f - 0.80f * sub_w);
        // Subtle hall envelopment from stereo difference (L-R) in the warm midband only.
        const std::complex<float> stereo_diff = 0.5f * (L - R);
        const float wrap_base = is_speech ? 0.0f : (is_music ? 0.14f : (is_movie ? 0.10f : 0.08f));
        const float wrap_send = wrap_base * inst_w;
        const std::complex<float> al = (ambient * amb_scale) * L + wrap_send * stereo_diff;
        const std::complex<float> ar = (ambient * amb_scale) * R - wrap_send * stereo_diff;

        out_spec_[0][k] = fl_base * (keep * front_edge_gain);
        out_spec_[1][k] = fr_base * (keep * front_edge_gain);
        out_spec_[2][k] = mid * centre_pinna_trim;
        out_spec_[3][k] = al * amb_side_gain + fl_base * send;
        out_spec_[4][k] = ar * amb_side_gain + fr_base * send;
        out_spec_[5][k] = al;
        out_spec_[6][k] = ar;
    }

    float* outs[kOut] = {front_l, front_r, centre, side_l, side_r, rear_l, rear_r};
    for (int o = 0; o < kOut; ++o) {
        fft_.inverse(out_spec_[o].data(), frame_.data());
        auto& acc = ola_[o];
        for (int i = 0; i < kN; ++i) acc[i] += frame_[i] * window_[i] * 0.5f;
        std::memcpy(outs[o], acc.data(), kHop * sizeof(float));
        std::memmove(acc.data(), acc.data() + kHop, (kN - kHop) * sizeof(float));
        std::fill(acc.end() - kHop, acc.end(), 0.0f);
    }
}

// --- SceneProcessor ---

void SceneProcessor::init(float sample_rate) {
    sample_rate_ = sample_rate;
    constexpr float kCutoffs[kBands - 1] = {100.0f, 250.0f, 550.0f, 2200.0f, 5500.0f};
    for (int i = 0; i < kBands - 1; ++i) {
        xover_[i].configure_lowpass_2nd(kCutoffs[i], sample_rate, 2);
    }
    rms_alpha_ = std::exp(-static_cast<float>(kHop) / (sample_rate * 0.70f));
    gain_slew_ = 1.0f - std::exp(-static_cast<float>(kHop) / (sample_rate * 0.30f));
    fast_att_ = std::exp(-1.0f / (sample_rate * 0.0015f));
    fast_rel_ = std::exp(-1.0f / (sample_rate * 0.020f));
    slow_att_ = std::exp(-1.0f / (sample_rate * 0.030f));
    slow_rel_ = std::exp(-1.0f / (sample_rate * 0.140f));
    reset();
}

void SceneProcessor::reset() {
    for (auto& f : xover_) f.reset();
    band_power_.fill(1e-4f);
    band_gain_.fill(1.0f);
    low_fast_ = 0.0f;
    low_slow_ = 0.0f;
    hi_fast_ = 0.0f;
    hi_slow_ = 0.0f;
}

void SceneProcessor::process(float* left, float* right, Profile profile) {
    // Split into 6 contiguous bands whose exact sum equals the original signal.
    std::array<float, kHop> prev_l{}, prev_r{}, lp_l{}, lp_r{};
    for (int b = 0; b < kBands - 1; ++b) {
        xover_[b].process(left, lp_l.data(), 0, kHop);
        xover_[b].process(right, lp_r.data(), 1, kHop);
        if (b == 0) {
            b_left_[0] = lp_l;
            b_right_[0] = lp_r;
        } else {
            for (int i = 0; i < kHop; ++i) {
                b_left_[b][i] = lp_l[i] - prev_l[i];
                b_right_[b][i] = lp_r[i] - prev_r[i];
            }
        }
        prev_l = lp_l;
        prev_r = lp_r;
    }
    for (int i = 0; i < kHop; ++i) {
        b_left_[kBands - 1][i] = left[i] - prev_l[i];
        b_right_[kBands - 1][i] = right[i] - prev_r[i];
    }

    // Measure live per-band energy and update smoothed spectral profile.
    float total_energy = 0.0f;
    std::array<float, kBands> cur_power{};
    for (int b = 0; b < kBands; ++b) {
        double sum = 0.0;
        for (int i = 0; i < kHop; ++i) {
            sum += static_cast<double>(b_left_[b][i]) * b_left_[b][i] +
                   static_cast<double>(b_right_[b][i]) * b_right_[b][i];
        }
        cur_power[b] = static_cast<float>(sum / (2.0 * kHop));
        total_energy += cur_power[b];
    }

    // Target relative spectral balance (dB) + base tonal shaping per profile:
    // Bands: [sub <100, punch 100-250, mud 250-550, body 550-2200, presence 2.2-5.5k, air >5.5k]
    // Targets follow natural mastered spectral roll-off so balanced tracks stay near 0 dB
    // in the upper bands instead of hitting the treble boost ceiling.
    std::array<float, kBands> target_rel{};
    std::array<float, kBands> base_db{};
    float adapt_strength = 0.25f;
    float min_db = -2.5f, max_db = 2.0f;
    float max_hi_db = 1.2f;        // Hard ceiling for presence (2.2-5.5k) and air (>5.5k)
    float low_trans = 0.0f;
    float hi_trans = 0.0f;
    float side_guitar_lift = 1.0f; // Gentle clarity on panned instruments (L-R) in 550..2200 Hz
    float mid_punch_lift = 1.0f;   // Gentle tightness on centered kick/bass (L+R)
    float exciter_mix = 0.0f;
    switch (profile) {
        case Profile::Music:
            target_rel = {-0.5f, 1.2f, 1.2f, 1.0f, -3.0f, -4.2f};
            base_db    = { 1.6f, 1.0f, 0.0f, -0.5f, -1.2f, -1.5f};
            adapt_strength = 0.14f;
            min_db = -2.5f; max_db = 2.2f; max_hi_db = -0.3f;
            low_trans = 0.18f;         // Deep, warm bass pulse
            hi_trans = 0.0f;           // Keep upper-band transients 100% natural
            side_guitar_lift = 1.0f;   // Keep midrange completely balanced
            mid_punch_lift = 1.04f;
            exciter_mix = 0.0f;
            break;
        case Profile::Movie:
            target_rel = {-0.4f, 1.0f, 1.2f, 2.0f, -2.6f, -4.0f};
            base_db    = { 1.2f, 0.6f, -0.2f, 0.0f, -0.8f, -1.0f};
            adapt_strength = 0.15f;
            min_db = -2.2f; max_db = 2.0f; max_hi_db = 0.0f;
            low_trans = 0.14f;
            hi_trans = 0.0f;
            exciter_mix = 0.0f;
            break;
        case Profile::Speech:
            target_rel = {-6.0f, 0.5f, 0.5f, 2.5f, -1.5f, -4.5f};
            base_db    = {-2.5f, 0.0f, -1.0f, 0.6f,  0.0f, -1.0f};
            adapt_strength = 0.20f;
            min_db = -3.0f; max_db = 1.8f; max_hi_db = 0.2f;
            break;
        case Profile::Game:
        default:
            target_rel = {-0.6f, 1.0f, 1.2f, 1.8f, -2.6f, -3.8f};
            base_db    = { 1.0f, 0.5f, -0.2f, 0.0f, -0.6f, -0.8f};
            adapt_strength = 0.15f;
            min_db = -2.2f; max_db = 2.0f; max_hi_db = 0.0f;
            low_trans = 0.15f;
            hi_trans = 0.0f;
            exciter_mix = 0.0f;
            break;
    }

    std::array<float, kBands> target_gain{};
    if (total_energy > 1e-8f) {
        float mean_db = 0.0f;
        std::array<float, kBands> band_db{};
        for (int b = 0; b < kBands; ++b) {
            band_power_[b] = rms_alpha_ * band_power_[b] + (1.0f - rms_alpha_) * cur_power[b];
            band_db[b] = 10.0f * std::log10(band_power_[b] + 1e-12f);
            mean_db += band_db[b];
        }
        mean_db /= static_cast<float>(kBands);
        for (int b = 0; b < kBands; ++b) {
            const float rel_db = band_db[b] - mean_db;
            const float corr_db = base_db[b] + (target_rel[b] - rel_db) * adapt_strength;
            const float hi_cap = (b >= 4) ? max_hi_db : max_db;
            const float clamped_db = std::clamp(corr_db, min_db, hi_cap);
            target_gain[b] = std::pow(10.0f, clamped_db / 20.0f);
        }
    } else {
        target_gain.fill(1.0f);
    }

    std::array<float, kBands> step{};
    for (int b = 0; b < kBands; ++b) {
        const float next = band_gain_[b] + (target_gain[b] - band_gain_[b]) * gain_slew_;
        step[b] = (next - band_gain_[b]) / static_cast<float>(kHop);
    }

    for (int i = 0; i < kHop; ++i) {
        float low_boost = 1.0f;
        float hi_boost = 1.0f;
        if (low_trans > 0.0f) {
            // Dedicated kick/bass transient detector (40..250 Hz): fires cleanly even
            // under a dense wall of distorted rock guitars.
            const float amp = 0.5f * (std::abs(b_left_[0][i] + b_left_[1][i]) +
                                      std::abs(b_right_[0][i] + b_right_[1][i]));
            const float fc = (amp > low_fast_) ? fast_att_ : fast_rel_;
            const float sc = (amp > low_slow_) ? slow_att_ : slow_rel_;
            low_fast_ = fc * low_fast_ + (1.0f - fc) * amp;
            low_slow_ = sc * low_slow_ + (1.0f - sc) * amp;
            const float ratio = low_fast_ / (low_slow_ + 1e-5f);
            if (ratio > 1.08f) {
                low_boost = 1.0f + low_trans * std::min(1.0f, (ratio - 1.08f) * 1.0f);
            }
        }
        if (hi_trans > 0.0f) {
            // Dedicated snare crack / cymbal / guitar pick detector (2.2..14 kHz).
            const float amp = 0.5f * (std::abs(b_left_[4][i] + b_left_[5][i]) +
                                      std::abs(b_right_[4][i] + b_right_[5][i]));
            const float fc = (amp > hi_fast_) ? fast_att_ : fast_rel_;
            const float sc = (amp > hi_slow_) ? slow_att_ : slow_rel_;
            hi_fast_ = fc * hi_fast_ + (1.0f - fc) * amp;
            hi_slow_ = sc * hi_slow_ + (1.0f - sc) * amp;
            const float ratio = hi_fast_ / (hi_slow_ + 1e-5f);
            if (ratio > 1.08f) {
                hi_boost = 1.0f + hi_trans * std::min(1.0f, (ratio - 1.08f) * 1.0f);
            }
        }

        float ol = 0.0f, or_ = 0.0f;
        for (int b = 0; b < kBands; ++b) {
            float g = band_gain_[b] + step[b] * static_cast<float>(i + 1);
            if (b == 1) g *= low_boost;
            else if (b == 4 || b == 5) g *= hi_boost;

            float bl = b_left_[b][i] * g;
            float br = b_right_[b][i] * g;

            // Mid/Side instrument separation for Music:
            // - Bass/kick (band 1): tighten centered Mid punch
            // - Guitars/instruments (band 3, 550-2200 Hz): lift Side body without boosting harsh presence
            if (b == 1 && mid_punch_lift != 1.0f) {
                const float m = 0.5f * (bl + br) * mid_punch_lift;
                const float s = 0.5f * (bl - br);
                bl = m + s;
                br = m - s;
            } else if (b == 3 && side_guitar_lift != 1.0f) {
                const float m = 0.5f * (bl + br);
                const float s = 0.5f * (bl - br) * side_guitar_lift;
                bl = m + s;
                br = m - s;
            }

            ol += bl;
            or_ += br;
        }

        // Subtle studio harmonic clarity exciter on presence + air bands (> 2.2 kHz).
        if (exciter_mix > 0.0f) {
            const float hl = b_left_[4][i] + b_left_[5][i];
            const float hr = b_right_[4][i] + b_right_[5][i];
            ol += exciter_mix * (std::tanh(2.5f * hl) - hl);
            or_ += exciter_mix * (std::tanh(2.5f * hr) - hr);
        }

        left[i] = ol;
        right[i] = or_;
    }

    for (int b = 0; b < kBands; ++b) {
        band_gain_[b] += step[b] * static_cast<float>(kHop);
    }
}

// --- CrosstalkWidener ---

void CrosstalkWidener::init(float sample_rate) {
    BiquadFilter hp, lp;
    hp.configure_highpass_2nd(250.0f, sample_rate, 1);
    lp.configure_lowpass_2nd(6000.0f, sample_rate, 1);
    auto b_bp = convolve_poly(hp.b_, lp.b_);
    auto a_bp = convolve_poly(hp.a_, lp.a_);

    constexpr float kDelay = 75e-6f;
    constexpr float kGain = 0.55f;
    std::vector<float> taps(16, 0.0f);
    for (int order = 1; order <= 2; ++order) {
        float weight = (order == 1) ? kGain : (kGain * kGain);
        float pos = order * kDelay * sample_rate;
        int whole = std::min(14, static_cast<int>(pos));
        float frac = pos - whole;
        taps[whole] += weight * (1.0f - frac);
        taps[whole + 1] += weight * frac;
    }
    filter_.b_ = convolve_poly(b_bp, taps);
    filter_.a_ = a_bp;
    filter_.channels_ = 1;
    filter_.order_ = static_cast<int>(std::max(filter_.a_.size(), filter_.b_.size())) - 1;
    filter_.state_.assign(filter_.order_, 0.0f);
}

void CrosstalkWidener::reset() {
    filter_.reset();
}

void CrosstalkWidener::process(float* left, float* right) {
    for (int i = 0; i < kHop; ++i) {
        side_[i] = 0.5f * (left[i] - right[i]);
    }
    filter_.process(side_.data(), extra_.data(), 0, kHop);
    for (int i = 0; i < kHop; ++i) {
        left[i] += extra_[i];
        right[i] -= extra_[i];
    }
}

// --- Renderer ---

void Renderer::init(float sample_rate) {
    sample_rate_ = sample_rate;

    // Flatten kHrirKu100 [7][2][256]
    direct_.init(kNumSpeakers, 2, kHrirLength, &kHrirKu100[0][0][0], false);

    // Only the active preset's room is kept: the response is regenerated (a few ms)
    // on a profile change instead of holding three of them in every instance.
    room_rt60_ = get_profile_params(profile_).rt60;
    if (room_rt60_ <= 0.0f) room_rt60_ = 0.22f;
    {
        int room_len = 0;
        const auto resp = generate_room_response(room_rt60_, sample_rate, 7, room_len);
        room_.init(2, 2, room_len, resp.data(), false);
    }

    ambience_delay_.init(2, static_cast<int>(kAmbienceDelaySec * sample_rate));
#ifdef ALLY_ENABLE_NPU
    upmix_dialogue_delay_.init(2, CoherenceUpmix::kN - kHop);
#endif
    speaker_delay_.init(1, static_cast<int>(0.012f * sample_rate));
    lfe_filter_.configure_lowpass_2nd(120.0f, sample_rate, 1);
    speaker_lfe_.configure_lowpass_2nd(120.0f, sample_rate, 1);
    glasses_bass_.configure_lowpass_2nd(220.0f, sample_rate, 2);
    cinema_air_.configure_highpass_2nd(4500.0f, sample_rate, 2);
    // Speech chain: rumble out of the way, presence lifted for phone speakers (+4.5 dB)
    // and gently lifted on headphones (+1.5 dB) so consonants stay clear without sibilance.
    speech_hp_.configure_highpass_2nd(95.0f, sample_rate, 2);
    speech_presence_.configure_high_shelf(2800.0f, 4.5f, sample_rate, 2);
    speech_presence_hp_.configure_high_shelf(3000.0f, 1.5f, sample_rate, 2);
    widener_.init(sample_rate);
    upmix_.init(sample_rate);
    scene_proc_.init(sample_rate);
#ifdef ALLY_ENABLE_AUTO_EQ
    auto_eq_.init(sample_rate);
#endif
    dynamics_.init(sample_rate);

    set_profile(profile_);
    reset();
}

void Renderer::reset() {
    direct_.reset();
    room_.reset();
    ambience_delay_.reset();
    speaker_delay_.reset();
    lfe_filter_.reset();
    speaker_lfe_.reset();
    glasses_bass_.reset();
    cinema_air_.reset();
    speech_hp_.reset();
    speech_presence_.reset();
    speech_presence_hp_.reset();
    widener_.reset();
    upmix_.reset();
    scene_proc_.reset();
#ifdef ALLY_ENABLE_AUTO_EQ
    auto_eq_.reset();
#endif
#ifdef ALLY_ENABLE_NPU
    upmix_dialogue_delay_.reset();
    upmix_uses_neural_ = false;
#endif
    dynamics_.reset();
    clock_ = 0.0;
    route_changed_ = false;
    route_fade_left_ = 0;
    last_render_sample_ = {};
    surround_seen_ = -1e9;
    is_surround_ = false;
    silent_hops_ = 0;
    fifo_fill_ = 0;
    out_read_pos_ = 0;
    out_avail_ = 0;
}

void Renderer::set_profile(Profile p) {
    profile_ = p;
#ifdef ALLY_ENABLE_AUTO_EQ
    auto_eq_.set_genre(p == Profile::Music);
#endif
    // Podcast has no room (rt60 0): keep whatever is loaded, it is never mixed in.
    const float rt60 = get_profile_params(p).rt60;
    if (rt60 <= 0.0f || rt60 == room_rt60_) return;
    room_rt60_ = rt60;
    int room_len = 0;
    const auto resp = generate_room_response(rt60, sample_rate_, 7, room_len);
    room_.init(2, 2, room_len, resp.data(), false);
}

void Renderer::set_device(DeviceKind d) {
    if (d == device_) return;
    route_changed_ = clock_ > 0.0;
    device_ = d;
}

void Renderer::set_upmix(bool enabled) {
    if (enabled && !upmix_on_ && !scene_adapter_) {
        upmix_.reset();
#ifdef ALLY_ENABLE_NPU
        upmix_dialogue_delay_.reset();
        upmix_uses_neural_ = false;
#endif
    }
    upmix_on_ = enabled;
}

void Renderer::set_scene_adapter(bool enabled) {
    if (enabled != scene_adapter_) {
        scene_proc_.reset();
        if (enabled && !upmix_on_) {
            upmix_.reset();
#ifdef ALLY_ENABLE_NPU
            upmix_dialogue_delay_.reset();
            upmix_uses_neural_ = false;
#endif
        }
    }
    scene_adapter_ = enabled;
}

void Renderer::set_models_paused(bool paused) {
    if (models_paused_ == paused) return;
    models_paused_ = paused;
    if (paused) release_models();
}

void Renderer::release_models() {
#ifdef ALLY_ENABLE_NPU
    vocals_.release_for_idle();
#endif
#ifdef ALLY_ENABLE_AUTO_EQ
    auto_eq_.release_for_idle();
#endif
}

bool Renderer::detect_surround() {
    clock_ += static_cast<double>(kHop) / static_cast<double>(sample_rate_);
    for (int ch = 2; ch < 8; ++ch) {
        double sum = 0.0;
        const float* p = &block_[ch * kHop];
        for (int i = 0; i < kHop; ++i) {
            sum += p[i] * p[i];
        }
        if (std::sqrt(sum / kHop) > kSilence) {
            surround_seen_ = clock_;
            break;
        }
    }
    is_surround_ = (clock_ - surround_seen_) < kSurroundHold;
    return is_surround_;
}

void Renderer::make_stereo_feeds(bool& has_lfe) {
    const auto cfg = get_profile_params(profile_);
    const float* fl = &block_[0 * kHop];
    const float* fr = &block_[1 * kHop];
    has_lfe = false;

    std::array<float, 2 * kHop> amb{};
    std::array<float, 2 * kHop> rear{};

#ifdef ALLY_ENABLE_NPU
    std::array<float, 2 * kHop> dialogue_lfe;
    if (neural_ && (profile_ == Profile::Speech || profile_ == Profile::Movie)) {
        if (!models_paused_) vocals_.note_hop(&block_[0]);
    }
    // The separator path is taken from the first block, not once the model is ready:
    // it carries its delay line and plays the passive matrix while the model loads in
    // the background, so readiness changes nothing audible. Only a failed load falls
    // back to the undelayed path below.
    if (neural_ && profile_ == Profile::Speech &&
        ((!models_paused_ && vocals_.ensure_loaded(speech_model_path(), true)) || !vocals_.failed())) {
        // Speech model: keep the voice, tuck everything else away. No room, no air -
        // the stereo path below only has to place it.
        std::array<float, 2 * kHop> dry{};
        std::array<float, 2 * kHop> sep_rest{};
        vocals_.process(&block_[0], dry.data(), sep_rest.data(), tick_);
        for (int i = 0; i < 2 * kHop; ++i) {
            const float voice = dry[i] - sep_rest[i];
            block_[i] = voice * 1.18f + sep_rest[i] * 0.45f;
        }
    }
    if (neural_ && profile_ == Profile::Movie &&
        ((!models_paused_ && vocals_.ensure_loaded(vocals_model_path(), true)) || !vocals_.failed())) {
        constexpr float kVoiceToCentre = 0.75f;
        std::array<float, 2 * kHop> dry{};
        std::array<float, 2 * kHop> sep_rest{};
        vocals_.process(&block_[0], dry.data(), sep_rest.data(), tick_);

        has_lfe = true;
        if (upmix_on_ || scene_adapter_) {
            for (int i = 0; i < kHop; ++i) {
                const float vl = (dry[i] - sep_rest[i]) * kVoiceToCentre;
                const float vr = (dry[kHop + i] - sep_rest[kHop + i]) * kVoiceToCentre;
                block_[i] = dry[i] - vl;
                block_[kHop + i] = dry[kHop + i] - vr;
                dialogue_lfe[i] = 0.5f * (vl + vr);
                dialogue_lfe[kHop + i] = 0.125f * (sep_rest[i] + sep_rest[kHop + i]);
            }
        } else {
            std::array<float, kHop> air_l{}, air_r{};
            cinema_air_.process(&sep_rest[0], air_l.data(), 0, kHop);
            cinema_air_.process(&sep_rest[kHop], air_r.data(), 1, kHop);

            for (int i = 0; i < kHop; ++i) {
                float vl = (dry[i] - sep_rest[i]) * kVoiceToCentre;
                float vr = (dry[kHop + i] - sep_rest[kHop + i]) * kVoiceToCentre;
                float al = air_l[i] * 0.10f;
                float ar = air_r[i] * 0.10f;
                float rl = dry[i] - vl + al;
                float rr = dry[kHop + i] - vr + ar;
                float amb_l = sep_rest[i] + al;
                float amb_r = sep_rest[kHop + i] + ar;
                feeds_[0 * kHop + i] = rl;
                feeds_[1 * kHop + i] = rr;
                feeds_[2 * kHop + i] = 0.5f * (vl + vr) * cfg.dialogue;
                amb[0 * kHop + i] = amb_l - 0.7f * amb_r;
                amb[1 * kHop + i] = amb_r - 0.7f * amb_l;
                lfe_[i] = 0.5f * (sep_rest[i] + sep_rest[kHop + i]) * 0.25f;
            }
            ambience_delay_.process(amb.data(), rear.data(), kHop);
            for (int i = 0; i < kHop; ++i) {
                feeds_[3 * kHop + i] = rear[0 * kHop + i] * 0.52f;
                feeds_[4 * kHop + i] = rear[1 * kHop + i] * 0.52f;
                feeds_[5 * kHop + i] = amb[0 * kHop + i] * 0.58f;
                feeds_[6 * kHop + i] = amb[1 * kHop + i] * 0.58f;
            }
            return;
        }
    }
#endif

    if (scene_adapter_) {
#ifdef ALLY_ENABLE_NPU
        if (has_lfe != upmix_uses_neural_) {
            upmix_.reset();
            upmix_dialogue_delay_.reset();
            upmix_uses_neural_ = has_lfe;
        }
#endif
        std::array<float, kHop> centre{}, side_l{}, side_r{};
        upmix_.process_scene(fl, fr, profile_, &feeds_[0 * kHop], &feeds_[1 * kHop],
                             centre.data(), side_l.data(), side_r.data(),
                             &amb[0 * kHop], &amb[1 * kHop]);
        const float scene_side_gain = (profile_ == Profile::Music) ? 0.55f
                                    : (profile_ == Profile::Speech ? 0.50f : 0.65f);
        for (int i = 0; i < kHop; ++i) {
            feeds_[0 * kHop + i] *= kUpmixMakeup;
            feeds_[1 * kHop + i] *= kUpmixMakeup;
            feeds_[2 * kHop + i] = centre[i] * kUpmixMakeup * cfg.dialogue;
            feeds_[5 * kHop + i] = side_l[i] * kUpmixMakeup * scene_side_gain;
            feeds_[6 * kHop + i] = side_r[i] * kUpmixMakeup * scene_side_gain;
            amb[0 * kHop + i] *= kUpmixMakeup;
            amb[1 * kHop + i] *= kUpmixMakeup;
        }
        const float scene_rear_gain = (profile_ == Profile::Speech) ? 0.08f
                                    : (profile_ == Profile::Music ? 0.28f
                                    : (profile_ == Profile::Movie ? 0.36f : 0.32f));
        ambience_delay_.process(amb.data(), rear.data(), kHop);
        for (int i = 0; i < kHop; ++i) {
            feeds_[3 * kHop + i] = rear[0 * kHop + i] * scene_rear_gain;
            feeds_[4 * kHop + i] = rear[1 * kHop + i] * scene_rear_gain;
        }
#ifdef ALLY_ENABLE_NPU
        if (has_lfe) {
            upmix_dialogue_delay_.process(dialogue_lfe.data(), dialogue_lfe.data(), kHop);
            for (int i = 0; i < kHop; ++i) {
                feeds_[2 * kHop + i] += dialogue_lfe[i] * cfg.dialogue;
                lfe_[i] = dialogue_lfe[kHop + i];
            }
            return;
        }
#endif
        if (profile_ != Profile::Speech) {
            // lfe_filter_ (120 Hz lowpass) extracts sub-bass cleanly in render_headphones.
            const float lfe_scale = (profile_ == Profile::Music) ? 0.24f
                                  : (profile_ == Profile::Movie ? 0.20f : 0.16f);
            for (int i = 0; i < kHop; ++i) {
                lfe_[i] = (fl[i] + fr[i]) * lfe_scale;
            }
            has_lfe = true;
        }
        return;
    }

    if (upmix_on_) {
#ifdef ALLY_ENABLE_NPU
        if (has_lfe != upmix_uses_neural_) {
            upmix_.reset();
            upmix_dialogue_delay_.reset();
            upmix_uses_neural_ = has_lfe;
        }
#endif
        std::array<float, kHop> centre{};
        upmix_.process(fl, fr, &feeds_[0 * kHop], &feeds_[1 * kHop], centre.data(),
                       &amb[0 * kHop], &amb[1 * kHop]);
        for (int i = 0; i < kHop; ++i) {
            feeds_[0 * kHop + i] *= kUpmixMakeup;
            feeds_[1 * kHop + i] *= kUpmixMakeup;
            feeds_[2 * kHop + i] = centre[i] * kUpmixMakeup * cfg.dialogue;
            amb[0 * kHop + i] *= kUpmixMakeup;
            amb[1 * kHop + i] *= kUpmixMakeup;
        }
#ifdef ALLY_ENABLE_NPU
        if (has_lfe) {
            // The STFT delays the bed. Keep the separated centre and LFE aligned with it.
            upmix_dialogue_delay_.process(dialogue_lfe.data(), dialogue_lfe.data(), kHop);
            for (int i = 0; i < kHop; ++i) {
                feeds_[2 * kHop + i] += dialogue_lfe[i] * cfg.dialogue;
                lfe_[i] = dialogue_lfe[kHop + i];
            }
        }
#endif
    } else {
        for (int i = 0; i < kHop; ++i) {
            float mid = 0.5f * (fl[i] + fr[i]);
            float voice = 0.5f * mid;
            float rest_l = fl[i] - voice;
            float rest_r = fr[i] - voice;
            feeds_[0 * kHop + i] = rest_l;
            feeds_[1 * kHop + i] = rest_r;
            feeds_[2 * kHop + i] = voice * cfg.dialogue;
            amb[0 * kHop + i] = rest_l - 0.7f * rest_r;
            amb[1 * kHop + i] = rest_r - 0.7f * rest_l;
        }
    }
    ambience_delay_.process(amb.data(), rear.data(), kHop);
    for (int i = 0; i < kHop; ++i) {
        feeds_[3 * kHop + i] = rear[0 * kHop + i] * cfg.rear_gain;
        feeds_[4 * kHop + i] = rear[1 * kHop + i] * cfg.rear_gain;
        feeds_[5 * kHop + i] = amb[0 * kHop + i] * cfg.side_gain;
        feeds_[6 * kHop + i] = amb[1 * kHop + i] * cfg.side_gain;
    }
}

void Renderer::make_surround_feeds(bool& has_lfe) {
    const auto cfg = get_profile_params(profile_);
    // block_ channels: 0=FL, 1=FR, 2=FC, 3=LFE, 4=RL, 5=RR, 6=SL, 7=SR
    // feeds_ channels: 0=FL, 1=FR, 2=FC, 3=RL, 4=RR, 5=SL, 6=SR
    std::memcpy(&feeds_[0 * kHop], &block_[0 * kHop], kHop * sizeof(float));
    std::memcpy(&feeds_[1 * kHop], &block_[1 * kHop], kHop * sizeof(float));
    for (int i = 0; i < kHop; ++i) {
        feeds_[2 * kHop + i] = block_[2 * kHop + i] * cfg.dialogue;
    }
    std::memcpy(&feeds_[3 * kHop], &block_[4 * kHop], kHop * sizeof(float));
    std::memcpy(&feeds_[4 * kHop], &block_[5 * kHop], kHop * sizeof(float));
    std::memcpy(&feeds_[5 * kHop], &block_[6 * kHop], kHop * sizeof(float));
    std::memcpy(&feeds_[6 * kHop], &block_[7 * kHop], kHop * sizeof(float));

    double side_e = 0.0;
    for (int i = 0; i < kHop; ++i) {
        side_e += block_[6 * kHop + i] * block_[6 * kHop + i] + block_[7 * kHop + i] * block_[7 * kHop + i];
    }
    if (std::sqrt(side_e / (2.0 * kHop)) <= kSilence) {
        // 5.1: move RL/RR into SL/SR (~110 deg) and zero RL/RR
        std::memcpy(&feeds_[5 * kHop], &feeds_[3 * kHop], 2 * kHop * sizeof(float));
        std::memset(&feeds_[3 * kHop], 0, 2 * kHop * sizeof(float));
    }
    std::memcpy(lfe_.data(), &block_[3 * kHop], kHop * sizeof(float));
    has_lfe = true;
}

void Renderer::apply_speech_eq(float* out_l, float* out_r) {
    if (profile_ != Profile::Speech) return;
    BiquadFilter& shelf = (device_ == DeviceKind::Speakers) ? speech_presence_ : speech_presence_hp_;
    std::array<float, kHop> tmp{};
    speech_hp_.process(out_l, tmp.data(), 0, kHop);
    shelf.process(tmp.data(), out_l, 0, kHop);
    std::fill(tmp.begin(), tmp.end(), 0.0f);
    speech_hp_.process(out_r, tmp.data(), 1, kHop);
    shelf.process(tmp.data(), out_r, 1, kHop);
}

void Renderer::render_headphones(bool has_lfe, float* out_l, float* out_r) {
    const auto cfg = get_profile_params(profile_);
    direct_.process(feeds_.data(), ears_.data());

    if (reverb_ && cfg.room > 0.0f) {
        const float surr_send = (profile_ == Profile::Music) ? 0.25f : 0.35f;
        const float rear_send = (profile_ == Profile::Music) ? 0.15f : 0.25f;
        for (int i = 0; i < kHop; ++i) {
            // Blend front stage (FL, FR, FC) with a touch of side/rear ambience so the
            // concert stage in front and the enveloping hall around feel like one space.
            room_send_[0 * kHop + i] = 0.5f * (1.05f * feeds_[0 * kHop + i] + 0.90f * feeds_[2 * kHop + i] + surr_send * feeds_[5 * kHop + i] + rear_send * feeds_[3 * kHop + i]);
            room_send_[1 * kHop + i] = 0.5f * (1.05f * feeds_[1 * kHop + i] + 0.90f * feeds_[2 * kHop + i] + surr_send * feeds_[6 * kHop + i] + rear_send * feeds_[4 * kHop + i]);
        }
        room_.process(room_send_.data(), room_out_.data());
        float room_wet = cfg.room;
#ifdef ALLY_ENABLE_AUTO_EQ
        room_wet *= auto_eq_.room_scale();
#endif
        for (int i = 0; i < 2 * kHop; ++i) {
            ears_[i] += room_out_[i] * room_wet;
        }
    }
    if (has_lfe) {
        std::array<float, kHop> low{};
        lfe_filter_.process(lfe_.data(), low.data(), 0, kHop);
        for (int i = 0; i < kHop; ++i) {
            float l = low[i] * 1.4f;
            ears_[i] += l;
            ears_[kHop + i] += l;
        }
    }
    for (int i = 0; i < kHop; ++i) {
        out_l[i] = ears_[i] * 0.85f;
        out_r[i] = ears_[kHop + i] * 0.85f;
    }
    if (device_ == DeviceKind::Glasses) {
        std::array<float, kHop> bass_l{}, bass_r{};
        glasses_bass_.process(out_l, bass_l.data(), 0, kHop);
        glasses_bass_.process(out_r, bass_r.data(), 1, kHop);
        for (int i = 0; i < kHop; ++i) {
            out_l[i] += bass_l[i] * kGlassesBassGain;
            out_r[i] += bass_r[i] * kGlassesBassGain;
        }
    }
    apply_speech_eq(out_l, out_r);
}

void Renderer::render_speakers(bool has_lfe, float* out_l, float* out_r) {
    const auto cfg = get_profile_params(profile_);
    std::array<float, kHop> s_mid{}, late{};
    for (int i = 0; i < kHop; ++i) {
        float sl = feeds_[5 * kHop + i] + 0.8f * feeds_[3 * kHop + i];
        float sr = feeds_[6 * kHop + i] + 0.8f * feeds_[4 * kHop + i];
        s_mid[i] = 0.5f * (sl + sr);
    }
    speaker_delay_.process(s_mid.data(), late.data(), kHop);
    for (int i = 0; i < kHop; ++i) {
        float voice = 0.707f * feeds_[2 * kHop + i];
        float sl = feeds_[5 * kHop + i] + 0.8f * feeds_[3 * kHop + i];
        float sr = feeds_[6 * kHop + i] + 0.8f * feeds_[4 * kHop + i];
        float s_side = 0.75f * (sl - sr);
        float lt = late[i] * 0.6f;
        out_l[i] = feeds_[0 * kHop + i] + voice + lt + s_side;
        out_r[i] = feeds_[1 * kHop + i] + voice + lt - s_side;
    }
    widener_.process(out_l, out_r);
    if (reverb_ && cfg.room > 0.0f) {
        for (int i = 0; i < kHop; ++i) {
            room_send_[i] = out_l[i] * 0.5f;
            room_send_[kHop + i] = out_r[i] * 0.5f;
        }
        room_.process(room_send_.data(), room_out_.data());
        float rg = cfg.room * 0.5f;
        for (int i = 0; i < kHop; ++i) {
            out_l[i] += room_out_[i] * rg;
            out_r[i] += room_out_[kHop + i] * rg;
        }
    }
    if (has_lfe) {
        std::array<float, kHop> low{};
        speaker_lfe_.process(lfe_.data(), low.data(), 0, kHop);
        for (int i = 0; i < kHop; ++i) {
            float l = low[i] * 0.7f;
            out_l[i] += l;
            out_r[i] += l;
        }
    }
    apply_speech_eq(out_l, out_r);
}

void Renderer::downmix(float* out_l, float* out_r) {
    if (!is_surround_) {
        std::memcpy(out_l, &block_[0 * kHop], kHop * sizeof(float));
        std::memcpy(out_r, &block_[1 * kHop], kHop * sizeof(float));
        return;
    }
    for (int i = 0; i < kHop; ++i) {
        float c = 0.707f * block_[2 * kHop + i];
        out_l[i] = (block_[0 * kHop + i] + c + 0.707f * (block_[6 * kHop + i] + block_[4 * kHop + i])) * 0.6f;
        out_r[i] = (block_[1 * kHop + i] + c + 0.707f * (block_[7 * kHop + i] + block_[5 * kHop + i])) * 0.6f;
    }
}

void Renderer::process_hop() {
    tick_++;
    if (profile_ == Profile::Off) {
        std::memcpy(out_fifo_[0].data(), &block_[0 * kHop], kHop * sizeof(float));
        std::memcpy(out_fifo_[1].data(), &block_[1 * kHop], kHop * sizeof(float));
        out_read_pos_ = 0;
        out_avail_ = kHop;
        return;
    }

    // Silence gate: when an app streams digital zeros (paused / between tracks),
    // skip all FFT convolutions, STFT upmix, and EQ once the room tail has decayed,
    // and release neural models after 2 seconds of silence to save battery.
    constexpr int kSilenceHangoverHops = 220; // ~0.6 s at 48 kHz
    constexpr int kSilenceReleaseHops = 750;  // ~2.0 s at 48 kHz
    float block_peak = 0.0f;
    for (int c = 0; c < 2; ++c) {
        for (int i = 0; i < kHop; ++i) {
            const float v = std::abs(block_[c * kHop + i]);
            if (v > block_peak) block_peak = v;
        }
    }
    if (block_peak < kSilence) {
        if (silent_hops_ < kSilenceReleaseHops) {
            ++silent_hops_;
            if (silent_hops_ == kSilenceReleaseHops) release_models();
        }
    } else {
        silent_hops_ = 0;
    }
    if (silent_hops_ >= kSilenceHangoverHops) {
        out_fifo_[0].fill(0.0f);
        out_fifo_[1].fill(0.0f);
        out_read_pos_ = 0;
        out_avail_ = kHop;
        return;
    }

    bool surround = detect_surround();
    float* out_l = out_fifo_[0].data();
    float* out_r = out_fifo_[1].data();

    if (bypass_) {
        downmix(out_l, out_r);
    } else {
#ifdef ALLY_ENABLE_AUTO_EQ
        if (!models_paused_ && auto_eq_.enabled()) {
            downmix(out_l, out_r);
            auto_eq_.observe(out_l, out_r);
        }
#endif
        bool has_lfe = false;
        if (surround) {
            make_surround_feeds(has_lfe);
        } else {
            make_stereo_feeds(has_lfe);
        }
        float trim = 1.0f;
        if (device_ == DeviceKind::Speakers) {
            trim = surround ? kSpeakerTrimSurround : kSpeakerTrimStereo;
            render_speakers(has_lfe, out_l, out_r);
        } else {
            trim = surround ? kSurroundTrim : kStereoTrim;
            render_headphones(has_lfe, out_l, out_r);
        }
        for (int i = 0; i < kHop; ++i) {
            out_l[i] *= trim;
            out_r[i] *= trim;
        }
        if (scene_adapter_) {
            scene_proc_.process(out_l, out_r, profile_);
        }
#ifdef ALLY_ENABLE_AUTO_EQ
        auto_eq_.apply(out_l, out_r);
#endif
    }

    // Bridge the waveform across a live route change before the dynamics delay.
    const int fade_frames = std::max(kHop, static_cast<int>(sample_rate_ * 0.006f));
    if (route_changed_) {
        route_changed_ = false;
        route_fade_left_ = fade_frames;
        route_fade_delta_ = {last_render_sample_[0] - out_l[0], last_render_sample_[1] - out_r[0]};
    }
    for (int i = 0; i < kHop && route_fade_left_ > 0; ++i, --route_fade_left_) {
        const float weight = static_cast<float>(route_fade_left_) / fade_frames;
        out_l[i] += route_fade_delta_[0] * weight * weight;
        out_r[i] += route_fade_delta_[1] * weight * weight;
    }
    last_render_sample_ = {out_l[kHop - 1], out_r[kHop - 1]};

    const auto cfg = get_profile_params(profile_);
    bool dynamic = cfg.compress || (device_ != DeviceKind::Headphones);
    dynamics_.process(out_l, out_r, dynamic, dynamic);
    out_read_pos_ = 0;
    out_avail_ = kHop;
}

void Renderer::process_interleaved(const float* in, float* out, int frames, int in_channels) {
    if (profile_ == Profile::Off && in_channels == 2) {
        std::memcpy(out, in, static_cast<size_t>(frames) * 2 * sizeof(float));
        return;
    }
#ifdef ALLY_ENABLE_NPU
    if (neural_) {
        vocals_.note_block_frames(frames);
    }
#endif

    for (int i = 0; i < frames; ++i) {
        const float* src = in + i * in_channels;
        if (in_channels == 2) {
            in_fifo_[0][fifo_fill_] = src[0];
            in_fifo_[1][fifo_fill_] = src[1];
            for (int c = 2; c < 8; ++c) in_fifo_[c][fifo_fill_] = 0.0f;
        } else if (in_channels == 6) {
            // 5.1: FL FR FC LFE RL RR -> put RL/RR in 4/5, zero 6/7
            for (int c = 0; c < 6; ++c) in_fifo_[c][fifo_fill_] = src[c];
            in_fifo_[6][fifo_fill_] = 0.0f;
            in_fifo_[7][fifo_fill_] = 0.0f;
        } else {
            int copy_ch = std::min(8, in_channels);
            for (int c = 0; c < copy_ch; ++c) in_fifo_[c][fifo_fill_] = src[c];
            for (int c = copy_ch; c < 8; ++c) in_fifo_[c][fifo_fill_] = 0.0f;
        }
        fifo_fill_++;

        if (fifo_fill_ == kHop) {
            for (int c = 0; c < 8; ++c) {
                std::memcpy(&block_[c * kHop], in_fifo_[c].data(), kHop * sizeof(float));
            }
            process_hop();
            fifo_fill_ = 0;
        }

        if (out_avail_ > 0) {
            out[2 * i + 0] = out_fifo_[0][out_read_pos_];
            out[2 * i + 1] = out_fifo_[1][out_read_pos_];
            out_read_pos_++;
            out_avail_--;
        } else {
            // Initial kHop latency priming (2.67 ms at 48 kHz)
            out[2 * i + 0] = 0.0f;
            out[2 * i + 1] = 0.0f;
        }
    }
}

} // namespace ally
