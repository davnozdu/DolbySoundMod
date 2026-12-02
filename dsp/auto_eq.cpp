#include "auto_eq.hpp"
#include "qnn_runtime.hpp"
#include "spatial.hpp"

#include <onnxruntime_c_api.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <dlfcn.h>
#include <mutex>
#include <numeric>
#include <thread>
#include <utility>
#include <unistd.h>
#ifdef __ANDROID__
#include <android/log.h>
#include <sched.h>
#include <sys/resource.h>
#else
enum { ANDROID_LOG_DEBUG = 3, ANDROID_LOG_INFO = 4, ANDROID_LOG_WARN = 5 };
#endif

namespace ally {
namespace {
constexpr int kRate = 16000;
constexpr int kPatch = 15600;
// Discogs-EffNet (Essentia, 2022): MusiCNN-style mel input, 128-frame patches, 400 Discogs
// styles. Three patches (hop 56 frames) cover the last ~3.9 s and are averaged.
constexpr int kGenrePatchRows = 128;
constexpr int kGenrePatches = 3;
constexpr int kGenrePatchHop = 56;
constexpr int kGenreRows = kGenrePatchRows + (kGenrePatches - 1) * kGenrePatchHop;
constexpr int kGenreSamples = 512 + (kGenreRows - 1) * 256;
constexpr int kStyles = 400;
// Decision thresholds on the averaged sigmoid activations (calibrated on labeled clips).
constexpr float kGenreMinimum = 0.15f;
constexpr float kGenreMargin = 1.25f;
// Discogs style -> EQ group, in the model's class order (its metadata "classes"; the
// model is pinned by SHA-256 in tools/fetch_auto_eq_models.sh): 0 other music, 1 metal,
// 2 rock, 3 jazz, 4 classical and film score, 5 electronic, 6 hip hop. Soundtrack and
// Musical count as other music: pop songs with orchestral or cinematic production
// score highest on Soundtrack and were equalized as classical.
constexpr char kStyleGroups[] =
    "0000000000000000004444444444444555555555555555555555555555555555555555555555555555555555555555555555555555555555555555555555555555555555500000000000000000000000000000000000000000066666666666666666666666666333333333333333333333333300000000000000000000000000000000000000000000000000000000000000000000000000022222212212222221121212222121122121122212222221212222221222222212122212222222212221222112120400";
static_assert(sizeof(kStyleGroups) == kStyles + 1, "one group per Discogs style");
constexpr double kPi = 3.14159265358979323846;
// Speech/music (YAMNet) runs every window (~1 s) while deciding, then throttles to
// every ~3 s during steady music so the Hexagon NPU sleeps between checks.
// Discogs-EffNet genre check runs once per kRestWindows (~45 s) of music.
constexpr int kRestWindows = 45;
constexpr int kMaxGenrePasses = 4;
// Release the ONNX sessions (and their HTP context) after this much silence or no audio.
constexpr float kIdleReleaseSeconds = 2.0f;
#ifndef ALLY_EQ_MODEL_DIR
#define ALLY_EQ_MODEL_DIR "/vendor/lib64/soundfx/"
#endif

enum class Eq { Neutral, Speech, Music, Metal, Rock, Jazz, Classical, Electronic, HipHop, Error };
constexpr const char* kNames[] = {
    "neutral", "speech", "music", "metal", "rock", "jazz", "classical", "electronic", "hiphop", "error"
};
// 12-band cascaded minimum-phase parametric EQ (RBJ low-shelf + 10 peaking + high-shelf).
// Zero crossover phase smear; extra resolution in 2-8 kHz keeps highs natural and smooth.
constexpr size_t kEqBands = 12;
constexpr float kEqFreqs[kEqBands] = {
    32.0f, 64.0f, 125.0f, 250.0f, 500.0f, 1000.0f,
    2000.0f, 3200.0f, 5000.0f, 8000.0f, 12000.0f, 16000.0f
};
constexpr float kCurves[][kEqBands] = {
    //  32     64    125    250    500    1k     2k    3.2k    5k     8k    12k    16k
    {  0.0f,  0.0f,  0.0f,  0.0f,  0.0f,  0.0f,  0.0f,  0.0f,  0.0f,  0.0f,  0.0f,  0.0f}, // neutral
    { -2.2f, -1.8f, -0.8f, -0.3f,  0.5f,  1.2f,  1.4f,  0.8f, -0.3f, -0.8f, -0.5f, -0.3f}, // speech
    {  1.2f,  1.0f,  0.5f,  0.0f, -0.2f, -0.2f, -0.2f, -0.5f, -0.6f, -0.5f, -0.3f, -0.2f}, // music
    {  1.5f,  1.2f,  0.4f, -0.4f, -0.4f,  0.0f, -0.2f, -1.2f, -1.4f, -1.0f, -0.6f, -0.4f}, // metal
    {  1.4f,  1.3f,  0.6f, -0.2f, -0.2f,  0.0f,  0.0f, -0.6f, -0.7f, -0.5f, -0.2f, -0.2f}, // rock
    {  1.0f,  1.0f,  0.7f,  0.3f,  0.0f, -0.1f, -0.2f, -0.5f, -0.4f, -0.2f,  0.0f,  0.0f}, // jazz
    {  1.0f,  0.8f,  0.5f,  0.2f,  0.0f, -0.1f, -0.1f, -0.3f, -0.2f,  0.0f,  0.2f,  0.2f}, // classical
    {  2.2f,  2.0f,  0.8f, -0.3f, -0.4f, -0.2f, -0.2f, -0.5f, -0.5f, -0.3f,  0.0f,  0.0f}, // electronic
    {  2.4f,  2.2f,  1.0f, -0.2f, -0.3f,  0.0f,  0.0f, -0.6f, -0.7f, -0.5f, -0.2f, -0.2f}, // hiphop
    {  0.0f,  0.0f,  0.0f,  0.0f,  0.0f,  0.0f,  0.0f,  0.0f,  0.0f,  0.0f,  0.0f,  0.0f}, // error
};
constexpr float kRoomScale[] = {
    1.00f, // neutral
    0.35f, // speech: intimate & dry
    1.00f, // music
    0.90f, // metal: tighter stage for fast drums/guitars
    1.00f, // rock
    1.12f, // jazz: warm intimate club
    1.20f, // classical: fuller concert hall
    0.92f, // electronic: tight punchy space
    0.90f, // hiphop: tight punchy low-end
    1.00f, // error
};
static_assert(std::size(kRoomScale) == std::size(kCurves), "one room scale per EQ profile");

// Stereo RBJ parametric biquad (Direct-Form II Transposed) with smooth coefficient updates.
struct ParametricBand {
    float b0 = 1.0f, b1 = 0.0f, b2 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    float z1[2]{}, z2[2]{};
    float last_db = 0.0f;
    bool active = false;

    void reset() {
        z1[0] = z1[1] = z2[0] = z2[1] = 0.0f;
        b0 = 1.0f; b1 = b2 = a1 = a2 = 0.0f;
        last_db = 0.0f;
        active = false;
    }

    void update(size_t band, float gain_db, float sample_rate) {
        if (std::abs(gain_db) < 0.01f) {
            if (active) reset();
            return;
        }
        if (active && std::abs(gain_db - last_db) < 0.005f) return;
        last_db = gain_db;
        active = true;
        const double A = std::pow(10.0, gain_db / 40.0);
        const double w0 = 2.0 * kPi * std::min<double>(kEqFreqs[band], sample_rate * 0.45) / sample_rate;
        const double c = std::cos(w0);
        const double s = std::sin(w0);
        double nb0, nb1, nb2, na0, na1, na2;
        if (band == 0) {
            // Low-shelf (Q = 0.707)
            const double alpha = s / std::sqrt(2.0);
            const double two_sqrt_a_alpha = 2.0 * std::sqrt(A) * alpha;
            nb0 = A * ((A + 1.0) - (A - 1.0) * c + two_sqrt_a_alpha);
            nb1 = 2.0 * A * ((A - 1.0) - (A + 1.0) * c);
            nb2 = A * ((A + 1.0) - (A - 1.0) * c - two_sqrt_a_alpha);
            na0 = (A + 1.0) + (A - 1.0) * c + two_sqrt_a_alpha;
            na1 = -2.0 * ((A - 1.0) + (A + 1.0) * c);
            na2 = (A + 1.0) + (A - 1.0) * c - two_sqrt_a_alpha;
        } else if (band == kEqBands - 1) {
            // High-shelf (Q = 0.707)
            const double alpha = s / std::sqrt(2.0);
            const double two_sqrt_a_alpha = 2.0 * std::sqrt(A) * alpha;
            nb0 = A * ((A + 1.0) + (A - 1.0) * c + two_sqrt_a_alpha);
            nb1 = -2.0 * A * ((A - 1.0) + (A + 1.0) * c);
            nb2 = A * ((A + 1.0) + (A - 1.0) * c - two_sqrt_a_alpha);
            na0 = (A + 1.0) - (A - 1.0) * c + two_sqrt_a_alpha;
            na1 = 2.0 * ((A - 1.0) - (A + 1.0) * c);
            na2 = (A + 1.0) - (A - 1.0) * c - two_sqrt_a_alpha;
        } else {
            // Musical peaking EQ (Q = 1.4)
            const double alpha = s / (2.0 * 1.4);
            nb0 = 1.0 + alpha * A;
            nb1 = -2.0 * c;
            nb2 = 1.0 - alpha * A;
            na0 = 1.0 + alpha / A;
            na1 = -2.0 * c;
            na2 = 1.0 - alpha / A;
        }
        b0 = static_cast<float>(nb0 / na0);
        b1 = static_cast<float>(nb1 / na0);
        b2 = static_cast<float>(nb2 / na0);
        a1 = static_cast<float>(na1 / na0);
        a2 = static_cast<float>(na2 / na0);
    }

    void process(float* buf, int ch, int frames) {
        if (!active) return;
        float s1 = z1[ch], s2 = z2[ch];
        for (int i = 0; i < frames; ++i) {
            const float x = buf[i];
            const float y = b0 * x + s1;
            s1 = b1 * x - a1 * y + s2;
            s2 = b2 * x - a2 * y;
            buf[i] = y;
        }
        z1[ch] = s1;
        z2[ch] = s2;
    }
};

class Models {
public:
    ~Models() {
        if (genre_) api_->ReleaseSession(genre_);
        if (audio_) api_->ReleaseSession(audio_);
        if (qnn_audio_) {
            const std::lock_guard<std::mutex> lock(qnn_mutex());
            api_->ReleaseSession(qnn_audio_);
        }
        if (qnn_options_) api_->ReleaseSessionOptions(qnn_options_);
        if (memory_) api_->ReleaseMemoryInfo(memory_);
        if (options_) api_->ReleaseSessionOptions(options_);
        if (env_) api_->ReleaseEnv(env_);
        if (lib_) dlclose(lib_);
    }

    bool open() {
        constexpr const char* qnn = ALLY_EQ_MODEL_DIR "ally-qnn/libonnxruntime.so";
        if (access(qnn, R_OK) == 0) lib_ = dlopen(qnn, RTLD_NOW | RTLD_LOCAL);
        const bool qnn_runtime_loaded = lib_ != nullptr;
        if (!lib_) lib_ = dlopen(ALLY_EQ_MODEL_DIR "libonnxruntime.so", RTLD_NOW | RTLD_LOCAL);
        if (!lib_) lib_ = dlopen("libonnxruntime.so", RTLD_NOW | RTLD_LOCAL);
        if (!lib_) return false;
        auto base = reinterpret_cast<const OrtApiBase* (*)()>(dlsym(lib_, "OrtGetApiBase"));
        if (!base || !(api_ = base()->GetApi(ORT_API_VERSION))) return false;
        const bool ready = ok(api_->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "AllyAutoEq", &env_)) &&
                           ok(api_->CreateSessionOptions(&options_)) &&
                           ok(api_->SetIntraOpNumThreads(options_, 1)) &&
                           ok(api_->SetInterOpNumThreads(options_, 1)) &&
                           ok(api_->AddSessionConfigEntry(options_, "session.intra_op.allow_spinning", "0")) &&
                           ok(api_->DisableCpuMemArena(options_)) &&
                           ok(api_->CreateCpuMemoryInfo(OrtDeviceAllocator, OrtMemTypeDefault, &memory_)) &&
                           ok(api_->CreateSession(env_, ALLY_EQ_MODEL_DIR "yamnet.onnx", options_, &audio_));
        if (ready && qnn_runtime_loaded) enable_qnn();
        return ready;
    }

    template <size_t D, size_t N>
    bool run(bool genre, std::vector<float>& features, const int64_t (&shape)[D],
             std::array<float, N>& scores) {
        const std::lock_guard<std::mutex> lock(mutex_);
        if (genre && !genre_ && !open_genre()) return false;
        const char* input_name = genre ? "melspectrogram" : "audio";
        const char* output_name = genre ? "activations" : "class_scores";
        OrtValue* input = nullptr;
        if (!ok(api_->CreateTensorWithDataAsOrtValue(
                memory_, features.data(), features.size() * sizeof(float), shape, D,
                ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &input))) {
            return false;
        }
        // Genre stays on the CPU: measured on the phone, the fp16 HTP result ran up to
        // 0.09 below the CPU's group scores (rock 0.20 -> 0.16 against a 0.15 threshold),
        // while the model runs about once per 25 s, so the HTP would only cost accuracy.
        OrtSession* npu = genre ? nullptr : (qnn_healthy_ ? qnn_audio_ : nullptr);
        bool done = false;
        if (npu) {
            // Another model holding the HTP is not worth waiting for: use the CPU.
            std::unique_lock<std::mutex> qnn_lock(qnn_mutex(), std::try_to_lock);
            if (qnn_lock) {
                const auto start = std::chrono::steady_clock::now();
                const bool ran = infer(npu, input_name, input, output_name, scores);
                const float ms = std::chrono::duration<float, std::milli>(
                    std::chrono::steady_clock::now() - start).count();
                const char* model = "YAMNet";
                if (!ran) {
                    // Background thread with seconds of slack: a slow run is fine, only a
                    // failure moves the model to the CPU for good.
                    qnn_healthy_ = false;
                    log(ANDROID_LOG_WARN, "%s HTP failed after %.2f ms, using CPU", model, ms);
                } else {
                    done = true;
                    log(ANDROID_LOG_DEBUG, "%s HTP %.2f ms", model, ms);
                }
            }
        }
        if (!done) done = infer(genre ? genre_ : audio_, input_name, input, output_name, scores);
        api_->ReleaseValue(input);
        return done;
    }

private:
    __attribute__((format(printf, 2, 3)))
    static void log(int priority, const char* format, ...) {
#ifdef __ANDROID__
        va_list args;
        va_start(args, format);
        __android_log_vprint(priority, "AllyAutoEq", format, args);
        va_end(args);
#else
        (void)priority, (void)format;
#endif
    }

    // tools/prepare_effnet.py fixes the batch to kGenrePatches and drops the unused
    // embeddings output, whose Identity the HTP rejects.
    bool open_genre() {
        return ok(api_->CreateSession(env_, ALLY_EQ_MODEL_DIR "discogs-effnet-htp.onnx", options_, &genre_));
    }

    void enable_qnn() {
        if (!ok(api_->CloneSessionOptions(options_, &qnn_options_))) return;
        const char* keys[] = {"backend_path", "enable_htp_fp16_precision",
                              "htp_performance_mode", "qnn_context_priority"};
        const char* values[] = {ALLY_EQ_MODEL_DIR "ally-qnn/libQnnHtp.so", "1", kQnnBackgroundMode, "low"};
        const bool provider = ok(api_->AddSessionConfigEntry(qnn_options_, "session.disable_cpu_ep_fallback", "1")) &&
                              with_qnn_library_path(ALLY_EQ_MODEL_DIR "ally-qnn/", [&] {
                                  return ok(api_->SessionOptionsAppendExecutionProvider(qnn_options_, "QNN", keys,
                                                                                         values, 4));
                              });
        if (!provider) {
            api_->ReleaseSessionOptions(qnn_options_);
            qnn_options_ = nullptr;
            return;
        }
        qnn_healthy_ = with_qnn_library_path(ALLY_EQ_MODEL_DIR "ally-qnn/", [&] {
            return create_cached_qnn_session(api_, env_, qnn_options_, ALLY_EQ_MODEL_DIR "yamnet.onnx",
                                             "yamnet_ctx.onnx", &qnn_audio_,
                                             [this](OrtStatus* st) { return ok(st); });
        });
        // Only YAMNet uses the HTP; its session keeps what it needs.
        api_->ReleaseSessionOptions(qnn_options_);
        qnn_options_ = nullptr;
        if (qnn_healthy_) log(ANDROID_LOG_INFO, "YAMNet HTP ready");
    }

    template <size_t N>
    bool infer(OrtSession* session, const char* input_name, OrtValue* input,
               const char* output_name, std::array<float, N>& scores) {
        OrtValue* output = nullptr;
        float* data = nullptr;
        bool done = ok(api_->Run(session, nullptr, &input_name, &input, 1, &output_name, 1, &output)) &&
                    ok(api_->GetTensorMutableData(output, reinterpret_cast<void**>(&data)));
        if (done) {
            std::copy_n(data, N, scores.begin());
            done = std::all_of(scores.begin(), scores.end(), [](float x) { return std::isfinite(x); });
        }
        if (output) api_->ReleaseValue(output);
        return done;
    }

    bool ok(OrtStatus* status) const {
        if (!status) return true;
#ifdef __ANDROID__
        __android_log_print(ANDROID_LOG_WARN, "AllyAutoEq", "%s", api_->GetErrorMessage(status));
#endif
        api_->ReleaseStatus(status);
        return false;
    }
    void* lib_ = nullptr;
    const OrtApi* api_ = nullptr;
    OrtEnv* env_ = nullptr;
    OrtSessionOptions* options_ = nullptr;
    OrtMemoryInfo* memory_ = nullptr;
    OrtSession* audio_ = nullptr;
    OrtSession* genre_ = nullptr;
    OrtSession* qnn_audio_ = nullptr;
    OrtSessionOptions* qnn_options_ = nullptr;   // CPU options plus the QNN provider
    bool qnn_healthy_ = false;
    std::mutex mutex_;
};

std::shared_ptr<Models> acquire_models() {
    static std::mutex mutex;
    static std::weak_ptr<Models> shared;
    const std::lock_guard<std::mutex> lock(mutex);
    if (auto active = shared.lock()) return active;
    auto opened = std::make_shared<Models>();
    if (!opened->open()) return {};
    shared = opened;
    return opened;
}

// Both models use 512-point FFTs, with different windows and mel filter banks.
struct Features {
    explicit Features(bool genre)
        : frame_size(genre ? 512 : 400), step(genre ? 256 : 160),
          rows(genre ? kGenreRows : 96), bands(genre ? 96 : 64),
          mel(257 * bands), output(rows * bands) {
        for (int i = 0; i < frame_size; ++i) {
            window[i] = 0.5 - 0.5 * std::cos(2 * kPi * i / (genre ? frame_size - 1 : frame_size));
        }
        const double log_step = std::log(6.4) / 27;
        auto htk = [](double hz) { return 1127 * std::log1p(hz / 700); };
        auto edge = [&](int index) {
            const double fraction = static_cast<double>(index) / (bands + 1);
            if (!genre) return htk(125) + fraction * (htk(7500) - htk(125));
            const double point = fraction * (15 + std::log(8.0) / log_step);
            return point <= 15 ? point * 1000 / 15 : 1000 * std::exp(log_step * (point - 15));
        };
        for (int bin = 0; bin <= 256; ++bin) {
            const double hz = bin * (kRate / 512.0);
            const double x = genre ? hz : htk(hz);
            for (int band = 0; band < bands; ++band) {
                const double low = edge(band), mid = edge(band + 1), high = edge(band + 2);
                const double value = std::max(0.0, std::min((x - low) / (mid - low), (high - x) / (high - mid)));
                mel[bin * bands + band] = genre ? 2 * value / (high - low) : value;
            }
        }
    }

    void compute(const float* audio, bool genre) {
        for (int row = 0; row < rows; ++row) {
            for (int i = 0; i < frame_size; ++i) frame[i] = window[i] * audio[row * step + i];
            fft.forward(frame.data(), spectrum.data());
            auto* dest = output.data() + row * bands;
            std::fill_n(dest, bands, 0.0f);
            for (int bin = 0; bin <= 256; ++bin) {
                const float power = std::norm(spectrum[bin]);
                const float weight = genre ? power : std::sqrt(power);
                for (int band = 0; band < bands; ++band) dest[band] += weight * mel[bin * bands + band];
            }
            for (int band = 0; band < bands; ++band) {
                dest[band] = genre ? std::log10(1.0f + 10000 * dest[band]) : std::log(dest[band] + 0.001f);
            }
        }
    }

    int frame_size, step, rows, bands;
    RealFFT fft{512};
    std::array<float, 512> window{}, frame{};
    std::array<std::complex<float>, 257> spectrum{};
    std::vector<float> mel, output;
};

class Resampler {
public:
    explicit Resampler(float rate) : ratio_(rate / kRate) {
        // A short windowed-sinc anti-aliasing filter with fractional phases.
        const double cutoff = 0.48 / std::max(1.0, ratio_);
        for (size_t phase = 0; phase < kernel_.size(); ++phase) {
            auto& taps = kernel_[phase];
            for (int tap = 0; tap < 64; ++tap) {
                const double x = tap - 31 - static_cast<double>(phase) / kernel_.size();
                const double angle = 2 * kPi * cutoff * x;
                const double sinc = angle == 0 ? 1 : std::sin(angle) / angle;
                taps[tap] = 2 * cutoff * sinc * (0.5 + 0.5 * std::cos(kPi * x / 33));
            }
            const float sum = std::accumulate(taps.begin(), taps.end(), 0.0f);
            for (float& tap : taps) tap /= sum;
        }
    }

    std::vector<float> convert(const std::vector<float>& audio) const {
        std::vector<float> mono(kPatch);
        for (int i = 0; i < kPatch; ++i) {
            const double position = i * ratio_;
            const int base = static_cast<int>(position);
            const auto& taps = kernel_[static_cast<size_t>((position - base) * kernel_.size())];
            for (int tap = 0; tap < 64; ++tap) {
                const int sample = base + tap - 31;
                if (sample >= 0 && sample < static_cast<int>(audio.size())) {
                    mono[i] += audio[sample] * taps[tap];
                }
            }
        }
        return mono;
    }

private:
    double ratio_;
    std::array<std::array<float, 64>, 64> kernel_{};
};

template <size_t N>
float peak(const std::array<float, N>& scores, std::initializer_list<int> labels) {
    float best = 0.0f;
    for (int label : labels) best = std::max(best, scores[label]);
    return best;
}

struct Tag { Eq profile; float score; };

template <size_t N>
Tag best_tag(std::array<Tag, N>& tags) {
    std::sort(tags.begin(), tags.end(), [](Tag a, Tag b) { return a.score > b.score; });
    return tags[0];
}

Eq audio_profile(std::array<float, 521>& scores) {
    for (float& score : scores) score = 1.0f / (1.0f + std::exp(-score));
    const float speech = peak(scores, {0, 1, 2, 3, 5});
    std::array<Tag, 6> tags{{
        {Eq::Metal, scores[215]}, {Eq::Rock, peak(scores, {214, 216, 217, 218, 219, 220})},
        {Eq::Jazz, peak(scores, {225, 230})}, {Eq::Classical, peak(scores, {232, 233})},
        {Eq::Electronic, peak(scores, {234, 235, 236, 237, 238, 239, 240, 241, 242})},
        {Eq::HipHop, scores[212]},
    }};
    const auto top = best_tag(tags);
    const float music = std::max(top.score, peak(scores, {24, 132}));
    if (speech >= 0.55f && speech > music + 0.14f) return Eq::Speech;
    if (music < 0.50f) return Eq::Neutral;
    return top.score >= 0.42f && top.score > tags[1].score + 0.07f && speech < 0.55f
           ? top.profile : Eq::Music;
}

using Groups = std::array<float, 7>;

// Average the patches, then score each EQ group by its strongest style.
Groups style_groups(const std::array<float, kGenrePatches * kStyles>& scores) {
    Groups group{};
    for (int style = 0; style < kStyles; ++style) {
        float mean = 0.0f;
        for (int patch = 0; patch < kGenrePatches; ++patch) mean += scores[patch * kStyles + style];
        mean /= kGenrePatches;
        const int g = kStyleGroups[style] - '0';
        group[g] = std::max(group[g], mean);
    }
    return group;
}

// Decides on the group scores averaged over every genre pass of the current probe, so
// one ambiguous window cannot flip the result.
Eq genre_profile(const Groups& group, Eq fallback) {
#ifndef __ANDROID__
    if (std::getenv("ALLY_EQ_DEBUG")) {
        std::fprintf(stderr, "genre groups: other %.2f metal %.2f rock %.2f jazz %.2f classical %.2f "
                     "electronic %.2f hiphop %.2f\n", group[0], group[1], group[2], group[3], group[4],
                     group[5], group[6]);
    }
#endif
    std::array<Tag, 6> tags{{
        {Eq::Metal, group[1]}, {Eq::Rock, group[2]}, {Eq::Jazz, group[3]},
        {Eq::Classical, group[4]}, {Eq::Electronic, group[5]}, {Eq::HipHop, group[6]},
    }};
    const auto top = best_tag(tags);
    // Metal styles also light up rock; let a clear metal score win over its parent.
    if (top.profile == Eq::Rock && group[1] >= kGenreMinimum && group[1] >= 0.6f * group[2]) return Eq::Metal;
    const float competitor = std::max(tags[1].score, group[0]);
    return top.score >= kGenreMinimum && top.score > competitor * kGenreMargin ? top.profile : fallback;
}

} // namespace

struct AutoEq::Impl {
    explicit Impl(float sample_rate)
        : rate(sample_rate), capture(std::ceil(kPatch * rate / kRate)), job(capture.size()),
          slew(1 - std::exp(-kHop / (rate * 0.65f))) {
        gains_db.fill(0.0f);
    }

    ~Impl() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stopping = true;
        }
        cv.notify_one();
        if (worker.joinable()) worker.join();
    }

    Eq profile() const {
        const auto value = result.load(std::memory_order_relaxed);
        return (value >> 8) == generation ? static_cast<Eq>(value & 255) : Eq::Neutral;
    }

    void invalidate() {
        ++generation;
        filled = 0;
    }

    void request_release() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            pending = false;
            release = true;
        }
        cv.notify_one();
    }

    void reset_filter() {
        for (auto& b : bands) b.reset();
        gains_db.fill(0.0f);
        room_gain = 1.0f;
    }

    void run() {
#ifdef __ANDROID__
        sched_param priority{};
        sched_setscheduler(0, SCHED_OTHER, &priority);
        setpriority(PRIO_PROCESS, 0, 5);
#endif
        Resampler resampler(rate);
        Features yamnet(false), musicnn(true);  // musicnn: the MusiCNN-style mel input EffNet uses
        std::shared_ptr<Models> models;
        std::vector<float> window(std::ceil(kPatch * rate / kRate));
        std::deque<std::vector<float>> music;
        std::array<float, kGenreSamples> genre_audio{};
        std::vector<float> genre_batch(kGenrePatches * kGenrePatchRows * 96);
        uint64_t previous = 0;
        Eq vote = Eq::Neutral;
        int count = 0;
        int silent_windows = 0;
        Eq known_genre = Eq::Neutral;   // last confident genre of this stream
        int genre_rest = 0;             // music windows that reuse known_genre
        int genre_passes = 0;           // EffNet passes of the current check
        Groups group_sum{};
        const int idle_windows = static_cast<int>(kIdleReleaseSeconds * rate / window.size()) + 1;
        auto restart_genre = [&] {
            music.clear();
            genre_passes = 0;
            group_sum = {};
        };
        auto release_models = [&] {
            if (!models) return;
            models.reset();
#ifdef __ANDROID__
            __android_log_print(ANDROID_LOG_INFO, "AllyAutoEq", "classification models released");
#endif
        };
        while (true) {
            uint64_t token = 0;
            bool release_requested;
            {
                std::unique_lock<std::mutex> lock(mutex);
                cv.wait(lock, [&] { return stopping || pending || release; });
                if (stopping) return;
                release_requested = std::exchange(release, false);
                if (pending) {
                    pending = false;
                    token = job_generation;
                    window.swap(job);
                }
            }
            if (release_requested) {
                release_models();
                restart_genre();
                silent_windows = 0;
            }
            if (token == 0) continue;
            if (token != previous) {
                previous = token;
                vote = Eq::Neutral;
                count = 0;
                known_genre = Eq::Neutral;
                genre_rest = 0;
                restart_genre();
            }
            const float energy = std::inner_product(window.begin(), window.end(), window.begin(), 0.0f);
            const float rms = std::sqrt(energy / window.size());
            const bool audible = std::isfinite(rms) && rms >= 1e-5f;
            silent_windows = audible ? 0 : silent_windows + 1;
            if (!audible && silent_windows >= idle_windows) release_models();

            // During steady music (between genre checks), only wake YAMNet / HTP on
            // every 3rd window (~3 s) instead of every 0.975 s to save battery.
            if (audible && genre_rest > 0 && genre_wanted.load(std::memory_order_relaxed)) {
                --genre_rest;
                if (genre_rest % 3 != 0) continue;
            }

            // Speech or music: every window (~1 s), in every profile. Films and games
            // change between dialogue, music and effects within seconds.
            Eq candidate = Eq::Neutral;
            std::vector<float> mono;
            if (audible) {
                if (!models) models = acquire_models();
                mono = resampler.convert(window);
                // AudioFlinger can attenuate samples before the session effect.
                // Normalize only the analysis copy so playback volume cannot mute classification.
                const float gain = std::clamp(0.04f / rms, 1.0f, 512.0f);
                for (float& sample : mono) sample *= gain;
                yamnet.compute(mono.data(), false);
                std::array<float, 521> audio_scores{};
                const int64_t audio_shape[] = {1, 1, 96, 64};
                candidate = models && models->run(false, yamnet.output, audio_shape, audio_scores)
                    ? audio_profile(audio_scores) : Eq::Error;
            }

            // Genre: only for the music profile, and only once per ~20 s of music - a
            // genre changes with the track, not within seconds.
            bool pending_genre = false;
            const bool musical = candidate >= Eq::Music && candidate < Eq::Error;
            if (!musical) {
                genre_rest = 0;
                restart_genre();
            } else if (!genre_wanted.load(std::memory_order_relaxed)) {
                candidate = Eq::Music;
            } else if (genre_rest > 0) {
                candidate = known_genre > Eq::Music ? known_genre : Eq::Music;
            } else {
                if (music.size() == 4) music.pop_front();
                music.push_back(std::move(mono));
                if (music.size() < 4) {
                    pending_genre = known_genre <= Eq::Music;
                    candidate = known_genre > Eq::Music ? known_genre : Eq::Music;
                } else {
                    constexpr int first = 4 * kPatch - kGenreSamples;
                    auto end = std::copy(music.front().begin() + first, music.front().end(), genre_audio.begin());
                    for (size_t i = 1; i < music.size(); ++i) end = std::copy(music[i].begin(), music[i].end(), end);
                    musicnn.compute(genre_audio.data(), true);
                    // Three overlapping 128-frame patches, laid out as one batch.
                    for (int patch = 0; patch < kGenrePatches; ++patch) {
                        std::copy_n(musicnn.output.begin() + patch * kGenrePatchHop * 96,
                                    kGenrePatchRows * 96, genre_batch.begin() + patch * kGenrePatchRows * 96);
                    }
                    std::array<float, kGenrePatches * kStyles> genre_scores{};
                    const int64_t genre_shape[] = {kGenrePatches, kGenrePatchRows, 96};
                    if (!models->run(true, genre_batch, genre_shape, genre_scores)) {
                        candidate = Eq::Error;
                    } else {
                        // Scores are averaged over the passes of this check, so one
                        // ambiguous window cannot flip the result.
                        const Groups current = style_groups(genre_scores);
                        for (size_t g = 0; g < group_sum.size(); ++g) group_sum[g] += current[g];
                        ++genre_passes;
                        Groups mean{};
                        for (size_t g = 0; g < mean.size(); ++g) mean[g] = group_sum[g] / genre_passes;
                        const Eq genre = genre_profile(mean, Eq::Music);
                        {
                            // Diagnostics: group means and this pass's three strongest
                            // styles (indices into the model's "classes").
                            std::array<std::pair<float, int>, kStyles> ranked{};
                            for (int style = 0; style < kStyles; ++style) {
                                float m = 0.0f;
                                for (int patch = 0; patch < kGenrePatches; ++patch) m += genre_scores[patch * kStyles + style];
                                ranked[style] = {m / kGenrePatches, style};
                            }
                            std::partial_sort(ranked.begin(), ranked.begin() + 3, ranked.end(),
                                              [](auto x, auto y) { return x.first > y.first; });
#ifdef __ANDROID__
                            __android_log_print(ANDROID_LOG_DEBUG, "AllyAutoEq", "genre pass %d: other %.2f metal %.2f rock %.2f jazz %.2f "
                                "classical %.2f electronic %.2f hiphop %.2f; top styles %d:%.2f %d:%.2f %d:%.2f -> %s",
                                genre_passes, mean[0], mean[1], mean[2], mean[3], mean[4], mean[5], mean[6],
                                ranked[0].second, ranked[0].first, ranked[1].second, ranked[1].first,
                                ranked[2].second, ranked[2].first, kNames[static_cast<size_t>(genre)]);
#endif
                        }
                        if (genre != Eq::Music) {
                            known_genre = genre;
                        } else if (genre_passes >= kMaxGenrePasses) {
                            // Track no longer matches a specific genre (e.g. switched to pop/other):
                            // return to neutral music curve instead of staying stuck on the old genre.
                            known_genre = Eq::Music;
                        }
                        // Confident, or unsure after kMaxGenrePasses: rest until the next check.
                        if (genre != Eq::Music || genre_passes >= kMaxGenrePasses) {
                            genre_rest = kRestWindows;
                            restart_genre();
                        } else {
                            pending_genre = known_genre <= Eq::Music;
                        }
                        candidate = known_genre > Eq::Music ? known_genre : Eq::Music;
                    }
                }
            }
#ifdef __ANDROID__
            __android_log_print(ANDROID_LOG_DEBUG, "AllyAutoEq", "window rms=%.5f candidate=%s%s",
                                rms, kNames[static_cast<size_t>(candidate)], pending_genre ? " (genre pending)" : "");
#endif
            // Two agreeing windows (~2 s) before the curve moves; the gains then glide
            // over ~0.65 s. While the first genre check of a music passage runs, the
            // previous curve stays.
            if (pending_genre) continue;
            count = candidate == vote ? std::min(count + 1, 2) : 1;
            vote = candidate;
            if (count >= 2 || candidate == Eq::Error) {
                result.store((token << 8) | static_cast<uint64_t>(candidate), std::memory_order_relaxed);
            }
        }
    }

    float rate;
    std::vector<float> capture, job;
    size_t filled = 0;
    uint64_t generation = 1, job_generation = 0;
    std::atomic<uint64_t> result{0};
    bool on = false, pending = false, stopping = false, release = false;
    std::atomic<bool> genre_wanted{false};  // music profile: refine music by genre
    std::mutex mutex;
    std::condition_variable cv;
    std::thread worker;
    std::array<ParametricBand, kEqBands> bands{};
    std::array<float, kEqBands> gains_db{};
    float room_gain = 1.0f;
    float slew;
};

AutoEq::AutoEq() = default;
AutoEq::~AutoEq() = default;

void AutoEq::init(float rate) {
    if (rate == rate_) return;
    const bool active = enabled();
    impl_.reset();
    rate_ = rate;
    set_enabled(active);
}

void AutoEq::reset() {
    if (!impl_) return;
    impl_->invalidate();
    impl_->reset_filter();
}

void AutoEq::release_for_idle() {
    if (!enabled()) return;
    impl_->invalidate();
    impl_->request_release();
}

void AutoEq::set_genre(bool enabled) {
    genre_ = enabled;
    if (impl_) impl_->genre_wanted.store(enabled, std::memory_order_relaxed);
}

void AutoEq::set_enabled(bool enabled) {
    if (enabled && !impl_) {
        impl_ = std::make_unique<Impl>(rate_);
        impl_->genre_wanted.store(genre_, std::memory_order_relaxed);
    }
    if (!impl_ || impl_->on == enabled) return;
    impl_->invalidate();
    impl_->on = enabled;
    if (!enabled && impl_->worker.joinable()) impl_->request_release();
    if (enabled && !impl_->worker.joinable()) {
        impl_->worker = std::thread(&Impl::run, impl_.get());
    }
}

bool AutoEq::enabled() const {
    return impl_ && impl_->on;
}

void AutoEq::observe(const float* left, const float* right) {
    if (!enabled() || impl_->profile() == Eq::Error) return;
    auto& state = *impl_;
    for (int i = 0; i < kHop; ++i) {
        state.capture[state.filled++] = 0.5f * (left[i] + right[i]);
        if (state.filled != state.capture.size()) continue;
        state.filled = 0;
        std::unique_lock<std::mutex> lock(state.mutex, std::try_to_lock);
        if (!lock || state.pending) continue;
        state.capture.swap(state.job);
        state.job_generation = state.generation;
        state.pending = true;
        lock.unlock();
        state.cv.notify_one();
    }
}

void AutoEq::apply(float* left, float* right) {
    if (!impl_) return;
    auto& state = *impl_;
    const size_t prof = static_cast<size_t>(state.profile());
    const auto& target = kCurves[prof];
    state.room_gain += (kRoomScale[prof] - state.room_gain) * state.slew;
    bool any_active = false;
    for (size_t b = 0; b < kEqBands; ++b) {
        state.gains_db[b] += (target[b] - state.gains_db[b]) * state.slew;
        state.bands[b].update(b, state.gains_db[b], state.rate);
        any_active |= state.bands[b].active;
    }
    if (!any_active) return;
    for (size_t b = 0; b < kEqBands; ++b) {
        if (!state.bands[b].active) continue;
        state.bands[b].process(left, 0, kHop);
        state.bands[b].process(right, 1, kHop);
    }
}

float AutoEq::room_scale() const {
    return impl_ ? impl_->room_gain : 1.0f;
}

const char* AutoEq::profile() const {
    return kNames[impl_ ? static_cast<size_t>(impl_->profile()) : 0];
}

} // namespace ally
