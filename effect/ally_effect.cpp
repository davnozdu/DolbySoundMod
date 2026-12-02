#include "fmq_helper.hpp"
#include "../dsp/spatial.hpp"

#include <aidl/android/hardware/audio/effect/BnEffect.h>
#include <aidl/android/hardware/audio/effect/Descriptor.h>
#include <aidl/android/hardware/audio/effect/IEffect.h>
#include <aidl/android/media/audio/common/AudioChannelLayout.h>
#include <aidl/android/media/audio/common/AudioUuid.h>
#include <android/log.h>
#include <dlfcn.h>

#include <algorithm>
#include <chrono>
#include <atomic>
#include <cstring>
#include <unistd.h>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#define LOG_TAG "AllySoundAidl"
#define ALOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define ALOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace aidl::android::hardware::audio::effect {

namespace {

using aidl::android::media::audio::common::AudioChannelLayout;
using aidl::android::media::audio::common::AudioUuid;

// AudioUuid holds a std::vector (not a literal type), so these are `const`,
// not `constexpr`. Every component is int32_t in the AIDL struct: casting the
// clockSeq half-word to int16_t turns 0x8000 into -32768 while the framework
// (and the HAL, which parses the config string) uses +32768, so the descriptor
// never matched the configured UUID and the HAL dropped the effect.
// Implementation UUID: a117500d-0001-4000-8000-000000000001
const AudioUuid kImplUuid = {
    static_cast<int32_t>(0xa117500d),
    0x0001,
    0x4000,
    0x8000,
    {0x00, 0x00, 0x00, 0x00, 0x00, 0x01},
};

// Type UUID: LoudnessEnhancer (fe3199be-aed0-413f-87bb-11260eb63cf1)
// Universally accepted by AudioFlinger on any MIXER session.
const AudioUuid kTypeUuid = {
    static_cast<int32_t>(0xfe3199be),
    0xaed0,
    0x413f,
    0x87bb,
    {0x11, 0x26, 0x0e, 0xb6, 0x3c, 0xf1},
};

int channel_count_from_layout(const AudioChannelLayout& layout) {
    if (layout.getTag() == AudioChannelLayout::layoutMask) {
        int32_t mask = layout.get<AudioChannelLayout::layoutMask>();
        return __builtin_popcount(static_cast<uint32_t>(mask));
    }
    if (layout.getTag() == AudioChannelLayout::indexMask) {
        int32_t mask = layout.get<AudioChannelLayout::indexMask>();
        return __builtin_popcount(static_cast<uint32_t>(mask));
    }
    return 2;
}

// Oplus "audiox" effect uuid (41f6c0f4-5d8f-11ec-bf63-0242ac130002): the vendor
// HAL only creates effects it can load through its own library list, so the
// module also ships this library under the Oplus name and answers for this uuid.
const AudioUuid kOplusUuid = {
    static_cast<int32_t>(0x41f6c0f4),
    0x5d8f,
    0x11ec,
    0xbf63,
    {0x02, 0x42, 0xac, 0x13, 0x00, 0x02},
};

static bool is_known_uuid(const AudioUuid& u) {
    return u == kImplUuid || u == kOplusUuid;
}

// EXPERIMENT (flag: /data/adb/allysound/borrow_status)
//
// The client in audioserver rejects the status queue this library creates: right after
// open() it drops the effect with "handleSetConfig ... Failed". The vendor effect library
// hands back the very same layout (quantum 12, four grantors, one fd) and is accepted, so
// the difference has to be in the descriptor itself - the only thing that differs is the
// backing object: the vendor hands out a /dev/ashmem character-device fd (st_size 0), we
// hand out a memfd (st_size 4096). This makes open() return the vendor's status queue
// verbatim to find out whether the descriptor is really what the client refuses.
static std::shared_ptr<IEffect> g_stock_effect;
static bool g_stock_load_tried = false;

static bool borrow_vendor_status(const Parameter::Common& common,
                                 IEffect::OpenEffectReturn* out) {
    if (!g_stock_load_tried) {
        g_stock_load_tried = true;
        void* lib = dlopen("/odm/lib64/soundfx/libOplusAudioxAidl.so", RTLD_NOW);
        if (lib == nullptr) {
            ALOGE("borrow_status: dlopen failed: %s", dlerror());
            return false;
        }
        using CreateFn = int (*)(const AudioUuid*, std::shared_ptr<IEffect>*);
        auto create = reinterpret_cast<CreateFn>(dlsym(lib, "createEffect"));
        if (create == nullptr) {
            ALOGE("borrow_status: no createEffect in the vendor library");
            return false;
        }
        AudioUuid uuid = kOplusUuid;
        std::shared_ptr<IEffect> fx;
        const int rc = create(&uuid, &fx);
        if (rc != 0 || fx == nullptr) {
            ALOGE("borrow_status: vendor createEffect rc=%d", rc);
            return false;
        }
        g_stock_effect = fx;
    }
    if (g_stock_effect == nullptr) return false;
    const auto st = g_stock_effect->open(common, std::nullopt, out);
    if (!st.isOk()) {
        ALOGE("borrow_status: vendor open failed");
        return false;
    }
    return true;
}

Descriptor make_descriptor(const AudioUuid& impl) {
    Descriptor desc;
    // The Oplus slot reports itself exactly like the vendor library does: its own uuid is
    // also its type uuid. AudioFlinger looks effects up by the (type, uuid) pair, so a
    // different type here makes createEffect fail with -2 even though the uuid matches.
    if (impl == kOplusUuid) {
        desc.common.id.type = kOplusUuid;
        desc.common.name = "OplusAudioX";
        desc.common.implementor = "Oplus Holdings Corp.";
    } else {
        desc.common.id.type = kTypeUuid;
        desc.common.name = "Ally Sound Lab";
        desc.common.implementor = "AllySoundKSU";
    }
    desc.common.id.uuid = impl;
    desc.common.flags.type = Flags::Type::INSERT;
    desc.common.flags.insert = Flags::Insert::FIRST;
    desc.common.flags.volume = Flags::Volume::NONE;
    desc.common.flags.hwAcceleratorMode = Flags::HardwareAccelerator::NONE;
    desc.common.flags.bypass = false;
    desc.common.flags.deviceIndication = true;
    return desc;
}

class AllySoundEffect final : public BnEffect {
public:
    explicit AllySoundEffect(const AudioUuid& impl) : impl_uuid_(impl) {}
    ~AllySoundEffect() override {
        stop_worker();
    }

    ndk::ScopedAStatus open(const Parameter::Common& common,
                            const std::optional<Parameter::Specific>& specific,
                            OpenEffectReturn* _aidl_return) override {
        std::lock_guard<std::mutex> lifecycle(lifecycle_mutex_);
        std::unique_lock<std::mutex> lock(mutex_);
        stop_worker_locked(lock);

        common_ = common;
        sample_rate_ = static_cast<float>(common.input.base.sampleRate > 0 ? common.input.base.sampleRate : 48000);
        in_channels_ = std::max(1, channel_count_from_layout(common.input.base.channelMask));
        out_channels_ = std::max(1, channel_count_from_layout(common.output.base.channelMask));
        frame_count_ = static_cast<size_t>(std::max<int64_t>(common.input.frameCount, 256));

        renderer_.init(sample_rate_);
        // KU100 HRIR is 48 kHz; bypass heavy convolution on Hi-Res (>48 kHz) DIRECT
        // streams (e.g. Apple Music 96 kHz) so they never stall or mute.
        renderer_.set_bypass(sample_rate_ > 50000.0f);
        renderer_.set_profile(profile_.load());
        renderer_.set_device(device_.load());
        renderer_.set_neural(neural_.load());
        renderer_.set_reverb(reverb_.load());
        renderer_.set_upmix(upmix_.load());
        renderer_.set_scene_adapter(scene_adapter_.load());
        renderer_.set_auto_eq(auto_eq_.load());
        renderer_.set_models_paused(true);

        if (specific.has_value()) {
            apply_specific_locked(*specific);
        }

        const size_t in_samples = std::max<size_t>(frame_count_ * in_channels_ * 4, 4096);
        const size_t out_samples = std::max<size_t>(frame_count_ * out_channels_ * 4, 4096);
        if (!status_mq_.init(1, true)) {
            ALOGE("Failed to initialize FMQ: status queue");
            return ndk::ScopedAStatus::fromExceptionCode(EX_ILLEGAL_STATE);
        }
        if (!in_mq_.init(in_samples, false)) {
            ALOGE("Failed to initialize FMQ: input queue (%zu)", in_samples);
            return ndk::ScopedAStatus::fromExceptionCode(EX_ILLEGAL_STATE);
        }
        if (!out_mq_.init(out_samples, false)) {
            ALOGE("Failed to initialize FMQ: output queue (%zu)", out_samples);
            return ndk::ScopedAStatus::fromExceptionCode(EX_ILLEGAL_STATE);
        }

        _aidl_return->statusMQ = status_mq_.dup_descriptor();
        _aidl_return->inputDataMQ = in_mq_.dup_descriptor();
        _aidl_return->outputDataMQ = out_mq_.dup_descriptor();

        if (access("/data/adb/allysound/borrow_status", F_OK) == 0) {
            IEffect::OpenEffectReturn vendor{};
            if (borrow_vendor_status(common, &vendor)) {
                // Move, not copy: NativeHandle holds ScopedFileDescriptor, which is movable
                // but not copyable.
                _aidl_return->statusMQ = std::move(vendor.statusMQ);
                ALOGI("borrow_status: returning the vendor status queue to the client");
            }
        }

        state_.store(State::IDLE);
        start_worker_locked();
        ALOGI("Opened effect: sr=%.0f in_ch=%d out_ch=%d frames=%zu",
              sample_rate_, in_channels_, out_channels_, frame_count_);
        return ndk::ScopedAStatus::ok();
    }

    ndk::ScopedAStatus close() override {
        std::lock_guard<std::mutex> lifecycle(lifecycle_mutex_);
        std::unique_lock<std::mutex> lock(mutex_);
        stop_worker_locked(lock);
        status_mq_.reset();
        in_mq_.reset();
        out_mq_.reset();
        state_.store(State::INIT);
        return ndk::ScopedAStatus::ok();
    }

    ndk::ScopedAStatus getDescriptor(Descriptor* _aidl_return) override {
        *_aidl_return = make_descriptor(impl_uuid_);
        return ndk::ScopedAStatus::ok();
    }

    ndk::ScopedAStatus command(CommandId commandId) override {
        std::lock_guard<std::mutex> lock(mutex_);
        switch (commandId) {
            case CommandId::START:
                if (state_.load() == State::IDLE) {
                    state_.store(State::PROCESSING);
                    renderer_.set_models_paused(models_paused_);
                    ALOGI("command: START -> PROCESSING");
                }
                break;
            case CommandId::STOP:
                if (state_.load() == State::PROCESSING) {
                    state_.store(State::IDLE);
                    renderer_.set_models_paused(true);
                    ALOGI("command: STOP -> IDLE");
                }
                break;
            case CommandId::RESET:
                renderer_.reset();
                ALOGI("command: RESET");
                break;
            default:
                break;
        }
        return ndk::ScopedAStatus::ok();
    }

    ndk::ScopedAStatus getState(State* _aidl_return) override {
        *_aidl_return = state_.load();
        return ndk::ScopedAStatus::ok();
    }

    ndk::ScopedAStatus setParameter(const Parameter& param) override {
        std::lock_guard<std::mutex> lock(mutex_);
        if (param.getTag() == Parameter::common) {
            common_ = param.get<Parameter::common>();
            if (common_.input.base.sampleRate > 0 &&
                sample_rate_ != static_cast<float>(common_.input.base.sampleRate)) {
                sample_rate_ = static_cast<float>(common_.input.base.sampleRate);
                if (state_.load() != State::INIT) renderer_.init(sample_rate_);
                renderer_.set_bypass(sample_rate_ > 50000.0f);
            }
            in_channels_ = std::max(1, channel_count_from_layout(common_.input.base.channelMask));
            out_channels_ = std::max(1, channel_count_from_layout(common_.output.base.channelMask));
            if (common_.input.frameCount > 0) {
                frame_count_ = static_cast<size_t>(common_.input.frameCount);
            }
            return ndk::ScopedAStatus::ok();
        }
        if (param.getTag() == Parameter::specific) {
            apply_specific_locked(param.get<Parameter::specific>());
            return ndk::ScopedAStatus::ok();
        }
        return ndk::ScopedAStatus::ok();
    }

    ndk::ScopedAStatus getParameter(const Parameter::Id& paramId, Parameter* _aidl_return) override {
        std::lock_guard<std::mutex> lock(mutex_);
        if (paramId.getTag() == Parameter::Id::commonTag) {
            _aidl_return->set<Parameter::common>(common_);
            return ndk::ScopedAStatus::ok();
        }
        if (paramId.getTag() == Parameter::Id::loudnessEnhancerTag) {
            // LoudnessEnhancer is an AIDL *union* (vendor | gainMb), not a
            // parcelable with a plain field: the value goes in through set<>().
            LoudnessEnhancer le;
            le.set<LoudnessEnhancer::Tag::gainMb>(encoded_gain_mb());
            Parameter::Specific spec;
            spec.set<Parameter::Specific::loudnessEnhancer>(le);
            _aidl_return->set<Parameter::specific>(spec);
            return ndk::ScopedAStatus::ok();
        }
        return ndk::ScopedAStatus::fromExceptionCode(EX_UNSUPPORTED_OPERATION);
    }

    ndk::ScopedAStatus reopen(OpenEffectReturn* _aidl_return) override {
        std::lock_guard<std::mutex> lock(mutex_);
        if (state_.load() == State::INIT) {
            return ndk::ScopedAStatus::fromExceptionCode(EX_ILLEGAL_STATE);
        }
        _aidl_return->statusMQ = status_mq_.dup_descriptor();
        _aidl_return->inputDataMQ = in_mq_.dup_descriptor();
        _aidl_return->outputDataMQ = out_mq_.dup_descriptor();
        return ndk::ScopedAStatus::ok();
    }

private:
    AudioUuid impl_uuid_;
    std::mutex lifecycle_mutex_;
    std::mutex mutex_;
    std::atomic<State> state_{State::INIT};
    std::atomic<ally::Profile> profile_{ally::Profile::Game};
    std::atomic<ally::DeviceKind> device_{ally::DeviceKind::Headphones};
    std::atomic<bool> neural_{false};
    std::atomic<bool> reverb_{true};
    std::atomic<bool> upmix_{false};
    std::atomic<bool> scene_adapter_{false};
    std::atomic<bool> auto_eq_{false};
    bool models_paused_ = false; // controller pause, protected by mutex_
    std::atomic<bool> worker_running_{false};
    std::thread worker_;

    Parameter::Common common_{};
    float sample_rate_ = 48000.0f;
    int in_channels_ = 2;
    int out_channels_ = 2;
    size_t frame_count_ = 256;

    ally::Renderer renderer_;
    ally::FmqQueue<IEffect::Status> status_mq_;
    ally::FmqQueue<float> in_mq_;
    ally::FmqQueue<float> out_mq_;

    int32_t encoded_gain_mb() const {
        return 10000 + static_cast<int>(profile_.load()) * 100
             + (neural_.load() ? 10 : 0)
             + static_cast<int>(device_.load());
    }

    void apply_specific_locked(const Parameter::Specific& spec) {
        if (spec.getTag() == Parameter::Specific::loudnessEnhancer) {
            const auto& le = spec.get<Parameter::Specific::loudnessEnhancer>();
            if (le.getTag() != LoudnessEnhancer::Tag::gainMb) {
                return;
            }
            int32_t val = le.get<LoudnessEnhancer::Tag::gainMb>();
            // Commands in the unused gain-code range preserve all DSP configuration.
            if (val == 15000 || val == 15001) {
                models_paused_ = (val == 15001);
                renderer_.set_models_paused(models_paused_ || state_.load() != State::PROCESSING);
                ALOGI("model playback state: %s", models_paused_ ? "paused" : "playing");
                return;
            }
            if (val >= 50000 && val < 130000) {
                const int flags = (val - 50000) / 10000;
                scene_adapter_.store((flags & 4) != 0);
                renderer_.set_scene_adapter(scene_adapter_.load());
                auto_eq_.store((flags & 2) != 0);
                renderer_.set_auto_eq(auto_eq_.load());
                val = 30000 + (flags & 1) * 10000 + (val - 50000) % 10000;
            }
            if (val >= 30000 && val < 50000) {
                // 30000 + upmix * 10000 + profile * 1000 + neural * 100 + reverb * 10 + device
                const int up = (val - 30000) / 10000;
                upmix_.store(up != 0);
                renderer_.set_upmix(up != 0);
                val = 20000 + (val - 30000) % 10000;
            }
            if (val >= 20000 && val < 30000) {
                // profile * 1000 + neural * 100 + reverb * 10 + device
                const int rem = val - 20000;
                const int p = rem / 1000;
                const int n = (rem / 100) % 10;
                const int r = (rem / 10) % 10;
                const int d = rem % 10;
                if (p >= 0 && p <= 4) {
                    auto prof = static_cast<ally::Profile>(p);
                    profile_.store(prof);
                    renderer_.set_profile(prof);
                }
                neural_.store(n != 0);
                renderer_.set_neural(n != 0);
                reverb_.store(r != 0);
                renderer_.set_reverb(r != 0);
                if (d >= 0 && d <= 2) {
                    auto dev = static_cast<ally::DeviceKind>(d);
                    device_.store(dev);
                    renderer_.set_device(dev);
                }
                ALOGI("Updated params: profile=%d neural=%d reverb=%d device=%d upmix=%d auto_eq=%d scene=%d",
                      p, n, r, d, (int)upmix_.load(), (int)auto_eq_.load(), (int)scene_adapter_.load());
            } else if (val >= 10000 && val < 11000) {
                // Older encoding without the reverb digit, kept so an app that still
                // writes the four-digit code does not lose its settings.
                int rem = val - 10000;
                int p = rem / 100;
                int n = (rem / 10) % 10;
                int d = rem % 10;
                if (p >= 0 && p <= 4) {
                    auto prof = static_cast<ally::Profile>(p);
                    profile_.store(prof);
                    renderer_.set_profile(prof);
                }
                neural_.store(n != 0);
                renderer_.set_neural(n != 0);
                if (d >= 0 && d <= 2) {
                    auto dev = static_cast<ally::DeviceKind>(d);
                    device_.store(dev);
                    renderer_.set_device(dev);
                }
                ALOGI("Updated params: profile=%d neural=%d device=%d", p, n, d);
            }
        }
    }

    void start_worker_locked() {
        worker_running_.store(true);
        worker_ = std::thread([this]() { worker_loop(); });
    }

    void stop_worker() {
        std::lock_guard<std::mutex> lifecycle(lifecycle_mutex_);
        std::unique_lock<std::mutex> lock(mutex_);
        stop_worker_locked(lock);
    }

    // AIDL EffectHalAidl signals bit 11 starting with V2 and bit 0 on V1.
    // FMQ bit 1 (0x02) is reserved for AudioFlinger reading the status reply.
    static constexpr uint32_t kDataReady = (1u << 11) | 1u;
    static constexpr uint32_t kStopWorker = 1u << 31;
    static constexpr int kIdleReleaseMs = 1500;

    // Joins the worker with `lock` released: the worker takes mutex_ for every block
    // and for idle accounting, so joining while holding it deadlocked close() (the
    // audio HAL then hung until audioserver's TimeCheck aborted it). Callers hold
    // `lock` on entry and on return.
    void stop_worker_locked(std::unique_lock<std::mutex>& lock) {
        if (worker_running_.exchange(false)) {
            status_mq_.wake(kStopWorker);
            std::thread worker = std::move(worker_);
            if (worker.joinable()) {
                lock.unlock();
                worker.join();
                lock.lock();
            }
        }
    }

    void worker_loop() {
        std::vector<float> in_buf;
        std::vector<float> stereo_buf;
        std::vector<float> out_buf;
        std::vector<float> mono_buf;
        using Clock = std::chrono::steady_clock;
        using Milliseconds = std::chrono::milliseconds;
        auto idle_at = Clock::time_point::max();
        auto last_stat = Clock::now();
        uint64_t stat_buffers = 0, stat_proc_us = 0, stat_max_us = 0;
        const char* eq_profile = "neutral";

        while (worker_running_.load()) {
            std::unique_lock<std::mutex> lock(mutex_);
            if (!worker_running_.load()) break;
            // Consume the entire chunk AudioFlinger wrote: EffectHalAidl::process() checks
            // retStatus.fmqConsumed == floatsToWrite, and floatsToWrite can be smaller than
            // common.input.frameCount. Waiting for a full frame_count_ deadlocks playback.
            const size_t avail_in_frames = in_mq_.available_to_read() / static_cast<size_t>(in_channels_);
            const size_t avail_out_frames = out_mq_.available_to_write() / static_cast<size_t>(out_channels_);
            const size_t frames = std::min(avail_in_frames, avail_out_frames);
            if (frames == 0) {
                int timeout_ms = 0; // libfmq uses zero for an indefinite wait.
                if (idle_at != Clock::time_point::max()) {
                    const auto now = Clock::now();
                    if (now >= idle_at) {
                        renderer_.release_models();
                        idle_at = Clock::time_point::max();
                    }
                    if (idle_at != Clock::time_point::max()) {
                        timeout_ms = static_cast<int>(std::chrono::ceil<Milliseconds>(idle_at - now).count());
                    }
                }
                lock.unlock();
                status_mq_.wait(kDataReady | kStopWorker, timeout_ms);
                continue;
            }

            const auto t_proc0 = Clock::now();
            in_buf.resize(frames * in_channels_);
            stereo_buf.resize(frames * 2);
            out_buf.resize(frames * out_channels_);

            if (!in_mq_.read(in_buf.data(), frames * in_channels_)) {
                continue;
            }

            if (state_.load() == State::PROCESSING) {
                if (in_channels_ == 1) {
                    // Mono -> duplicate to stereo for renderer
                    mono_buf.resize(frames * 2);
                    for (size_t i = 0; i < frames; ++i) {
                        mono_buf[2 * i] = in_buf[i];
                        mono_buf[2 * i + 1] = in_buf[i];
                    }
                    renderer_.process_interleaved(mono_buf.data(), stereo_buf.data(), static_cast<int>(frames), 2);
                } else {
                    renderer_.process_interleaved(in_buf.data(), stereo_buf.data(), static_cast<int>(frames), in_channels_);
                }
                eq_profile = renderer_.auto_eq_profile();
            } else {
                // Idle / bypass
                for (size_t i = 0; i < frames; ++i) {
                    stereo_buf[2 * i + 0] = in_buf[i * in_channels_ + 0];
                    stereo_buf[2 * i + 1] = (in_channels_ > 1) ? in_buf[i * in_channels_ + 1] : in_buf[i * in_channels_ + 0];
                }
            }

            if (out_channels_ == 2) {
                out_mq_.write(stereo_buf.data(), frames * 2);
            } else {
                std::fill(out_buf.begin(), out_buf.end(), 0.0f);
                for (size_t i = 0; i < frames; ++i) {
                    out_buf[i * out_channels_ + 0] = stereo_buf[2 * i + 0];
                    if (out_channels_ > 1) out_buf[i * out_channels_ + 1] = stereo_buf[2 * i + 1];
                }
                out_mq_.write(out_buf.data(), frames * out_channels_);
            }

            IEffect::Status st{};
            st.status = 0; // STATUS_OK
            st.fmqConsumed = static_cast<int32_t>(frames * in_channels_);
            st.fmqProduced = static_cast<int32_t>(frames * out_channels_);
            status_mq_.write(&st, 1);
            // libfmq's statusQ->readBlocking() (what AudioFlinger calls) waits on
            // FMQ_NOT_EMPTY == 0x02; waking bit 1 left it blocked forever, which is the
            // frozen playback the device showed.
            status_mq_.wake(0x02);

            const auto t_end = Clock::now();
            idle_at = t_end + Milliseconds(kIdleReleaseMs);
            const auto proc_us = static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::microseconds>(t_end - t_proc0).count());
            stat_buffers++;
            stat_proc_us += proc_us;
            stat_max_us = std::max(stat_max_us, proc_us);
            if (t_end - last_stat >= std::chrono::seconds(30)) {
                const bool npu = renderer_.npu_active(), upmix = renderer_.upmix_active();
                lock.unlock();
                ALOGI("effect stats: buffers=%llu avg_proc=%lluus max_proc=%lluus "
                      "state=%d reverb=%d npu=%d upmix_active=%d scene=%d auto_eq=%d eq_profile=%s",
                      (unsigned long long)stat_buffers,
                      (unsigned long long)(stat_proc_us / stat_buffers),
                      (unsigned long long)stat_max_us, (int)state_.load(), (int)reverb_.load(),
                      (int)npu, (int)upmix, (int)scene_adapter_.load(), (int)auto_eq_.load(), eq_profile);
                stat_buffers = stat_proc_us = stat_max_us = 0;
                last_stat = t_end;
            }
        }
    }
};

std::mutex g_instances_mutex;
std::vector<std::shared_ptr<AllySoundEffect>> g_instances;

} // namespace
} // namespace aidl::android::hardware::audio::effect

extern "C" binder_status_t queryEffect(
    const aidl::android::media::audio::common::AudioUuid* in_impl_uuid,
    aidl::android::hardware::audio::effect::Descriptor* _aidl_return) {
    if (!in_impl_uuid || !_aidl_return) return STATUS_BAD_VALUE;
    if (!aidl::android::hardware::audio::effect::is_known_uuid(*in_impl_uuid)) return STATUS_NAME_NOT_FOUND;
    *_aidl_return = aidl::android::hardware::audio::effect::make_descriptor(*in_impl_uuid);
    return STATUS_OK;
}

extern "C" binder_status_t createEffect(
    const aidl::android::media::audio::common::AudioUuid* in_impl_uuid,
    std::shared_ptr<aidl::android::hardware::audio::effect::IEffect>* _aidl_return) {
    if (!in_impl_uuid || !_aidl_return) return STATUS_BAD_VALUE;
    if (!aidl::android::hardware::audio::effect::is_known_uuid(*in_impl_uuid)) return STATUS_NAME_NOT_FOUND;
    auto inst = ndk::SharedRefBase::make<aidl::android::hardware::audio::effect::AllySoundEffect>(*in_impl_uuid);
    {
        std::lock_guard<std::mutex> lock(aidl::android::hardware::audio::effect::g_instances_mutex);
        aidl::android::hardware::audio::effect::g_instances.push_back(inst);
    }
    *_aidl_return = inst;
    return STATUS_OK;
}

extern "C" binder_status_t destroyEffect(
    const std::shared_ptr<aidl::android::hardware::audio::effect::IEffect>& in_instance) {
    if (!in_instance) return STATUS_BAD_VALUE;
    in_instance->close();
    std::lock_guard<std::mutex> lock(aidl::android::hardware::audio::effect::g_instances_mutex);
    auto& vec = aidl::android::hardware::audio::effect::g_instances;
    vec.erase(std::remove(vec.begin(), vec.end(), in_instance), vec.end());
    return STATUS_OK;
}
