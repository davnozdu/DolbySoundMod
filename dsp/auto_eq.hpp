#pragma once

#include <memory>

namespace ally {

class AutoEq {
public:
    AutoEq();
    ~AutoEq();
    void init(float rate);
    void reset();
    void set_enabled(bool enabled);
    // Music profile: refine music by genre. Off (films, games, podcasts): speech vs music only.
    void set_genre(bool enabled);
    bool enabled() const;
    void observe(const float* left, const float* right);
    // Discard stale analysis and release the models on the analysis worker.
    void release_for_idle();
    void apply(float* left, float* right);
    // Smoothly slewed room wet-level multiplier for the detected style (e.g. fuller hall
    // for classical/jazz, tighter stage for metal/hiphop, dry focus for speech).
    float room_scale() const;
    const char* profile() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    float rate_ = 48000.0f;
    bool genre_ = false;
};

} // namespace ally
