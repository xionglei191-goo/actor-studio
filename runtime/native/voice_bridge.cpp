#include "qwen.h"

#include <cstdio>

// The studio Python loader only passes strings, integers, callbacks and an opaque handle.
// qwen.h owns the layouts and default values of the upstream parameter structs.
static_assert(QT_ABI_VERSION == 6);

static void studio_voice_log(qt_log_level level, const char* message, void*)
{
    if (level >= QT_LOG_WARN)
        std::fprintf(stderr, "%s\n", message);
}

extern "C" QT_API qt_context* studio_voice_open(const char* talker, const char* codec, const char* device)
{
    qt_log_set(studio_voice_log, nullptr);
    qt_init_params settings{};
    qt_init_default_params(&settings);
    settings.talker_path = talker;
    settings.codec_path = codec;
    settings.device = device;
    return qt_init(&settings);
}

extern "C" QT_API int studio_voice_speak(qt_context* voice, const char* text, const char* instruction,
                                         int64_t seed, int token_limit, qt_cancel_cb cancel, qt_audio_chunk_cb output)
{
    qt_tts_params line{};
    qt_tts_default_params(&line);
    line.text = text;
    line.lang = "chinese";
    line.speaker = "vivian";
    line.instruct = instruction;
    line.seed = seed;
    line.max_new_tokens = token_limit;
    line.cancel = cancel;
    line.on_chunk = output;
    qt_audio audio{};
    const auto result = qt_synthesize(voice, &line, &audio);
    qt_audio_free(&audio);
    return result;
}
