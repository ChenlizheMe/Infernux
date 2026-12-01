#include "AudioStreamDecoder.h"
#include <dr_flac.h>
#include <dr_mp3.h>
#include <dr_wav.h>
#include <platform/filesystem/InxPath.h>
#define STB_VORBIS_HEADER_ONLY
#include <stb/stb_vorbis.c>

#include <algorithm>
#include <cctype>
#include <climits>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace infernux
{
struct AudioStreamDecoder::Impl
{
    std::unique_ptr<FileInput> input;
    uint64_t sourceBytes = 0, position = 0;
    std::vector<unsigned char> vorbisBytes;

    static size_t ReadSource(void *opaque, void *out, size_t count)
    {
        auto &source = *static_cast<Impl *>(opaque);
        const auto bytes = static_cast<size_t>((std::min<uint64_t>)(count, source.sourceBytes - source.position));
        try {
            source.input->ReadAt(source.position, out, bytes);
            source.position += bytes;
            return bytes;
        } catch (const std::exception &) {
            return 0;
        }
    }

    template <class Origin> static unsigned int SeekSource(void *opaque, int offset, Origin origin)
    {
        auto &source = *static_cast<Impl *>(opaque);
        const auto base = origin == 0 ? 0 : origin == 1 ? source.position : source.sourceBytes;
        if (offset < 0 && static_cast<uint64_t>(-static_cast<int64_t>(offset)) > base)
            return 0;
        const auto next = offset < 0 ? base - static_cast<uint64_t>(-static_cast<int64_t>(offset))
                                     : base + static_cast<uint64_t>(offset);
        if (next > source.sourceBytes)
            return 0;
        source.position = next;
        return 1;
    }

    template <class Cursor> static unsigned int TellSource(void *opaque, Cursor *cursor)
    {
        *cursor = static_cast<Cursor>(static_cast<Impl *>(opaque)->position);
        return 1;
    }
    drwav wav{};
    drmp3 mp3{};
    drflac *flac = nullptr;
    stb_vorbis *vorbis = nullptr;
    enum class Kind
    {
        None,
        Wav,
        Mp3,
        Flac,
        Vorbis
    } kind = Kind::None;
    uint64_t frames = 0;
    int rate = 0, channels = 0;
    ~Impl()
    {
        if (kind == Kind::Wav)
            drwav_uninit(&wav);
        if (kind == Kind::Mp3)
            drmp3_uninit(&mp3);
        if (flac)
            drflac_close(flac);
        if (vorbis)
            stb_vorbis_close(vorbis);
    }
};

AudioStreamDecoder::AudioStreamDecoder(const std::string &path) : m_impl(std::make_unique<Impl>())
{
    auto &d = *m_impl;
    const auto file = ToFsPath(path);
    d.input = std::make_unique<FileInput>(file, FileInput::Sharing::Snapshot);
    d.sourceBytes = d.input->Size();
    auto ext = FromFsPath(file.extension());
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return std::tolower(c); });
    if (ext == ".wav") {
        const bool opened = drwav_init(&d.wav, Impl::ReadSource, Impl::SeekSource<drwav_seek_origin>,
                                       Impl::TellSource<drwav_int64>, &d, nullptr);
        if (!opened)
            throw std::runtime_error("Cannot open WAV: " + path);
        d.kind = Impl::Kind::Wav;
        d.frames = d.wav.totalPCMFrameCount;
        d.rate = d.wav.sampleRate;
        d.channels = d.wav.channels;
    } else if (ext == ".mp3") {
        const bool opened = drmp3_init(&d.mp3, Impl::ReadSource, Impl::SeekSource<drmp3_seek_origin>,
                                       Impl::TellSource<drmp3_int64>, nullptr, &d, nullptr);
        if (!opened)
            throw std::runtime_error("Cannot open MP3: " + path);
        d.kind = Impl::Kind::Mp3;
        d.frames = drmp3_get_pcm_frame_count(&d.mp3);
        d.rate = d.mp3.sampleRate;
        d.channels = d.mp3.channels;
        if (!drmp3_seek_to_pcm_frame(&d.mp3, 0))
            throw std::runtime_error("Cannot rewind MP3: " + path);
    } else if (ext == ".flac") {
        d.flac = drflac_open(Impl::ReadSource, Impl::SeekSource<drflac_seek_origin>,
                             Impl::TellSource<drflac_int64>, &d, nullptr);
        if (!d.flac)
            throw std::runtime_error("Cannot open FLAC: " + path);
        d.kind = Impl::Kind::Flac;
        d.frames = d.flac->totalPCMFrameCount;
        d.rate = d.flac->sampleRate;
        d.channels = d.flac->channels;
    } else if (ext == ".ogg") {
        int error = 0;
        if (d.input->IsVirtual()) {
            // stb_vorbis has no random-access callback API. Retain just this
            // compressed Ogg source in memory for the decoder's lifetime.
            if (d.sourceBytes > INT_MAX)
                throw std::runtime_error("Ogg source exceeds decoder size limit: " + path);
            d.vorbisBytes.resize(static_cast<size_t>(d.sourceBytes));
            d.input->ReadAt(0, d.vorbisBytes.data(), d.vorbisBytes.size());
            d.vorbis = stb_vorbis_open_memory(d.vorbisBytes.data(), static_cast<int>(d.vorbisBytes.size()),
                                             &error, nullptr);
        } else {
#ifdef _WIN32
            FILE *input = _wfopen(file.c_str(), L"rb");
#else
            FILE *input = std::fopen(file.c_str(), "rb");
#endif
            if (!input)
                throw std::runtime_error("Cannot open Ogg: " + path);
            d.vorbis = stb_vorbis_open_file(input, true, &error, nullptr);
        }
        if (!d.vorbis)
            throw std::runtime_error("Cannot decode Ogg: " + path);
        d.kind = Impl::Kind::Vorbis;
        const auto info = stb_vorbis_get_info(d.vorbis);
        d.frames = stb_vorbis_stream_length_in_samples(d.vorbis);
        d.rate = info.sample_rate;
        d.channels = info.channels;
    } else {
        throw std::invalid_argument("Unsupported audio format: " + ext);
    }
    if (!d.frames || d.frames > UINT32_MAX || d.rate <= 0 || d.channels <= 0 || d.channels > 8)
        throw std::runtime_error("Unsupported audio duration/channel layout: " + path);
}
AudioStreamDecoder::~AudioStreamDecoder() = default;
uint64_t AudioStreamDecoder::FrameCount() const
{
    return m_impl->frames;
}
int AudioStreamDecoder::SampleRate() const
{
    return m_impl->rate;
}
int AudioStreamDecoder::Channels() const
{
    return m_impl->channels;
}
size_t AudioStreamDecoder::Read(float *out, size_t frames)
{
    auto &d = *m_impl;
    switch (d.kind) {
    case Impl::Kind::Wav:
        return drwav_read_pcm_frames_f32(&d.wav, frames, out);
    case Impl::Kind::Mp3:
        return drmp3_read_pcm_frames_f32(&d.mp3, frames, out);
    case Impl::Kind::Flac:
        return drflac_read_pcm_frames_f32(d.flac, frames, out);
    case Impl::Kind::Vorbis:
        return stb_vorbis_get_samples_float_interleaved(
            d.vorbis, d.channels, out, static_cast<int>(std::min(frames, size_t(INT_MAX / d.channels))) * d.channels);
    default:
        throw std::logic_error("Audio decoder not open");
    }
}
void AudioStreamDecoder::Seek(uint64_t frame)
{
    auto &d = *m_impl;
    if (frame >= d.frames)
        throw std::out_of_range("Audio seek outside source");
    bool ok = false;
    switch (d.kind) {
    case Impl::Kind::Wav:
        ok = drwav_seek_to_pcm_frame(&d.wav, frame);
        break;
    case Impl::Kind::Mp3:
        ok = drmp3_seek_to_pcm_frame(&d.mp3, frame);
        break;
    case Impl::Kind::Flac:
        ok = drflac_seek_to_pcm_frame(d.flac, frame);
        break;
    case Impl::Kind::Vorbis:
        ok = stb_vorbis_seek(d.vorbis, static_cast<unsigned>(frame));
        break;
    default:
        break;
    }
    if (!ok)
        throw std::runtime_error("Audio decoder seek failed");
}
} // namespace infernux
