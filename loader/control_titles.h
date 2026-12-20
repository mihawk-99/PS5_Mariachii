#pragma once

#include "loader/title_language.h"
#include <zlib.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

namespace mariachii::loader {

// Retain the English catalog key independently of the chosen display language.
struct ControlTitles {
    std::string title, publisher, version;
    uint32_t languages = 0; // NACP SupportedLanguageFlag
    static std::string DisplayVersion(const uint8_t* data, size_t bytes) {
        if (bytes < 0x3070) return {};
        std::string_view v(reinterpret_cast<const char*>(data + 0x3060), 16);
        v = v.substr(0, v.find('\0'));
        if (!std::all_of(v.begin(), v.end(), [](unsigned char c) { return c >= 32 && c < 127; })) return {};
        return std::string(v);
    }
    static uint32_t SupportedLanguages(const uint8_t* data, size_t bytes) {
        if (bytes < 0x3030) return 0u;
        uint32_t mask = 0u;
        std::memcpy(&mask, data + 0x302C, sizeof(mask));
        return mask;
    }
    std::vector<std::string> aliases;
    LocalizedTitles localized;

    void Add(std::string_view text, std::string_view studio, unsigned language) {
        auto clean = [](std::string_view s) {
            s = s.substr(0, s.find('\0'));
            while (!s.empty() && static_cast<unsigned char>(s.front()) <= ' ') s.remove_prefix(1);
            while (!s.empty() && static_cast<unsigned char>(s.back()) <= ' ') s.remove_suffix(1);
            std::string out(s);
            for (char& c : out)
                if (static_cast<unsigned char>(c) < ' ') c = ' ';
            return out;
        };
        if (text.empty() || text.size() > 0x200 || studio.size() > 0x100) return;
        auto name = clean(text);
        if (name.empty()) return;
        if (language < kLanguageCount) {
            auto slot = std::find_if(localized.begin(), localized.end(),
                                     [language](const auto& item) { return item.language == language; });
            if (slot == localized.end()) localized.push_back({language, name});
            else if (slot->name.size() < 4 && name.size() >= 4) slot->name = name;
        }
        const int score = (name.size() >= 4 ? 4 : 0) + (language == 0 ? 3 : language == 1 ? 2 : 1);
        if (score > priority_) {
            priority_ = score;
            title.swap(name);
            publisher = clean(studio);
            std::erase(aliases, title);
        } else if (title == name && publisher.empty()) {
            publisher = clean(studio);
        }
        if (!name.empty() && name != title && aliases.size() < 32 &&
            std::find(aliases.begin(), aliases.end(), name) == aliases.end())
            aliases.push_back(std::move(name));
    }

    void Read(const uint8_t* data, size_t size) {
        constexpr size_t entry = 0x300, format = 0x3215;
        if (!data || size < entry) return;
        size_t count = std::min<size_t>(16, size / entry);
        std::vector<uint8_t> expanded;
        if (size > format && data[format] == 1) {
            const unsigned bytes = data[0] | (unsigned(data[1]) << 8);
            if (!bytes || bytes > 0x2ffe) return;
            expanded.resize(32 * entry);
            z_stream stream{};
            stream.next_in = const_cast<Bytef*>(data + 2);
            stream.avail_in = bytes;
            stream.next_out = expanded.data();
            stream.avail_out = static_cast<unsigned>(expanded.size());
            if (inflateInit2(&stream, -MAX_WBITS) != Z_OK) return;
            const int rc = inflate(&stream, Z_FINISH);
            inflateEnd(&stream);
            if (rc != Z_STREAM_END || stream.total_out % entry != 0 || stream.avail_in) return;
            data = expanded.data();
            count = stream.total_out / entry;
        }
        for (unsigned i = 0; i < count; ++i) {
            const auto* base = reinterpret_cast<const char*>(data + i * entry);
            if (base[0]) Add({base, 0x200}, {base + 0x200, 0x100}, i < kControlSlots ? i : kUnknownLanguage);
        }
    }

private:
    int priority_ = 0;
};
} // namespace mariachii::loader
