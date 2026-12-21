#pragma once

#include <cstdint>
#include <iterator>
#include <string_view>

namespace mariachii::ui {

// Display order follows the November 2026 Steam language survey. The tags
// remain stable across changes to the grid or the regional illustrations.
struct InterfaceLanguage {
    const char* tag;
    const char* region;
    const char* native;
    const char* english;
};
inline constexpr InterfaceLanguage kInterfaceLanguages[]{
    {"en", "us", "English", "English"},
    {"zh-hans", "cn", "简体中文", "Simplified Chinese"},
    {"ru", "ru", "Русский", "Russian"},
    {"es", "es", "Español (España)", "Spanish (Spain)"},
    {"pt-br", "br", "Português (Brasil)", "Portuguese (Brazil)"},
    {"de", "de", "Deutsch", "German"},
    {"fr", "fr", "Français", "French"},
    {"ja", "jp", "日本語", "Japanese"},
    {"pl", "pl", "Polski", "Polish"},
    {"ko", "kr", "한국어", "Korean"},
    {"tr", "tr", "Türkçe", "Turkish"},
    {"zh-hant", "tw", "繁體中文", "Traditional Chinese"},
    {"es-419", "mx", "Español (Latinoamérica)", "Spanish (Latin America)"},
    {"th", "th", "ไทย", "Thai"},
    {"uk", "ua", "Українська", "Ukrainian"},
    {"it", "it", "Italiano", "Italian"},
    {"cs", "cz", "Čeština", "Czech"},
    {"hu", "hu", "Magyar", "Hungarian"},
    {"pt", "pt", "Português (Portugal)", "Portuguese (Portugal)"},
    {"sv", "se", "Svenska", "Swedish"},
};
inline constexpr unsigned kInterfaceCount = std::size(kInterfaceLanguages);

// Native names of the in-game languages, in control-data slot order.
inline constexpr const char* kGameLanguageNames[]{
    "English (US)", "English (UK)", "日本語", "Français", "Deutsch", "Español (Latinoamérica)",
    "Español (España)", "Italiano", "Nederlands", "Français (Canada)", "Português (Portugal)",
    "Русский", "한국어", "繁體中文", "简体中文", "Português (Brasil)",
};
inline constexpr unsigned SafeInterface(unsigned index) { return index < kInterfaceCount ? index : 0; }
inline unsigned InterfaceIndex(std::string_view tag) {
    for (unsigned i = 0; i < kInterfaceCount; ++i)
        if (kInterfaceLanguages[i].tag == tag) return i;
    return 0;
}

struct InterfaceText {
#define LABEL(id, value) const char* id;
#include "ui/locales/en.inc"
#undef LABEL
};

const InterfaceText& Words(unsigned index);
// Used for fixed button names, notices and loading stages only. User content
// and the game catalog never go through this lookup.
const char* Translate(unsigned index, const char* label);

template<class Visit>
void EachLabel(unsigned index, Visit visit) {
    const auto& text = Words(index);
#define LABEL(id, value) visit(text.id);
#include "ui/locales/en.inc"
#undef LABEL
}
} // namespace mariachii::ui
