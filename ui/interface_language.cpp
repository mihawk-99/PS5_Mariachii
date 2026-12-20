#include "ui/interface_language.h"

namespace mariachii::ui {
namespace {
constexpr InterfaceText tables[]{
#define LABEL(id, value) .id = value,
    {
#include "ui/locales/en.inc"
    },
    {
#include "ui/locales/zh-hans.inc"
    },
    {
#include "ui/locales/ru.inc"
    },
    {
#include "ui/locales/es.inc"
    },
    {
#include "ui/locales/pt-br.inc"
    },
    {
#include "ui/locales/de.inc"
    },
    {
#include "ui/locales/fr.inc"
    },
    {
#include "ui/locales/ja.inc"
    },
    {
#include "ui/locales/pl.inc"
    },
    {
#include "ui/locales/ko.inc"
    },
    {
#include "ui/locales/tr.inc"
    },
    {
#include "ui/locales/zh-hant.inc"
    },
    {
#include "ui/locales/es-419.inc"
    },
    {
#include "ui/locales/th.inc"
    },
    {
#include "ui/locales/uk.inc"
    },
    {
#include "ui/locales/it.inc"
    },
    {
#include "ui/locales/cs.inc"
    },
    {
#include "ui/locales/hu.inc"
    },
    {
#include "ui/locales/pt.inc"
    },
    {
#include "ui/locales/sv.inc"
    },
    {
#include "ui/locales/nl.inc"
    },
#undef LABEL
};
static_assert(std::size(tables) == kInterfaceCount);
} // namespace

const InterfaceText& Words(unsigned index) {
    return tables[SafeInterface(index)];
}

const char* Translate(unsigned index, const char* label) {
    if (!index || !label || !*label) return label;
    constexpr const char* InterfaceText::*fields[]{
#define LABEL(id, value) &InterfaceText::id,
#include "ui/locales/en.inc"
#undef LABEL
    };
    const std::string_view key(label);
    const auto& words = Words(index);
    if (key == "D-pad up") return words.up;
    if (key == "D-pad down") return words.down;
    if (key == "D-pad left") return words.left;
    if (key == "D-pad right") return words.right;
    if (key == "Plus") return "+";
    if (key == "Minus") return "-";
    for (auto field : fields) {
        const char* source = tables[0].*field;
        if (source[0] == label[0] && key == source) return words.*field;
    }
    return label;
}
} // namespace mariachii::ui
