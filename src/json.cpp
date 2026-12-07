#include "json.hpp"

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace xray {

Json& Json::set(const std::string& k, Json v) {
    t_ = Type::object;
    for (auto& kv : obj_)
        if (kv.first == k) {
            kv.second = std::move(v);
            return kv.second;
        }
    obj_.emplace_back(k, std::move(v));
    return obj_.back().second;
}

const Json* Json::get(const std::string& k) const {
    for (const auto& kv : obj_)
        if (kv.first == k) return &kv.second;
    return nullptr;
}

Json& Json::push(Json v) {
    t_ = Type::array;
    arr_.push_back(std::move(v));
    return arr_.back();
}

void json_escape(const std::string& s, std::string& out) {
    out += '"';
    for (const unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char b[8];
                    std::snprintf(b, sizeof b, "\\u%04x", c);
                    out += b;
                } else {
                    out += static_cast<char>(c);
                }
        }
    }
    out += '"';
}

void Json::dump_to(std::string& out) const {
    switch (t_) {
        case Type::null: out += "null"; break;
        case Type::boolean: out += b_ ? "true" : "false"; break;
        case Type::integer: out += std::to_string(i_); break;
        case Type::uinteger: out += std::to_string(u_); break;
        case Type::number: {
            if (!std::isfinite(d_)) {
                out += "null";
                break;
            }
            char b[32];
            std::snprintf(b, sizeof b, "%.6g", d_);
            out += b;
            break;
        }
        case Type::string: json_escape(s_, out); break;
        case Type::array: {
            out += '[';
            for (std::size_t i = 0; i < arr_.size(); ++i) {
                if (i) out += ',';
                arr_[i].dump_to(out);
            }
            out += ']';
            break;
        }
        case Type::object: {
            out += '{';
            for (std::size_t i = 0; i < obj_.size(); ++i) {
                if (i) out += ',';
                json_escape(obj_[i].first, out);
                out += ':';
                obj_[i].second.dump_to(out);
            }
            out += '}';
            break;
        }
    }
}

std::string Json::dump() const {
    std::string s;
    dump_to(s);
    return s;
}

namespace {

struct Parser {
    const std::string& s;
    std::size_t p = 0;
    int depth = 0;
    std::string err;

    void ws() {
        while (p < s.size() && (s[p] == ' ' || s[p] == '\n' || s[p] == '\r' || s[p] == '\t')) ++p;
    }
    bool lit(const char* w) {
        const std::size_t n = std::char_traits<char>::length(w);
        if (s.compare(p, n, w) != 0) return false;
        p += n;
        return true;
    }
    bool hex4(unsigned& v) {
        if (p + 4 > s.size()) return false;
        v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = s[p++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<unsigned>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<unsigned>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= static_cast<unsigned>(c - 'A' + 10);
            else return false;
        }
        return true;
    }
    static void utf8(unsigned cp, std::string& o) {
        if (cp < 0x80) o += static_cast<char>(cp);
        else if (cp < 0x800) { o += static_cast<char>(0xC0 | cp >> 6); o += static_cast<char>(0x80 | (cp & 0x3F)); }
        else if (cp < 0x10000) { o += static_cast<char>(0xE0 | cp >> 12); o += static_cast<char>(0x80 | (cp >> 6 & 0x3F)); o += static_cast<char>(0x80 | (cp & 0x3F)); }
        else { o += static_cast<char>(0xF0 | cp >> 18); o += static_cast<char>(0x80 | (cp >> 12 & 0x3F)); o += static_cast<char>(0x80 | (cp >> 6 & 0x3F)); o += static_cast<char>(0x80 | (cp & 0x3F)); }
    }
    bool string(std::string& o) {
        if (p >= s.size() || s[p] != '"') return false;
        ++p;
        while (p < s.size()) {
            const char c = s[p++];
            if (c == '"') return true;
            if (c == '\\') {
                if (p >= s.size()) return false;
                const char e = s[p++];
                switch (e) {
                    case '"': o += '"'; break;
                    case '\\': o += '\\'; break;
                    case '/': o += '/'; break;
                    case 'b': o += '\b'; break;
                    case 'f': o += '\f'; break;
                    case 'n': o += '\n'; break;
                    case 'r': o += '\r'; break;
                    case 't': o += '\t'; break;
                    case 'u': {
                        unsigned cp = 0;
                        if (!hex4(cp)) return false;
                        if (cp >= 0xD800 && cp < 0xDC00 && s.compare(p, 2, "\\u") == 0) {
                            p += 2;
                            unsigned lo = 0;
                            if (!hex4(lo)) return false;
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        }
                        utf8(cp, o);
                        break;
                    }
                    default: return false;
                }
            } else {
                o += c;
            }
        }
        return false;
    }
    bool value(Json& out) {
        if (++depth > 64) return false;
        ws();
        if (p >= s.size()) return false;
        const char c = s[p];
        bool ok = true;
        if (c == '{') {
            ++p;
            out = Json::object();
            ws();
            if (p < s.size() && s[p] == '}') { ++p; --depth; return true; }
            while (ok) {
                ws();
                std::string k;
                Json v;
                if (!string(k)) return false;
                ws();
                if (p >= s.size() || s[p++] != ':') return false;
                if (!value(v)) return false;
                out.set(k, std::move(v));
                ws();
                if (p < s.size() && s[p] == ',') { ++p; continue; }
                if (p < s.size() && s[p] == '}') { ++p; break; }
                return false;
            }
        } else if (c == '[') {
            ++p;
            out = Json::array();
            ws();
            if (p < s.size() && s[p] == ']') { ++p; --depth; return true; }
            while (true) {
                Json v;
                if (!value(v)) return false;
                out.push(std::move(v));
                ws();
                if (p < s.size() && s[p] == ',') { ++p; continue; }
                if (p < s.size() && s[p] == ']') { ++p; break; }
                return false;
            }
        } else if (c == '"') {
            std::string v;
            if (!string(v)) return false;
            out = Json(std::move(v));
        } else if (lit("true")) {
            out = Json(true);
        } else if (lit("false")) {
            out = Json(false);
        } else if (lit("null")) {
            out = Json();
        } else {
            const std::size_t b = p;
            bool real = false;
            if (p < s.size() && s[p] == '-') ++p;
            while (p < s.size() && ((s[p] >= '0' && s[p] <= '9') || s[p] == '.' || s[p] == 'e' || s[p] == 'E' ||
                                    s[p] == '+' || s[p] == '-')) {
                if (s[p] == '.' || s[p] == 'e' || s[p] == 'E') real = true;
                ++p;
            }
            if (p == b) return false;
            const std::string num = s.substr(b, p - b);
            char* end = nullptr;
            if (real) {
                out = Json(std::strtod(num.c_str(), &end));
            } else {
                errno = 0;
                const long long iv = std::strtoll(num.c_str(), &end, 10);
                if (errno == ERANGE) {
                    // Beyond int64: a non-negative value up to UINT64_MAX stays an exact unsigned
                    // integer; anything larger (or below INT64_MIN) becomes the nearest double,
                    // as JSON numbers are, rather than failing the whole document.
                    bool as_unsigned = false;
                    if (num[0] != '-') {
                        errno = 0;
                        const unsigned long long uv = std::strtoull(num.c_str(), &end, 10);
                        if (errno != ERANGE) {
                            out = Json(uv);
                            as_unsigned = true;
                        }
                    }
                    if (!as_unsigned) out = Json(std::strtod(num.c_str(), &end));
                } else {
                    out = Json(iv);
                }
            }
            if (!end || *end != '\0') return false;
        }
        --depth;
        return ok;
    }
};

}  // namespace

std::optional<Json> Json::parse(const std::string& text, std::string* err) {
    Parser ps{text, 0, 0, {}};
    Json v;
    if (!ps.value(v)) {
        if (err) *err = "invalid JSON near offset " + std::to_string(ps.p);
        return std::nullopt;
    }
    ps.ws();
    if (ps.p != text.size()) {
        if (err) *err = "trailing data after JSON";
        return std::nullopt;
    }
    return v;
}

}  // namespace xray
