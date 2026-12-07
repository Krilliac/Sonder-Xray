// Small JSON value with ordered objects and a compact writer, plus a minimal
// parser for the few documents X-ray reads (Sonder-Inference ready file and
// health). No external dependency.
#pragma once

#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace xray {

class Json {
public:
    enum class Type { null, boolean, integer, uinteger, number, string, array, object };

    Json() = default;
    Json(std::nullptr_t) {}
    Json(bool b) : t_(Type::boolean), b_(b) {}
    Json(int v) : t_(Type::integer), i_(v) {}
    Json(long v) : t_(Type::integer), i_(v) {}
    Json(long long v) : t_(Type::integer), i_(v) {}
    Json(unsigned v) : t_(Type::integer), i_(v) {}
    Json(unsigned long v) {
        if (v <= static_cast<unsigned long>(std::numeric_limits<long long>::max())) {
            t_ = Type::integer;
            i_ = static_cast<long long>(v);
        } else {
            t_ = Type::uinteger;
            u_ = v;
        }
    }
    Json(unsigned long long v) {
        if (v <= static_cast<unsigned long long>(std::numeric_limits<long long>::max())) {
            t_ = Type::integer;
            i_ = static_cast<long long>(v);
        } else {
            t_ = Type::uinteger;
            u_ = v;
        }
    }
    Json(double v) : t_(Type::number), d_(v) {}
    Json(const char* s) : t_(Type::string), s_(s) {}
    Json(std::string s) : t_(Type::string), s_(std::move(s)) {}

    static Json array() {
        Json j;
        j.t_ = Type::array;
        return j;
    }
    static Json object() {
        Json j;
        j.t_ = Type::object;
        return j;
    }

    Type type() const { return t_; }
    bool is_null() const { return t_ == Type::null; }
    bool is_object() const { return t_ == Type::object; }
    bool is_array() const { return t_ == Type::array; }
    bool is_string() const { return t_ == Type::string; }
    bool is_number() const { return t_ == Type::integer || t_ == Type::uinteger || t_ == Type::number; }

    // Object access: set keeps insertion order; a repeated key replaces the value.
    Json& set(const std::string& k, Json v);
    const Json* get(const std::string& k) const;
    Json& push(Json v);

    const std::vector<Json>& items() const { return arr_; }
    const std::vector<std::pair<std::string, Json>>& members() const { return obj_; }
    const std::string& str() const { return s_; }
    // A double outside the target range saturates (NaN reads 0): converting it directly
    // would be undefined behaviour, and the parser turns integers beyond 64 bits into doubles.
    long long as_int() const {
        if (t_ == Type::number) {
            if (!(d_ == d_)) return 0;
            if (d_ >= 9223372036854775808.0) return std::numeric_limits<long long>::max();
            if (d_ < -9223372036854775808.0) return std::numeric_limits<long long>::min();
            return static_cast<long long>(d_);
        }
        if (t_ == Type::uinteger) return static_cast<long long>(u_);
        return i_;
    }
    unsigned long long as_uint() const {
        if (t_ == Type::uinteger) return u_;
        if (t_ == Type::integer) return static_cast<unsigned long long>(i_);
        if (!(d_ == d_) || d_ <= -1.0) return 0;
        if (d_ >= 18446744073709551616.0) return std::numeric_limits<unsigned long long>::max();
        return static_cast<unsigned long long>(d_);
    }
    double as_double() const {
        if (t_ == Type::integer) return static_cast<double>(i_);
        if (t_ == Type::uinteger) return static_cast<double>(u_);
        return d_;
    }
    bool as_bool() const { return b_; }

    std::string dump() const;
    void dump_to(std::string& out) const;

    static std::optional<Json> parse(const std::string& text, std::string* err = nullptr);

private:
    Type t_ = Type::null;
    bool b_ = false;
    long long i_ = 0;
    unsigned long long u_ = 0;
    double d_ = 0;
    std::string s_;
    std::vector<Json> arr_;
    std::vector<std::pair<std::string, Json>> obj_;
};

void json_escape(const std::string& s, std::string& out);

}  // namespace xray
